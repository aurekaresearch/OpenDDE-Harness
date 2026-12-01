"""Native EverAlgo conversation products; host-only orchestration and MV2 callbacks."""

from __future__ import annotations

from pydantic import TypeAdapter

from opendde_harness.memory_engine.protea.errors import RequestBudgetExceeded
from opendde_harness.memory_engine.protea.llm import LLMOutputError
from opendde_harness.memory_engine.protea.memory.agent import (
    AgentCaseExtractor,
    AgentProfileExtractor,
    AgentSkillExtractor,
)
from opendde_harness.memory_engine.protea.memory.boundary import BoundaryDetector
from opendde_harness.memory_engine.protea.memory.user import (
    AtomicFactExtractor,
    EpisodeExtractor,
    ForesightExtractor,
    OutputLanguage,
    ProfileExtractor,
)
from opendde_harness.memory_engine.protea.schemas import (
    AgentCase,
    AgentProfileUpdate,
    AgentSkill,
    ChatMessage,
    ConversationItem,
    MemCell,
    Profile,
    ToolCall,
    ToolCallRequest,
    ToolCallResult,
)
from opendde_harness.memory_engine.protea.utils.constants import MODEL_REQUEST_MAX_BYTES

from ..archive import NativeArchive
from ..storage.extracted_memory import VERSION
from ..storage.mv2 import digest, safe_id
from ..storage.serialization import canonical
from .model_io import FlowLLM, IncompleteModelReply


async def _protein_stage(operation, *, protein, stage, diagnostics, **identity):
    """Isolate local budget exhaustion, without retrying any model operation."""
    try:
        return await operation
    except RequestBudgetExceeded as exc:
        if not protein:
            raise
        diagnostics["budget_pending"].append(
            dict(
                stage=stage,
                status="needs_input_reduction",
                **identity,
                actual_bytes=exc.actual,
                limit_bytes=exc.limit,
                reason=str(exc),
                automatic_retry=False,
            )
        )
        return None


def conversation_items(messages, *, session_id, user_id, agent_id, ingested_at_ms):
    """Bind host identities; preserve real tool traffic, never invent dialogue."""
    if not isinstance(messages, list) or len(messages) > 500:
        raise ValueError("At most 500 messages per ingestion")
    result = []
    for index, row in enumerate(messages):
        if not isinstance(row, dict):
            raise ValueError("Message must be an object")
        role = row.get("role")
        if role in {"system", "developer"}:
            continue
        if role not in {"user", "assistant", "tool"}:
            raise ValueError("Unsupported conversation role")
        stamp = row.get("timestamp", ingested_at_ms)
        if type(stamp) is not int or stamp <= 0:
            raise ValueError("timestamp must be positive Unix milliseconds")
        content = row.get("content")
        if isinstance(content, list):
            if any(
                not isinstance(p, dict)
                or p.get("type") not in {"text", "input_text", "output_text"}
                or not isinstance(p.get("text"), str)
                for p in content
            ):
                raise ValueError("Convert non-text content explicitly before memory extraction")
            content = "\n".join(p["text"] for p in content)
        if content is not None and not isinstance(content, str):
            raise ValueError("Message content must be text")
        sender = user_id if role == "user" else agent_id
        if role != "tool" and row.get("sender_id", sender) != sender:
            raise ValueError("Conversation sender differs from the bound host identity")
        if role == "assistant" and row.get("tool_calls"):
            calls = [ToolCall.model_validate(c) for c in row["tool_calls"]]
            result.append(ToolCallRequest(tool_calls=calls, content=content, timestamp=stamp, sender_id=agent_id))
        elif role == "tool":
            if not isinstance(row.get("tool_call_id"), str) or not row["tool_call_id"]:
                raise ValueError("Tool result requires its real tool_call_id")
            result.append(ToolCallResult(tool_call_id=row["tool_call_id"], content=content or "", timestamp=stamp))
        elif content:
            ident = row.get("id") or "message-" + digest([session_id, index, row])[:24]
            result.append(
                ChatMessage(
                    id=ident,
                    role=role,
                    content=content,
                    timestamp=stamp,
                    sender_id=sender,
                    sender_name=row.get("sender_name"),
                )
            )
    return result


class MemoryWriter:
    """Usable by Harness or any host exposing the authenticated service RPC."""

    def __init__(self, access, *, user_id, agent_id, provider, model, settings=None):
        self.access, self.user_id, self.agent_id = access, user_id, agent_id
        self.provider, self.model = provider, model
        self.settings = settings or {}
        if "memory_skill_audit_failure_policy" in self.settings:
            import warnings

            warnings.warn(
                "memory_skill_audit_failure_policy is obsolete and has no effect", FutureWarning, stacklevel=2
            )
        if not callable(getattr(provider, "chat", None)):
            raise ValueError("An active provider with chat is required")
        if not user_id or not agent_id or not isinstance(model, str) or not model.strip():
            raise ValueError("Bound user, agent and model are required")
        if getattr(getattr(provider, "generation", None), "retries", 0) != 0:
            raise ValueError("Native extraction requires provider retries=0")
        for key, default, lower, upper in [("memory_max_calls", 64, 1, 256), ("memory_max_tokens", 8192, 512, 32768)]:
            value = self.settings.get(key, default)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"Invalid {key}")

    async def ingest(self, session_id, messages, *, metadata=None):
        metadata = dict(metadata or {})
        language = metadata.get("output_language", self.settings.get("memory_output_language"))
        if language is not None:
            language = OutputLanguage(language).value
        from .protein_case import manifests

        wire = conversation_items(
            messages, session_id=session_id, user_id=self.user_id, agent_id=self.agent_id, ingested_at_ms=1
        )
        supplied = manifests([m.model_dump(mode="json") for m in wire])
        scope = {k: metadata.get(k) for k in ("target", "protocol")}
        for source in supplied:
            for key in ("target", "protocol"):
                value = source["manifest"].get(key)
                if scope[key] is not None and value != scope[key]:
                    raise ValueError("Protein manifest scope mismatch")
                scope[key] = value
        scope["synthetic"] = metadata.get("memory_type") == "design_case"
        if not supplied and scope["target"] is None and scope["protocol"] is None:
            pending = await self.access(NativeArchive.session, session_id=session_id)
            if pending["tail"] and pending.get("tail_scope"):
                scope = pending["tail_scope"]
        request = dict(
            version=VERSION,
            action="ingest",
            session_id=safe_id(session_id),
            messages=messages,
            scope=scope,
            is_final=bool(metadata.get("is_final", False)),
            model=self.model,
            output_language=language,
            source_id=metadata.get("source_id", metadata.get("turn_id")),
        )
        if metadata.get("retry_of_job_id"):
            request["retry_of_job_id"] = safe_id(metadata["retry_of_job_id"])
        if metadata.get("repair_of_job_id"):
            request["repair_of_job_id"] = safe_id(metadata["repair_of_job_id"])
            if metadata.get("repair_message_ids") is not None:
                request["repair_message_ids"] = metadata["repair_message_ids"]
            if not request["is_final"]:
                raise ValueError("Protein attachment repair must be final")
        if metadata.get("immutable_event"):
            if not request["is_final"] or not request["source_id"]:
                raise ValueError("Immutable event ingestion requires a final event and source_id")
            request["immutable_event"] = True
        # ``wire`` above already validated every message; claim time is used only for
        # messages that carry no timestamp of their own.
        return await self._run(request, self._ingest)

    async def _run(self, request, operation):
        claim = await self.access(NativeArchive.begin, request=request)
        if not claim["claimed"]:
            if claim["status"] == "completed":
                return claim["result"]
            raise RuntimeError(f"Extraction {claim['id']} is {claim['status']}; not reissued")
        receipts = []
        try:
            state = claim["state"]
            if state["identities"] != {"user": self.user_id, "agent": self.agent_id}:
                raise ValueError("Service identities differ from the host")
            llm = FlowLLM(self.provider, self.model, receipts, self.settings)
            outputs, tail, diagnostics = await operation(request, claim, llm)
            return await self.access(
                NativeArchive.commit,
                job_id=claim["id"],
                outputs=outputs,
                tail=tail,
                receipts=receipts,
                diagnostics=diagnostics,
            )
        except Exception as exc:
            # If commit acknowledgement was lost, the service returns completed and
            # never turns the already-visible batch into a failed one.
            error = dict(type=type(exc).__name__, message=str(exc))
            if hasattr(exc, "review"):
                error["evidence_review"] = exc.review
            try:
                outcome = await self.access(
                    NativeArchive.fail,
                    job_id=claim["id"],
                    error=error,
                    receipts=receipts,
                )
            except Exception as bookkeeping_error:
                raise exc from bookkeeping_error
            if outcome.get("status") == "completed":
                return (await self.access(NativeArchive.begin, request=request))["result"]
            raise

    async def _ingest(self, request, claim, llm):
        state, scope = claim["state"], request["scope"]
        if state["tail"] and state["tail_scope"] != scope:
            old_scope = state["tail_scope"] or {}
            if (
                old_scope.get("target") is not None
                or old_scope.get("protocol") is not None
                or old_scope.get("synthetic") != scope["synthetic"]
            ):
                raise ValueError("Session scope changed with a buffered tail; finalize its original scope first")
        items = TypeAdapter(list[ConversationItem]).validate_python(state["tail"])
        items += conversation_items(
            request["messages"],
            session_id=request["session_id"],
            user_id=self.user_id,
            agent_id=self.agent_id,
            ingested_at_ms=claim["ingested_at_ms"],
        )
        if len(canonical([m.model_dump(mode="json") for m in items]).encode()) > MODEL_REQUEST_MAX_BYTES:
            raise ValueError("Buffered session exceeds extraction budget; finalize smaller segments")
        if any(a.timestamp > b.timestamp for a, b in zip(items, items[1:])):
            raise ValueError("Conversation must be chronological")
        # A real call/result link must survive across the buffered tail.
        known = set()
        for item in items:
            if isinstance(item, ToolCallRequest):
                for call in item.tool_calls:
                    if call.id in known:
                        raise ValueError("Duplicate tool call ID")
                    known.add(call.id)
            elif isinstance(item, ToolCallResult) and item.tool_call_id not in known:
                raise ValueError("Tool result has no preceding call in this session slice")
        if request.get("repair_of_job_id") and not scope["synthetic"]:
            from opendde_harness.memory_engine.protea.memory.boundary import DetectionResult

            from .chat_protein import chat_manifests

            groups = chat_manifests([m.model_dump(mode="json") for m in items])
            if request.get("repair_message_ids") is not None:
                selected = request["repair_message_ids"]
                if (
                    not isinstance(selected, list)
                    or not selected
                    or any(not isinstance(v, str) for v in selected)
                    or len(set(selected)) != len(selected)
                    or set(selected) - {g["source_message_id"] for g in groups}
                ):
                    raise ValueError("Invalid repair message selection")
                groups = [g for g in groups if g["source_message_id"] in selected]
            if not groups:
                raise ValueError("No explicit chat protein attachments to repair")
            detected = DetectionResult(
                cells=[
                    MemCell(
                        items=TypeAdapter(list[ConversationItem]).validate_python(g["source_messages"]),
                        timestamp=g["source_messages"][-1]["timestamp"],
                    )
                    for g in groups
                ],
                tail=[],
            )
        elif scope["synthetic"] and items and not any(isinstance(m, ChatMessage) for m in items):
            from opendde_harness.memory_engine.protea.memory.boundary import DetectionResult

            # A completed protein tool event is a publishable episode now,
            # not only when the overall design task finishes. Incomplete calls
            # remain buffered without inventing results or a user message.
            result_ids = {m.tool_call_id for m in items if isinstance(m, ToolCallResult)}
            complete = bool(known) and known == result_ids
            if request["is_final"] and not complete:
                raise ValueError("Final protein episode contains an incomplete tool call")
            detected = DetectionResult(
                cells=[MemCell(items=items, timestamp=items[-1].timestamp)] if complete else [],
                tail=[] if complete else items,
            )
        else:
            detected = await BoundaryDetector(llm=llm).adetect(items, is_final=request["is_final"])
        cells = detected.cells
        if len(cells) > 64:
            raise ValueError("Too many extracted cells in one batch")
        outputs = {}
        diagnostics = dict(
            repair_of_job_id=request.get("repair_of_job_id"),
            product_scope="agent_protein_only" if request.get("repair_of_job_id") else "dual_track",
            skill_extractor="AgentSkillExtractor",
            cells=len(cells),
            tail_items=len(detected.tail),
            budget_pending=[],
            case_decisions=[],
            skill_decisions=[],
            timestamp_fallback="ingestion_time_for_messages_without_timestamp",
        )

        def emit(kind, logical, data, ids):
            outputs[(kind, logical)] = dict(
                memory_type=kind, logical_id=logical, data=data.model_dump(mode="json"), source_cell_ids=ids
            )

        user_cells = []
        new_cases = {}
        new_skills = {}
        for index, cell in enumerate(cells):
            cid = "cell-" + digest([claim["id"], index])[:24]
            human = any(
                isinstance(m, ChatMessage) and m.role == "user" and m.sender_id == self.user_id for m in cell.items
            )
            if human and not scope["synthetic"] and not request.get("repair_of_job_id"):
                user_cells.append(cell)
                episode = await EpisodeExtractor(llm=llm).aextract(
                    cell, sender_id=self.user_id, output_language=request["output_language"]
                )
                emit("episode", cid, episode, [cid])
                for kind, extractor in [("atomic_fact", AtomicFactExtractor), ("foresight", ForesightExtractor)]:
                    values = await extractor(llm=llm).aextract(
                        cell, sender_id=self.user_id, output_language=request["output_language"]
                    )
                    for n, value in enumerate(values):
                        emit(kind, f"{cid}-{kind}-{n}", value, [cid])
            from .protein_case import applicability, compact, compatible, manifests

            wire_items = [m.model_dump(mode="json") for m in cell.items]
            protein = None
            if manifests(wire_items):
                protein = await self.access(NativeArchive.prepare, job_id=claim["id"], cell_id=cid, items=wire_items)
            try:
                result = await _protein_stage(
                    AgentCaseExtractor(llm=llm).aextract_with_reason(
                        cell, protein_evidence=compact(protein) if protein else None
                    ),
                    protein=protein,
                    stage="case",
                    diagnostics=diagnostics,
                    cell_id=cid,
                )
                if result is None:
                    continue
            except (LLMOutputError, IncompleteModelReply) as exc:
                if not protein:
                    raise
                diagnostics["case_decisions"].append(dict(cell_id=cid, reason="case_output_incomplete", error=str(exc)))
                continue
            diagnostics["case_decisions"].append(dict(cell_id=cid, reason=result.reason, detail=result.detail))
            for case in result.cases:
                case = case.model_copy(
                    update={
                        "id": "case-" + digest([claim["id"], cid])[:24],
                        "case_kind": "protein_design" if protein else "general",
                        "protein": protein,
                    }
                )
                if protein:
                    from .protein_case import EvidenceRejected, audit_narrative

                    try:
                        review = await _protein_stage(
                            audit_narrative(llm, case.model_dump(mode="json"), protein),
                            protein=protein,
                            stage="case_audit",
                            diagnostics=diagnostics,
                            cell_id=cid,
                            case_id=case.id,
                        )
                        if review is None:
                            continue
                        case = case.model_copy(update={"evidence_review": review})
                    except (EvidenceRejected, LLMOutputError, IncompleteModelReply) as exc:
                        diagnostics["case_decisions"].append(
                            dict(
                                cell_id=cid,
                                case_id=case.id,
                                reason="case_quarantined",
                                error=str(exc),
                                review=getattr(exc, "review", None),
                            )
                        )
                        continue
                new_cases[case.id] = case
                emit("agent_case", case.id, case, [cid])
                if request.get("repair_of_job_id") or getattr(case, "product_intent", None) == "attachment_archive":
                    continue
                hits = await self.access(
                    NativeArchive.search,
                    query=case.task_intent,
                    top_k=8,
                    memory_type="agent_skill",
                    target=scope["target"],
                    protocol=scope["protocol"],
                    exact_scope=True,
                    native_only=True,
                    owner="agent",
                )
                relevant = {h["record"]["logical_id"]: AgentSkill.model_validate(h["record"]["data"]) for h in hits}
                relevant.update(new_skills)
                relevant = {
                    k: s
                    for k, s in relevant.items()
                    if compatible(case.model_dump(mode="json"), s.model_dump(mode="json"))
                }
                support = dict(new_cases)
                prompt_case_ids: list[str] = list(new_cases.keys())
                seen_prompt_ids = set(prompt_case_ids)
                for skill in relevant.values():
                    # Load at most the 12 most recent historical supporting cases per skill to keep
                    # prompt context and MV2 lookups O(1) across long trajectories.
                    for source in skill.source_case_ids[-12:]:
                        if source not in support:
                            row = await self.access(NativeArchive.get, memory_id=source, owner="agent")
                            if row is None or row["memory_type"] != "agent_case":
                                raise ValueError("Skill has missing source case")
                            support[source] = AgentCase.model_validate(row["data"])
                        if source not in seen_prompt_ids:
                            seen_prompt_ids.add(source)
                            prompt_case_ids.append(source)
                prompt_support = [support[i] for i in prompt_case_ids]
                try:
                    extraction = await _protein_stage(
                        AgentSkillExtractor(llm=llm).aextract_with_reason(
                            case,
                            existing_relevant_skills=list(relevant.values()),
                            supporting_cases=prompt_support,
                        ),
                        protein=protein,
                        stage="skill",
                        diagnostics=diagnostics,
                        cell_id=cid,
                        case_id=case.id,
                    )
                    if extraction is None:
                        continue
                except (LLMOutputError, IncompleteModelReply) as exc:
                    if not protein:
                        raise
                    diagnostics["skill_decisions"].append(
                        dict(case_id=case.id, reason="skill_output_incomplete", error=str(exc))
                    )
                    continue
                diagnostics["skill_decisions"].append(
                    dict(
                        case_id=case.id,
                        pre_reason=extraction.pre_reason,
                        outcomes=[
                            dict(index=o.op_index, reason=o.reason, detail=o.detail) for o in extraction.outcomes
                        ],
                    )
                )
                for index, outcome in enumerate(extraction.outcomes):
                    skill = outcome.skill
                    if skill is None:
                        continue
                    # Upstream owns add/update/retire and confidence. Host binds the
                    # applicability cohort, without calling confidence scientific proof.
                    prior_skill = relevant.get(skill.id)
                    prior_app = prior_skill.applicability if prior_skill is not None else None
                    if (
                        isinstance(prior_app, dict)
                        and prior_app.get("domain") == "protein_design"
                        and set(prior_app.get("source_case_ids") or ()) <= set(skill.source_case_ids)
                    ):
                        from .protein_case import protein_scope

                        added_ids = [i for i in skill.source_case_ids if i not in set(prior_app["source_case_ids"])]
                        for missing_id in added_ids:
                            if missing_id not in support:
                                row = await self.access(NativeArchive.get, memory_id=missing_id, owner="agent")
                                if row is None or row["memory_type"] != "agent_case":
                                    raise ValueError("Skill has missing source case")
                                support[missing_id] = AgentCase.model_validate(row["data"])
                        parts = [prior_app]
                        if added_ids:
                            parts.append(applicability([support[i] for i in added_ids]))
                        bound = protein_scope(parts)
                    else:
                        for missing_id in skill.source_case_ids:
                            if missing_id not in support:
                                row = await self.access(NativeArchive.get, memory_id=missing_id, owner="agent")
                                if row is None or row["memory_type"] != "agent_case":
                                    raise ValueError("Skill has missing source case")
                                support[missing_id] = AgentCase.model_validate(row["data"])
                        bound = applicability([support[i] for i in skill.source_case_ids])
                    # Updating a legacy skill must not copy its old review onto new prose.
                    data = skill.model_dump(mode="json", exclude={"evidence_review", "skill_origin"})
                    data.update(cluster_id="scope-" + digest(bound)[:20], applicability=bound)
                    skill = AgentSkill.model_validate(data)
                    decision = diagnostics["skill_decisions"][-1]
                    decision["outcomes"][index].update(skill_id=skill.id, product_sha256=digest(data))
                    new_skills[skill.id] = skill
                    emit("agent_skill", skill.id, skill, [cid])
        if user_cells:
            profile = await ProfileExtractor(llm=llm).aextract(
                user_cells,
                sender_id=self.user_id,
                old_profile=Profile.model_validate(state["user_profile"]) if state["user_profile"] else None,
                output_language=request["output_language"],
            )
            emit(
                "user_profile",
                "user-profile",
                profile,
                ["cell-" + digest([claim["id"], i])[:24] for i in range(len(cells))],
            )
            old = AgentProfileUpdate.model_validate(state["agent_profile"] or {})
            # Occurrences are distinct sessions, not cell count or repeated stores.
            pending = []
            for signal in old.signals:
                sessions = list(getattr(signal, "session_ids", []))
                count = signal.occurrences - (request["session_id"] in sessions)
                pending.append(signal.model_copy(update={"occurrences": max(0, count)}))
            whole = MemCell(items=[m for c in user_cells for m in c.items], timestamp=user_cells[-1].timestamp)
            update = await AgentProfileExtractor(llm=llm).aextract(
                whole, soul_md=old.new_soul_md, agents_md=old.new_agents_md, pending_signals=pending
            )
            signals = {s.key: s for s in old.signals}
            for signal in update.signals:
                prior = signals.get(signal.key)
                sessions = set(getattr(prior, "session_ids", [])) if prior else set()
                sessions.add(request["session_id"])
                signals[signal.key] = signal.model_copy(
                    update={"session_ids": sorted(sessions), "occurrences": len(sessions)}
                )
            if len(signals) > 128:
                raise ValueError("Pending agent profile signals exceed budget")
            update = update.model_copy(update={"signals": list(signals.values())})
            emit(
                "agent_profile",
                "agent-profile",
                update,
                ["cell-" + digest([claim["id"], i])[:24] for i in range(len(cells))],
            )
        return list(outputs.values()), [m.model_dump(mode="json") for m in detected.tail], diagnostics
