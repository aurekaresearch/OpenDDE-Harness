"""MV2 persistence for native EverAlgo products, with commit-gated visibility.

Algorithms live in the source fork. This module owns identities, revisions and
publication: a partial write never exposes half an extraction to retrieval.
"""

from __future__ import annotations

import threading
import time

from opendde_harness.memory_engine.protea.schemas import (
    AgentCase,
    AgentProfileUpdate,
    AgentSkill,
    AtomicFact,
    Episode,
    Foresight,
    Profile,
)

from ..utils.constants import (
    EXTRACTION_COMMIT_MAX_BYTES,
    MAX_SKILL_RENDER_BYTES,
    MODEL_REQUEST_MAX_BYTES,
    RECORDS_LIMIT_DEFAULT,
    RECORDS_LIMIT_MAX,
    RECORDS_LIMIT_MIN,
    SEARCH_TOP_K_DEFAULT,
    SEARCH_TOP_K_MAX,
    SEARCH_TOP_K_MIN,
)
from .mv2 import digest, safe_id
from .serialization import canonical

VERSION = "everalgo-native-memory-v1"
PRODUCTS = {
    "episode": ("user", Episode),
    "atomic_fact": ("user", AtomicFact),
    "foresight": ("user", Foresight),
    "user_profile": ("user", Profile),
    "reflection": ("user", Episode),
    "agent_case": ("agent", AgentCase),
    "agent_skill": ("agent", AgentSkill),
    "agent_profile": ("agent", AgentProfileUpdate),
}


PROMPT_CONTENT_LIMIT = MAX_SKILL_RENDER_BYTES


def prompt_content(record):
    """Bounded prompt projection: a clipped record is replaced, never truncated silently.

    A cut string ends mid-sentence, so the model reads half a claim and half a
    caveat as if both were complete. Same rule as memory/unified_cases.render_case.
    """
    text = record.get("content") or ""
    if len(text.encode()) <= PROMPT_CONTENT_LIMIT:
        return text
    return (
        f"{record['memory_type']} {record['logical_id']}: stored content exceeds the prompt budget "
        f"({len(text.encode())} bytes). Fetch the full record before relying on it."
    )


def product_text(kind, data):
    """Project authored narrative, never arbitrary serialized fields, into MV2."""
    fields = {
        "episode": ("subject", "episode", "summary"),
        "reflection": ("subject", "episode", "summary"),
        "atomic_fact": ("content",),
        "foresight": ("foresight", "evidence"),
        "user_profile": ("summary",),
        "agent_case": ("task_intent", "approach", "key_insight"),
        "agent_skill": ("name", "description", "content"),
        "agent_profile": ("new_soul_md", "new_agents_md"),
    }[kind]
    text = "\n".join(data.get(k, "") for k in fields if isinstance(data.get(k), str) and data[k])
    if kind == "user_profile":
        text += "\n" + "\n".join(
            r["description"] for k in ("explicit_info", "implicit_traits") for r in data.get(k, [])
        )
    return text.strip()


class ExtractedMemoryStore:
    """Called under the service's writer lock; one active extraction per service."""

    def __init__(self, archive, identities):
        self.archive, self.identities = archive, identities
        # A commit is the only mutation of this history, and it happens under the
        # service writer lock. Caching both derived views turns every read from
        # "parse the whole history" into a cache hit.
        self._index_lock = threading.RLock()
        self._commit_cache = None
        self._active_cache = {}
        self._page_cache = {}
        self._forgotten_sessions = {r["session_id"] for r in self._rows("mcp_forget")}

    def publish(self, owner, row):
        """Write an immutable product. Only its producer's commit marker activates it."""
        self.archive.put(owner, self.identities[owner], "memory", row["id"], row, text=row["content"])

    def _get(self, kind, ident):
        return self.archive.get("agent", self.identities["agent"], "memory_" + kind, ident)

    def _rows(self, kind):
        return self.archive.records("agent", self.identities["agent"], "memory_" + kind)

    def _put(self, kind, ident, record):
        self.archive.put("agent", self.identities["agent"], "memory_" + kind, ident, record, text="")

    def commits(self):
        with self._index_lock:
            if self._commit_cache is None:
                self._commit_cache = sorted(self._rows("commit"), key=lambda r: r["generation"])
            return self._commit_cache

    def _active(self, owner):
        return self._native_active(owner)

    def _native_active(self, owner):
        with self._index_lock:
            cached = self._active_cache.get(owner)
            if cached is not None:
                return cached
            versions = {}
            for batch in self.commits():
                for row in batch["records"]:
                    if row["owner"] == owner:
                        versions[(row["memory_type"], row["logical_id"])] = (
                            row["id"],
                            self._session_forgotten(batch["session_id"]),
                        )
            active = {
                ident
                for (kind, _), (ident, forgotten) in versions.items()
                if not forgotten or kind in {"user_profile", "agent_profile", "agent_skill"}
            }
            self._active_cache[owner] = active
            return active

    def _session_forgotten(self, session_id):
        return session_id.split(".", 1)[0] in self._forgotten_sessions

    def forget_mcp_session(self, *, session_id):
        # Host-bound random MCP root only; never a global delete or a Harness session.
        import re

        if not isinstance(session_id, str) or not re.fullmatch(r"mcp-[0-9a-f]{32}", session_id):
            raise ValueError("Expected a generated MCP session root")
        count = sum(
            1
            for owner in self.identities
            for r in self.active_records(owner)
            if (r.get("session_id") == session_id or r.get("session_id", "").startswith(session_id + "."))
            and r["memory_type"] not in {"user_profile", "agent_profile", "agent_skill"}
        )
        self._put("mcp_forget", session_id, dict(session_id=session_id, timestamp_ms=int(time.time() * 1000)))
        self._forgotten_sessions.add(session_id)
        self._active_cache.clear()
        self._page_cache.clear()
        return dict(
            status="forgotten",
            count=count,
            mode="retrieval_tombstone",
            retained=["profiles", "skills", "raw_audit_records"],
        )

    def list_page(self, owner, *, memory_type=None, page=1, page_size=20):
        if type(page) is not int or page < 1 or type(page_size) is not int or not 1 <= page_size <= 100:
            raise ValueError("Invalid pagination")
        key = (owner, memory_type)
        if key not in self._page_cache:
            self._page_cache[key] = self.archive.record_ids(
                owner,
                self.identities[owner],
                "memory",
                where=self._eligible(owner, memory_type=memory_type),
                order_key=lambda r: (r["generation"], r["id"]),
                reverse=True,
            )
        rows = self._page_cache[key]
        offset = (page - 1) * page_size
        return dict(
            memories=[
                self.archive.get(owner, self.identities[owner], "memory", ident)
                for ident in rows[offset : offset + page_size]
            ],
            total_count=len(rows),
            page=page,
            page_size=page_size,
            has_more=offset + page_size < len(rows),
            order="publication_desc",
        )

    def records(self, owner, *, memory_type=None, limit=RECORDS_LIMIT_DEFAULT, include_retired=False, protocol=None):
        if type(limit) is not int or not RECORDS_LIMIT_MIN <= limit <= RECORDS_LIMIT_MAX:
            raise ValueError(f"limit must be in {RECORDS_LIMIT_MIN}..{RECORDS_LIMIT_MAX}")
        return self.active_records(
            owner, memory_type=memory_type, include_retired=include_retired, protocol=protocol, limit=limit
        )

    def _eligible(self, owner, *, memory_type=None, include_retired=False, protocol=None):
        if memory_type is not None and memory_type not in PRODUCTS:
            raise ValueError("Unknown memory_type")
        active = self._active(owner)
        return lambda r: (
            r["id"] in active
            and (memory_type is None or r["memory_type"] == memory_type)
            and (protocol is None or r.get("protocol") == protocol)
            and (include_retired or not r.get("retired"))
        )

    def active_records(self, owner, *, memory_type=None, include_retired=False, protocol=None, limit=None):
        return self.archive.records(
            owner,
            self.identities[owner],
            "memory",
            where=self._eligible(owner, memory_type=memory_type, include_retired=include_retired, protocol=protocol),
            order_key=lambda r: (r["generation"], r["id"]),
            reverse=True,
            limit=limit,
        )

    def count(self, owner, *, memory_type=None, source=None):
        eligible = self._eligible(owner, memory_type=memory_type)
        return self.archive.count(
            owner,
            self.identities[owner],
            "memory",
            where=lambda r: eligible(r) and (source is None or r.get("source") == source),
        )

    def get(self, owner, *, memory_id, memory_type=None):
        eligible = self._eligible(owner, memory_type=memory_type, include_retired=True)
        direct = self.archive.get(owner, self.identities[owner], "memory", memory_id)
        if direct is not None:
            return direct if eligible(direct) else None
        matches = self.archive.records(
            owner, self.identities[owner], "memory", where=lambda r: eligible(r) and r["logical_id"] == memory_id
        )
        if len(matches) > 1:
            raise ValueError("Ambiguous memory ID; provide the returned memory_type")
        return matches[0] if matches else None

    def search(
        self,
        owner,
        *,
        query,
        top_k=SEARCH_TOP_K_DEFAULT,
        memory_type=None,
        target=None,
        protocol=None,
        exact_scope=False,
        conditions=None,
        native_only=False,
        case_filters=None,
        generic_only=False,
    ):
        if not isinstance(query, str) or not query.strip() or len(query) > 16000:
            raise ValueError("Nonempty bounded query required")
        if type(top_k) is not int or not SEARCH_TOP_K_MIN <= top_k <= SEARCH_TOP_K_MAX:
            raise ValueError(f"top_k must be in {SEARCH_TOP_K_MIN}..{SEARCH_TOP_K_MAX}")
        if memory_type is not None and memory_type not in PRODUCTS:
            raise ValueError("Unknown memory_type")
        from ..memory.query_filters import accepts, conditions_match, validate_filters

        validate_filters(case_filters)
        active = self._active(owner)

        def eligible(row):
            return (
                row["id"] in active
                and accepts(row, case_filters)
                and not row.get("retired")
                and (
                    not generic_only
                    or not (row.get("data", {}).get("applicability", {}).get("domain") == "protein_design")
                )
                and (memory_type is None or row["memory_type"] == memory_type)
                and conditions_match((row["data"].get("protein") or {}).get("conditions"), conditions)
                and (not exact_scope or (row.get("target"), row.get("protocol")) == (target, protocol))
            )

        hits = self.archive.search(
            owner,
            self.identities[owner],
            query,
            kind="memory",
            top_k=top_k,
            target=target,
            protocol=protocol,
            predicate=eligible,
        )
        return [
            dict(
                case_id=h["id"],
                score=h["score"],
                content=prompt_content(h["record"]),
                record=h["record"],
                memory_type=h["record"]["memory_type"],
                match_type="text",
            )
            for h in hits
        ]

    def sessions(self):
        """List only the latest committed, unfinished tail for each session."""
        latest = {}
        for batch in self.commits():
            if batch.get("action") == "ingest":
                latest[batch["session_id"]] = batch
        return [
            dict(session_id=key, tail_items=len(row["tail"]))
            for key, row in latest.items()
            if row.get("tail") and not self._session_forgotten(key)
        ]

    def state(self, *, session_id=None):
        profile = self.records("user", memory_type="user_profile", limit=1)
        agent = self.records("agent", memory_type="agent_profile", limit=1)
        batches = self.commits()
        session = [
            b
            for b in batches
            if b["session_id"] == session_id
            and b.get("action") == "ingest"
            and not self._session_forgotten(b["session_id"])
        ]
        return dict(
            version=VERSION,
            identities=self.identities,
            generation=batches[-1]["generation"] if batches else 0,
            user_profile=profile[0]["data"] if profile else None,
            agent_profile=agent[0]["data"] if agent else None,
            tail=session[-1]["tail"] if session else [],
            tail_scope=session[-1].get("scope") if session else None,
        )

    def begin(self, *, request):
        if not isinstance(request, dict) or request.get("version") != VERSION:
            raise ValueError("Native extraction version required")
        session_id = safe_id(request["session_id"])
        repair = request.get("repair_of_job_id")
        if repair:
            original = self._get("job", safe_id(repair))
            if not original or not self._get("commit", repair) or original["request"].get("action") != "ingest":
                raise ValueError("Protein repair requires a committed source ingestion")
            if session_id != original["request"]["session_id"] or canonical(request["messages"]) != canonical(
                original["request"]["messages"]
            ):
                raise ValueError("Protein repair must retain exact original source messages")
            if request.get("scope") != original["request"].get("scope"):
                raise ValueError("Protein repair must retain the original scope")
            if (request.get("scope") or {}).get("synthetic"):
                decisions = self._get("commit", repair).get("diagnostics", {}).get("case_decisions", [])
                if not decisions or not all(d.get("reason") == "case_output_incomplete" for d in decisions):
                    raise ValueError("Design repair requires an incomplete case extraction")
                if request.get("repair_message_ids") is not None:
                    raise ValueError("Design repair requires the complete design cycle")
                current_id = "ingest-" + digest(request)[:32]
                if any(
                    c["id"] != current_id
                    and c.get("diagnostics", {}).get("repair_of_job_id") == repair
                    and any(r["memory_type"] == "agent_case" for r in c["records"])
                    for c in self.commits()
                ):
                    raise ValueError("A case was already published for this design repair")
            if not request.get("is_final"):
                raise ValueError("Protein repair must be final")
            if request.get("repair_message_ids") is not None:
                selected = request["repair_message_ids"]
                from ..memory.chat_protein import chat_manifests
                from ..memory.extraction import conversation_items

                wires = conversation_items(
                    request["messages"],
                    session_id=session_id,
                    user_id=self.identities["user"],
                    agent_id=self.identities["agent"],
                    ingested_at_ms=1,
                )
                known = {g["source_message_id"] for g in chat_manifests([m.model_dump(mode="json") for m in wires])}
                if (
                    not isinstance(selected, list)
                    or not selected
                    or any(not isinstance(v, str) for v in selected)
                    or len(set(selected)) != len(selected)
                    or set(selected) - known
                ):
                    raise ValueError("Invalid repair message selection")
        if self._session_forgotten(session_id):
            raise ValueError("MCP session was forgotten")
        if len(canonical(request).encode()) > MODEL_REQUEST_MAX_BYTES:
            raise ValueError(f"Extraction input exceeds {MODEL_REQUEST_MAX_BYTES} bytes; no silent truncation")
        ident = "ingest-" + digest(request)[:32]
        retry = request.get("retry_of_job_id")
        if retry is not None:
            original_request = dict(request)
            del original_request["retry_of_job_id"]
            if request["action"] != "ingest" or retry != "ingest-" + digest(original_request)[:32]:
                raise ValueError("Retry requires the exact original ingestion")
            failure = self._get("failure", retry) or {}
            receipts = failure.get("receipts") or []
            last = receipts[-1] if receipts else {}
            error_type = failure.get("error", {}).get("type")
            truncated = error_type == "IncompleteModelReply" and last.get("finish_reason") == "length"
            malformed = (
                error_type == "LLMOutputError" and last.get("finish_reason") == "stop" and last.get("schema_error")
            )
            if not (truncated or malformed) or self._get("publication", retry) or self._get("commit", retry):
                raise ValueError("Retry requires a confirmed output-length or schema failure")
        previous = self._get("job", ident)
        if previous:
            result = self._get("commit", ident) or self._get("failure", ident)
            if result and result.get("status") == "failed" and retry is None:
                successor = "ingest-" + digest(dict(request, retry_of_job_id=ident))[:32]
                recovered = self._get("commit", successor)
                if recovered:
                    return dict(claimed=False, id=successor, status="completed", result=recovered)
            pending = self._get("publication", ident)
            if result is None and pending is not None:
                result = self._finish_publication(ident, pending)
            return dict(
                claimed=False,
                id=ident,
                status="completed" if self._get("commit", ident) else "failed" if result else "running_or_interrupted",
                result=result,
            )
        for job in self._rows("job"):
            prior = job.get("request", {})
            if (
                job["id"] != retry
                and (request.get("immutable_event") or prior.get("immutable_event"))
                and request.get("source_id")
                and (request["session_id"], request["source_id"]) == (prior.get("session_id"), prior.get("source_id"))
            ):
                raise ValueError("Immutable experiment event changed on retry")
            if not self._get("commit", job["id"]) and not self._get("failure", job["id"]):
                raise RuntimeError(
                    "An extraction is running or interrupted: "
                    + job["id"]
                    + ". Inspect with memory_jobs, then acknowledge that exact job with "
                    "memory_fail(job_id=..., error=...) before any new paid work"
                )
        state = self.state(session_id=session_id)
        job = dict(
            id=ident, request=request, base_generation=state["generation"], ingested_at_ms=int(time.time() * 1000)
        )
        self._put("job", ident, job)
        return dict(claimed=True, id=ident, state=state, ingested_at_ms=job["ingested_at_ms"])

    def commit(self, *, job_id, outputs, tail, receipts, diagnostics):
        job = self._get("job", job_id)
        if not job:
            raise ValueError("Extraction was not claimed")
        if self._session_forgotten(job["request"]["session_id"]):
            raise ValueError("MCP session was forgotten; cannot publish late results")
        old = self._get("commit", job_id)
        if old:
            if old["result_digest"] != digest(
                dict(outputs=outputs, tail=tail, receipts=receipts, diagnostics=diagnostics)
            ):
                raise ValueError("Completed extraction cannot be replaced")
            return old
        if self._get("failure", job_id):
            raise ValueError("Failed extraction cannot publish")
        if self.state()["generation"] != job["base_generation"]:
            raise ValueError("Extraction state changed before publication")
        if len(canonical(dict(outputs=outputs, tail=tail, receipts=receipts)).encode()) > EXTRACTION_COMMIT_MAX_BYTES:
            raise ValueError("Extraction result exceeds storage budget")
        if not isinstance(outputs, list) or len(outputs) > 1000:
            raise ValueError("Invalid output batch")
        from pydantic import TypeAdapter

        from opendde_harness.memory_engine.protea.schemas import ConversationItem

        TypeAdapter(list[ConversationItem]).validate_python(tail)
        generation = job["base_generation"] + 1
        scope = job["request"].get("scope") or {}
        if job["request"].get("repair_of_job_id") and (
            tail
            or any(
                item.get("memory_type") != "agent_case" or not item.get("data", {}).get("protein") for item in outputs
            )
        ):
            raise ValueError("Protein repair may publish agent protein cases only")
        prepared, seen = [], set()
        for item in outputs:
            kind, logical = item["memory_type"], safe_id(item["logical_id"])
            owner, model = PRODUCTS[kind]
            if (kind, logical) in seen:
                raise ValueError("Duplicate output identity")
            seen.add((kind, logical))
            data = model.model_validate(item["data"]).model_dump(mode="json")
            if owner == "user" and data.get("owner_id") != self.identities["user"]:
                raise ValueError("Extracted memory owner mismatch")
            if kind in {"agent_case", "agent_skill"} and data["id"] != logical:
                raise ValueError("Native identity mismatch")
            if kind == "agent_case" and data.get("protein"):
                cells = item.get("source_cell_ids", [])
                if len(cells) != 1:
                    raise ValueError("Protein case requires one prepared source cell")
                prep = self._get("protein_preparation", "protein-" + digest([job_id, cells[0]])[:32])
                if not prep or data["protein"] != prep["protein"] or data.get("case_kind") != "protein_design":
                    raise ValueError("Protein case binding differs from verified preparation")
                if not data.get("evidence_review", {}).get("passed"):
                    raise ValueError("Protein case requires evidence review")
            if kind == "user_profile" and logical != "user-profile":
                raise ValueError("User profile has a single stable identity")
            if kind == "agent_profile" and logical != "agent-profile":
                raise ValueError("Agent profile has a single stable identity")
            ident = "memory-" + digest([job_id, kind, logical])[:32]
            row = dict(
                id=ident,
                logical_id=logical,
                memory_type=kind,
                data=data,
                job_id=job_id,
                generation=generation,
                session_id=job["request"]["session_id"],
                source_cell_ids=item.get("source_cell_ids", []),
                source_episode_ids=item.get("source_episode_ids", []),
                target=scope.get("target"),
                protocol=scope.get("protocol"),
                namespace=dict(owner_type=owner, owner_id=self.identities[owner]),
                content=product_text(kind, data),
                source=VERSION,
                retired=kind == "agent_skill" and data["confidence"] < 0.1,
                online_benefit_established=False,
            )
            prepared.append((owner, row))
        for owner, row in prepared:
            if row["memory_type"] == "agent_skill":
                refs = row["data"]["source_case_ids"]
                if not refs or len(refs) != len(set(refs)):
                    raise ValueError("Skill requires unique source cases")
                for ref in refs:
                    record = next(
                        (r for o, r in prepared if r["logical_id"] == ref and r["memory_type"] == "agent_case"), None
                    )
                    record = record or self.get("agent", memory_id=ref)
                    if (
                        not record
                        or record["memory_type"] != "agent_case"
                        or (record.get("target"), record.get("protocol"))
                        != (scope.get("target"), scope.get("protocol"))
                    ):
                        raise ValueError("Skill source case is missing or outside scope")
        from ..memory.protein_case import applicability

        # Decisions come from the authenticated native writer. Bind the accepted
        # operation to this exact product, independently of caller-supplied labels.
        accepted = {
            (outcome.get("skill_id"), outcome.get("product_sha256")): (decision["case_id"], outcome["index"])
            for decision in diagnostics.get("skill_decisions", [])
            for outcome in decision.get("outcomes", [])
            if outcome.get("skill_id") and outcome.get("reason") is None
        }
        for owner, row in prepared:
            if row["memory_type"] != "agent_skill":
                continue
            data = row["data"]
            sources = []
            for ref in data["source_case_ids"]:
                record = next(
                    (r for _, r in prepared if r["memory_type"] == "agent_case" and r["logical_id"] == ref), None
                )
                record = record or self.get("agent", memory_id=ref)
                sources.append(record["data"])
            expected = applicability(sources)
            if data.get("applicability") != expected:
                raise ValueError("Skill applicability must match its source cases")
            binding = accepted.get((data["id"], digest(data)))
            if (
                not binding
                or binding[0] not in data["source_case_ids"]
                or "evidence_review" in data
                or "skill_origin" in data
            ):
                raise ValueError("Skill requires a matching accepted native extractor operation")
            data["skill_origin"] = dict(
                extractor="AgentSkillExtractor",
                job_id=job_id,
                case_id=binding[0],
                operation_index=binding[1],
                source_case_count=len(sources),
            )
        result = dict(
            id=job_id,
            status="completed",
            generation=generation,
            session_id=job["request"]["session_id"],
            action=job["request"].get("action", "ingest"),
            scope=scope,
            records=[
                dict(id=r["id"], owner=o, memory_type=r["memory_type"], logical_id=r["logical_id"]) for o, r in prepared
            ],
            tail=tail,
            receipts=receipts,
            diagnostics=diagnostics,
            result_digest=digest(dict(outputs=outputs, tail=tail, receipts=receipts, diagnostics=diagnostics)),
        )
        # Persist the complete validated batch and model receipts before publishing
        # any product. Immutable product IDs make replay after a process exit safe.
        publication = dict(prepared=prepared, result=result)
        self._put("publication", job_id, publication)
        return self._finish_publication(job_id, publication)

    def _finish_publication(self, job_id, publication):
        result = publication["result"]
        old = self._get("commit", job_id)
        if old is not None:
            if old != result:
                raise ValueError("Publication differs from completed extraction")
            return old
        job = self._get("job", job_id)
        if not job or self._get("failure", job_id):
            raise ValueError("Publication has no live extraction job")
        if self._session_forgotten(job["request"]["session_id"]):
            raise ValueError("MCP session was forgotten; cannot recover publication")
        if self.state()["generation"] != job["base_generation"]:
            raise ValueError("Extraction state changed before recovery")
        self.archive.put_batch(
            [
                dict(
                    owner_type=owner,
                    owner_id=self.identities[owner],
                    kind="memory",
                    ident=row["id"],
                    record=row,
                    text=row["content"],
                )
                for owner, row in publication["prepared"]
            ]
        )
        with self._index_lock:
            self._put("commit", job_id, result)
            # Publish the new generation to the derived caches before returning.
            self._commit_cache = None
            self._active_cache.clear()
            self._page_cache.clear()
        return result

    def fail(self, *, job_id, error, receipts):
        if not self._get("job", job_id):
            raise ValueError("Extraction was not claimed")
        if self._get("commit", job_id):
            return dict(id=job_id, status="completed")
        old = self._get("failure", job_id)
        if old:
            return old
        publication = self._get("publication", job_id)
        if publication is not None:
            return self._finish_publication(job_id, publication)
        record = dict(id=job_id, status="failed", error=error, receipts=receipts)
        self._put("failure", job_id, record)
        return record

    def jobs(self):
        repaired = {
            c["diagnostics"]["repair_of_job_id"]
            for c in self.commits()
            if c.get("diagnostics", {}).get("repair_of_job_id")
            and any(r["memory_type"] == "agent_case" for r in c["records"])
        }
        jobs = []
        for job in self._rows("job"):
            commit = self._get("commit", job["id"])
            diagnostics = (commit or {}).get("diagnostics", {})
            pending = diagnostics.get("budget_pending", [])
            incomplete = [
                decision
                for decision in diagnostics.get("case_decisions", [])
                if decision.get("reason") == "case_output_incomplete"
            ]
            repaired_case = (job["request"].get("repair_of_job_id") or job["id"]) in repaired
            jobs.append(
                dict(
                    id=job["id"],
                    session_id=job["request"]["session_id"],
                    status="completed"
                    if commit
                    else "failed"
                    if self._get("failure", job["id"])
                    else "running_or_interrupted",
                    needs_attention=bool(pending or (incomplete and not repaired_case)),
                    incomplete_cases=incomplete,
                    budget_pending=pending,
                )
            )
        return jobs
