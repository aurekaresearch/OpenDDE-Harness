"""Harness MemoryBackend over the local single-writer MV2 service."""

from __future__ import annotations

import asyncio
import json
import logging

from opendde_harness.memory_engine.protea.archive import NativeArchive
from opendde_harness.memory_engine.protea.storage.mv2 import digest
from opendde_harness.memory_engine.protea.utils.constants import (
    SEARCH_TOP_K_MAX,
    SEARCH_TOP_K_MIN,
)

log = logging.getLogger(__name__)


def protocol_id(config):
    from opendde_harness.plugin.protein_design.core.runtime import evaluation_protocol_id

    return evaluation_protocol_id(config)


def evaluation_objective(config):
    return dict(
        metric=config.objective_key,
        direction="lower" if config.minimize else "higher",
        evaluator="opendde-harness",
        evaluator_version=protocol_id(config),
        cost_unit="candidate_evaluations",
    )


class HarnessBackend:
    requires_llm_provider = True

    def __init__(self, ctx):
        self.settings = ctx.config
        self.project_id = self.settings["project_id"]
        self.app_id = self.settings.get("app_id", "protea")
        self.agent_id = ctx.services.agent_id
        self.user_id = ctx.services.user_id
        self.source = "opendde"
        self._configure_workspace(ctx)
        self.last_error = None
        self._memory_provider = getattr(ctx.services, "provider", None)
        self._memory_model = getattr(ctx.services, "model", None)
        self._memory_store_lock = asyncio.Lock()

    async def _access_async(self, method, **kwargs):
        return await asyncio.to_thread(self._access, method, **kwargs)

    async def start(self):
        await asyncio.to_thread(self._access, NativeArchive.status)
        await asyncio.to_thread(self._access, NativeArchive.status, owner="user")

    async def stop(self):
        # Pending tails are committed in MV2, including tails left by a restart.
        # Failure leaves the tail intact and remains visible to the caller.
        sessions = await asyncio.to_thread(self._access, NativeArchive.sessions)
        errors = []
        for session in sessions:
            try:
                await self._finalize_session(session["session_id"])
            except Exception as exc:
                errors.append(type(exc).__name__ + ": " + str(exc))
        if errors:
            self.last_error = "; ".join(errors)
            raise RuntimeError("Memory tail finalization failed: " + self.last_error)

    async def recall(self, query, *, user_id=None, agent_id=None, top_k=8):
        if (user_id is None) == (agent_id is None):
            return []
        if user_id is not None and user_id != self.user_id:
            raise ValueError("User mismatch")
        if agent_id is not None and agent_id != self.agent_id:
            raise ValueError("Agent mismatch")
        return await self._recall(query, owner="user" if user_id is not None else "agent", top_k=top_k)

    async def recall_skills(self, query, *, agent_id, top_k):
        if agent_id != self.agent_id:
            raise ValueError("Agent mismatch")
        return await self._recall(query, owner="agent", top_k=top_k, memory_type="agent_skill", generic_only=True)

    async def _recall(self, query, *, owner, top_k, target=None, protocol=None, **filters):
        from opendde_harness.memory_engine.backend import Memory

        hits = await asyncio.to_thread(
            self._access,
            NativeArchive.search,
            query=query,
            top_k=top_k,
            target=target,
            protocol=protocol,
            **filters,
            owner=owner,
        )
        from opendde_harness.memory_engine.protea.memory.unified_cases import render_case

        hits = [
            h
            for h in hits
            if not (
                h["memory_type"] == "agent_skill"
                and h["record"]["data"].get("applicability", {}).get("domain") == "protein_design"
            )
        ]
        return [
            Memory(
                text=render_case(h["record"]) if h["memory_type"] == "agent_case" else h["content"],
                score=max(0.0, min(1.0, float(h["score"]))),
                metadata=dict(
                    id=h["case_id"],
                    type=h["memory_type"],
                    name=h["record"]["data"].get("name"),
                    owner_type=owner,
                    record=h["record"],
                ),
            )
            for h in hits
        ]

    async def recall_scoped(
        self,
        query,
        *,
        agent_id,
        top_k,
        app_id,
        project_id,
        target=None,
        include_default=False,
        **kwargs,
    ):
        if (agent_id, app_id, project_id) != (
            self.agent_id,
            self.app_id,
            self.project_id,
        ):
            raise ValueError("Memory scope mismatch")
        from opendde_harness.memory_engine.backend import Memory

        hits = await self.search_multi_modal(
            text=query,
            sequence=kwargs.get("sequence"),
            structure_path=kwargs.get("structure_path"),
            chain_roles=kwargs.get("chain_roles"),
            target=target,
            protocol=kwargs.get("protocol"),
            top_k=top_k,
            include_skills=True,
            conditions=kwargs.get("conditions"),
        )
        return [
            Memory(
                text=h["content"],
                score=h["score"],
                metadata=dict(
                    id=h["case_id"],
                    type="skill" if h.get("memory_type") == "agent_skill" else "case",
                    name=h["record"].get("data", {}).get("name"),
                    applicability=h["record"].get("data", {}).get("applicability"),
                    owner_type="agent",
                    record=h["record"],
                    matches=h.get("matches", []),
                    match_type="multi_modal",
                ),
            )
            for h in hits
        ]

    async def search_multi_modal(
        self,
        text=None,
        sequence=None,
        structure_path=None,
        top_k=10,
        *,
        chain_roles=None,
        target=None,
        protocol=None,
        include_skills=False,
        conditions=None,
    ):
        return await asyncio.to_thread(
            self._access,
            NativeArchive.search,
            query=text,
            memory_type="agent_case",
            sequence=sequence,
            structure_path=structure_path,
            top_k=top_k,
            chain_roles=chain_roles,
            target=target,
            protocol=protocol,
            include_skills=include_skills,
            conditions=conditions,
        )

    def bind_provider(self, provider, model):
        """Bind the active host model; never silently load a different default config."""
        if provider is None or not isinstance(model, str) or not model.strip():
            raise ValueError("Active host provider and model are required")
        self._memory_provider, self._memory_model = provider, model

    async def extract_conversation(self, session_id, messages, *, metadata=None, provider=None, model=None):
        from opendde_harness.memory_engine.protea.memory.extraction import MemoryWriter

        metadata = dict(metadata or {})
        if (
            metadata.get("project_id", self.project_id) != self.project_id
            or metadata.get("app_id", self.app_id) != self.app_id
        ):
            raise ValueError("Memory scope mismatch")
        provider = provider if provider is not None else self._memory_provider
        model = model if model is not None else self._memory_model
        if provider is None or model is None:
            raise RuntimeError("Native memory extraction needs the active host provider; call bind_provider")

        writer = MemoryWriter(
            self._access_async,
            user_id=self.user_id,
            agent_id=self.agent_id,
            provider=provider,
            model=model,
            settings=self.settings,
        )
        async with self._memory_store_lock:
            return await writer.ingest(session_id, messages, metadata=metadata)

    async def store(self, session_id, messages, *, metadata=None):
        try:
            await self.extract_conversation(session_id, messages, metadata=metadata)
            self.last_error = None
            return True
        except Exception as exc:
            self.last_error = type(exc).__name__ + ": " + str(exc)
            log.error("MV2 extraction failed (%s)", type(exc).__name__)
            if (metadata or {}).get("memory_type") == "design_case":
                raise
            return False

    async def _finalize_session(self, session_id, *, provider=None, model=None):
        state = await asyncio.to_thread(self._access, NativeArchive.session, session_id=session_id)
        scope = state.get("tail_scope") or {}
        if not state["tail"]:
            return dict(status="no_pending_tail", session_id=session_id)
        metadata = dict(
            target=scope.get("target"),
            protocol=scope.get("protocol"),
            is_final=True,
            memory_type="design_case" if scope.get("synthetic") else "conversation",
            source_id="finalize-" + digest(state["tail"])[:24],
        )
        return await self.extract_conversation(session_id, [], metadata=metadata, provider=provider, model=model)

    async def record_cycle(self, *, task_id, cycle, config, parent, candidates, skill_id, **kwargs):
        from .design_recording import record_cycle

        return await record_cycle(
            self,
            task_id=task_id,
            cycle=cycle,
            config=config,
            parent=parent,
            candidates=candidates,
            skill_id=skill_id,
            protocol=protocol_id(config),
            **kwargs,
        )


def make_tool(ctx, operation):
    from opendde_harness.agent.tools.base import Tool

    if not ctx.config.get("enabled", False) or operation not in {"recall", "get"}:
        return None
    backend = ctx.services.memory_backend
    if not isinstance(backend, HarnessBackend):
        raise ValueError("MV2 tool requires MV2 memory backend")

    class MemoryTool(Tool):
        external_effects = True
        timeout_seconds = 390

        @property
        def name(self):
            return "memory_" + operation

        @property
        def description(self):
            return (
                "Local, agent-scoped MV2 memory. recall returns compact evidence cards, not full records. "
                "Use memory_get(id=case_id) for original evidence and omitted details. "
            )

        @property
        def parameters(self):
            fields = {
                "recall": {
                    "query": {"type": "string"},
                    "sequence": {"type": "string"},
                    "structure_path": {"type": "string"},
                    "chain_roles": {
                        "type": "object",
                        "additionalProperties": {"type": "string", "enum": ["target", "binder"]},
                    },
                    "target": {"type": "string"},
                    "protocol": {"type": "string"},
                    "top_k": {
                        "type": "integer",
                        "minimum": SEARCH_TOP_K_MIN,
                        "maximum": SEARCH_TOP_K_MAX,
                    },
                },
                "get": {"id": {"type": "string"}, "memory_type": {"type": "string"}},
            }[operation]
            return {
                "type": "object",
                "properties": fields,
                "required": ["id"] if operation == "get" else [],
                "additionalProperties": False,
            }

        async def execute(self, **kwargs):
            if operation == "recall":
                args = dict(kwargs)
                args["text"] = args.pop("query", None)
                if not any(args.get(k) for k in ("text", "sequence", "structure_path")):
                    raise ValueError("Provide query, sequence or structure_path")
                result = await backend.search_multi_modal(**args)
            else:
                result = await asyncio.to_thread(
                    backend._access, NativeArchive.get, memory_id=kwargs["id"], memory_type=kwargs.get("memory_type")
                )
            return json.dumps(result, ensure_ascii=False)

    return MemoryTool()
