"""Explicit, non-blocking long-term memory hooks for protein design runs."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from opendde_harness.memory_engine.backend import MemoryBackend
from opendde_harness.memory_engine.skill_forge.memory_source import MemorySkillSource, _stable_id_for
from opendde_harness.memory_engine.skill_forge.router import SkillForgeRouter
from opendde_harness.plugin.protein_design.agents.skills import LearnedSkill

logger = logging.getLogger(__name__)

_COLLAPSED_ENGLISH_TOKEN = re.compile(r"(?=[A-Za-z]{48,})(?=[A-Za-z]*[a-z])[A-Za-z]+")


class DesignMemory:
    def __init__(
        self,
        backend: MemoryBackend | None,
        *,
        agent_id: str,
        app_id: str = "protein-design",
        project_id: str | None = None,
        pending_dir: Path | None = None,
        startup_error: str | None = None,
    ) -> None:
        self._backend = backend
        self._agent_id = agent_id
        self._app_id = app_id
        self._project_id = project_id
        self._pending_dir = pending_dir
        self._startup_error = startup_error
        self._write_scope = {"agent_id": agent_id, "project_id": project_id, "app_id": app_id}

    async def retrieve(
        self,
        target: str,
        query: str,
        *,
        top_k: int = 8,
        sequence=None,
        structure_path=None,
        chain_roles=None,
        protocol=None,
        conditions=None,
    ) -> list[str]:
        hits = await self._recall(
            target,
            query,
            top_k=top_k,
            sequence=sequence,
            structure_path=structure_path,
            chain_roles=chain_roles,
            protocol=protocol,
            conditions=conditions,
        )
        return [hit.text for hit in hits if (hit.metadata or {}).get("type") != "skill" and hit.text.strip()]

    async def retrieve_bundle(
        self,
        target: str,
        query: str,
        *,
        top_k: int = 8,
        sequence=None,
        structure_path=None,
        chain_roles=None,
        protocol=None,
        conditions=None,
    ) -> tuple[list[str], list[LearnedSkill]]:
        """Retrieve both cases and advisory skills in one scoped multimodal recall."""
        hits = await self._recall(
            target,
            query,
            top_k=top_k,
            sequence=sequence,
            structure_path=structure_path,
            chain_roles=chain_roles,
            protocol=protocol,
            conditions=conditions,
        )
        memories = [hit.text for hit in hits if (hit.metadata or {}).get("type") != "skill" and hit.text.strip()]
        learned = self._learned_from_memories(
            [hit for hit in hits if (hit.metadata or {}).get("type") == "skill"],
            top_k=top_k,
        )
        return memories, learned

    @staticmethod
    def _skill_payload(text: str, metadata: dict[str, Any]) -> tuple[str, str]:
        """Resolve full Tier-2 body (for ``use_skill``) and Tier-1 catalog description.

        Protea's ``skill_card()`` clips long skills for inline chat prompts, while
        SkillForge only shows a one-line catalog entry up front and loads the full
        body on demand via ``use_skill``. Prefer the complete archived content when
        present in ``metadata["record"]["data"]``.
        """
        record = metadata.get("record")
        data = record.get("data") if isinstance(record, dict) else None
        description = str(
            (data.get("description") if isinstance(data, dict) else None) or metadata.get("description") or ""
        ).strip()
        full_body = data.get("content") if isinstance(data, dict) else None
        if isinstance(full_body, str) and full_body.strip():
            body = full_body.strip()
            caveat = "Note: Advisory heuristic from prior design cycles; transfer is unvalidated."
            if caveat not in body:
                body = f"{body}\n\n{caveat}"
            return body, description
        return text, description

    def _learned_from_memories(self, hits: list[Any], *, top_k: int) -> list[LearnedSkill]:
        learned: list[LearnedSkill] = []
        seen: set[str] = set()
        for hit in hits:
            raw_text = getattr(hit, "text", "") or ""
            metadata = getattr(hit, "metadata", None) or {}
            content, description = self._skill_payload(raw_text, metadata)
            if not content.strip():
                continue
            native_id = str(metadata.get("id") or _stable_id_for(content))
            if native_id in seen:
                continue
            seen.add(native_id)
            if self._has_collapsed_english_prose(content):
                logger.warning(
                    "Ignoring malformed learned skill %r: English word boundaries were removed during generation",
                    metadata.get("name") or native_id,
                )
                continue
            name = str(metadata.get("name") or self._frontmatter_value(content, "name") or "")
            roles_value = metadata.get("roles") or self._frontmatter_value(content, "role") or "design"
            roles = tuple(part.strip() for part in re.split(r"[,|]", str(roles_value)) if part.strip())
            learned.append(
                LearnedSkill(
                    name=name,
                    content=content,
                    roles=roles,
                    native_id=native_id,
                    score=float(getattr(hit, "score", 0.0)),
                    description=description,
                )
            )
            if len(learned) >= top_k:
                break
        return learned

    async def retrieve_skills(
        self,
        target: str,
        query: str,
        *,
        top_k: int = 8,
        sequence=None,
        structure_path=None,
        chain_roles=None,
        protocol=None,
        conditions=None,
    ) -> list[LearnedSkill]:
        if self._backend is None:
            return []
        recall_kwargs: dict[str, Any] = {}
        if hasattr(self._backend, "search_multi_modal"):
            recall_kwargs = {
                "target": target,
                "sequence": sequence,
                "structure_path": structure_path,
                "chain_roles": chain_roles,
                "protocol": protocol,
                "conditions": conditions,
            }
        source = MemorySkillSource(
            self._backend,
            self._agent_id,
            app_id=self._app_id,
            project_id=self._project_id or target,
            memory_type="skill",
            recall_kwargs=recall_kwargs,
        )
        router = SkillForgeRouter([source], dedup_by="qualified_id")
        hits = await router.select(f"target={target}; {query}", [], k=top_k)
        learned: list[LearnedSkill] = []
        for hit in hits:
            metadata = hit.meta or {}
            content, description = self._skill_payload(hit.content, metadata)
            if not content.strip():
                continue
            if self._has_collapsed_english_prose(content):
                logger.warning(
                    "Ignoring malformed learned skill %r: English word boundaries were removed during generation",
                    metadata.get("name") or metadata.get("id"),
                )
                continue
            name = str(metadata.get("name") or self._frontmatter_value(content, "name") or "")
            roles_value = metadata.get("roles") or self._frontmatter_value(content, "role") or "design"
            roles = tuple(part.strip() for part in re.split(r"[,|]", str(roles_value)) if part.strip())
            learned.append(
                LearnedSkill(
                    name=name,
                    content=content,
                    roles=roles,
                    native_id=hit.qualified_id.split("/", 1)[1],
                    score=float(hit.score),
                    description=description,
                )
            )
        return learned

    async def _recall(self, target: str, query: str, *, top_k: int, **modalities) -> list[Any]:
        if self._backend is None:
            return []
        try:
            scoped_recall = getattr(self._backend, "recall_scoped", None)
            if not callable(scoped_recall):
                return []
            return await scoped_recall(
                f"target={target}; {query}",
                agent_id=self._agent_id,
                top_k=top_k,
                **({"target": target, **modalities} if hasattr(self._backend, "search_multi_modal") else {}),
                app_id=self._app_id,
                project_id=self._project_id or target,
            )
        except Exception as exc:
            logger.warning("protein-design memory recall failed: %s", exc)
            return []

    @staticmethod
    def _frontmatter_value(content: str, key: str) -> str | None:
        match = re.search(rf"(?m)^\s*{re.escape(key)}\s*:\s*([^\n]+)$", content)
        return match.group(1).strip() if match else None

    @staticmethod
    def _has_collapsed_english_prose(content: str) -> bool:
        """Reject unusable LLM output whose English spaces were stripped.

        A long mixed/lower-case alphabetic token is not valid prose.  Uppercase
        protein sequences are deliberately excluded so a skill may still quote
        a full amino-acid sequence without being rejected.
        """
        return _COLLAPSED_ENGLISH_TOKEN.search(content) is not None

    async def retry_pending_cycles(self, task_id: str) -> None:
        from opendde_harness.plugin.protein_design.core.contracts import WorkflowConfig

        if self._pending_dir is None or not callable(getattr(self._backend, "record_cycle", None)):
            return
        for path in sorted(self._pending_dir.glob("cycle-*.json")):
            try:
                receipt = json.loads(path.read_text())
                pending = receipt["request"]
                pending_task_id = pending["task_id"]
            except Exception as exc:
                self._quarantine_pending(path, exc)
                continue
            if receipt.get("scope") != self._write_scope or pending_task_id != task_id:
                logger.warning("Skipping pending memory file %s: scope or task mismatch", path)
                continue
            try:
                pending["config"] = WorkflowConfig.model_validate(pending["config"])
            except Exception as exc:
                self._quarantine_pending(path, exc)
                continue
            try:
                await self._backend.record_cycle(**pending)
                path.unlink()
            except Exception as exc:
                logger.warning("Memory repair remains pending at %s: %s", path, exc)
                break

    @staticmethod
    def _quarantine_pending(path: Path, exc: Exception) -> None:
        quarantined = path.with_name(f"quarantined-{path.name}")
        try:
            path.replace(quarantined)
        except OSError:
            pass
        logger.warning("Quarantined unreadable pending memory file %s: %s", path, exc)

    async def record_native_cycle(self, **cycle) -> bool | None:
        """True for a native write, False for unsupported, None for a failed native write."""
        error = self._startup_error
        if error is None:
            if not callable(getattr(self._backend, "record_cycle", None)):
                return False
            await self.retry_pending_cycles(cycle["task_id"])
            try:
                await self._backend.record_cycle(**cycle)
                return True
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        logger.warning("Memory unavailable for task %s cycle %s: %s", cycle["task_id"], cycle["cycle"], error)
        if self._pending_dir is not None:
            from pydantic_core import to_jsonable_python

            from opendde_harness.plugin.protein_design.core.detached import TaskFileStore

            path = self._pending_dir / f"cycle-{cycle['cycle']:08d}.json"
            try:
                TaskFileStore._write_json(
                    path, {"error": error, "scope": self._write_scope, "request": to_jsonable_python(cycle)}
                )
            except Exception:
                logger.exception("Could not save pending memory write at %s", path)
        return None
