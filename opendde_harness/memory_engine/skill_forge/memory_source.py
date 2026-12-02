"""MemorySkillSource — re-emit ``MemoryBackend`` agent-track hits as RouterHits.

This is the source through which **the self-evolving skill track**
plugs into the router. The backend's ``recall(agent_id=...)``
returns :class:`Memory` records; we re-wrap them as :class:`RouterHit`
with the ``memory/`` prefix so :class:`SkillForgeRouter` can RRF-fuse them
against Local + Mass.

The source is **host code, not part of any plugin**. The actual
backend behind it can be the bundled long-term memory plugin or any other
:class:`MemoryBackend` adapter — for a backend that doesn't carry an
agent track (mem0 / MemOS / Letta), ``recall`` returns an empty list
and the source gracefully degrades.

Why we accept the ``agent_id`` in the constructor rather than at
search-time: it's a host-policy decision (driven by the agent's
config), not a per-query value. Putting it in ``__init__`` means each
``search`` stays cheap and there's exactly one place to audit who the
agent owner is.
"""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING, Any

from opendde_harness.memory_engine.skill_forge.types import RouterHit

if TYPE_CHECKING:
    from opendde_harness.memory_engine.backend import MemoryBackend

logger = logging.getLogger(__name__)


def _stable_id_for(text: str) -> str:
    """Stable 12-hex-char fingerprint when the backend omits an id.

    EverMem returns proper ids; this is a safety net for adapters
    (mem0 / Letta) whose hit objects might not carry one. Same text
    always hashes to the same id, so feedback dispatch still has a
    consistent key even without an upstream id."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _short_name_for(text: str) -> str:
    """Display-name fallback: first non-blank line truncated to 40 chars."""
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line[:40]
    return text[:40]


class MemorySkillSource:
    """Adapter that turns ``backend.recall(agent_id=...)`` into the
    third member of :class:`SkillForgeRouter`'s source set.

    ``weight = 0.9`` sits between Local (1.0 — most trusted, hand-
    curated) and Mass (0.8 — imported, may not match project
    conventions). Self-evolved skills are task-specific (so we trust
    them more than Mass) but unvalidated by humans (so we trust them
    less than Local).
    """

    name: str = "memory"
    weight: float = 0.9

    def __init__(
        self,
        backend: "MemoryBackend",
        agent_id: str,
        *,
        app_id: str | None = None,
        project_id: str | None = None,
        memory_type: str | None = None,
        recall_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self._backend = backend
        self._agent_id = agent_id
        self._app_id = app_id
        self._project_id = project_id
        self._memory_type = memory_type
        self._recall_kwargs = dict(recall_kwargs or {})

    async def search(
        self,
        query: str,
        history: list[dict[str, Any]],
        k: int,
    ) -> list[RouterHit]:
        # ``history`` isn't forwarded today — the Protocol surface for
        # ``MemoryBackend.recall`` is intentionally small (query +
        # track id + top_k). When EverMem grows a "rerank by conversation
        # context" mode, we'll add an optional field here that
        # backends can ignore.
        del history

        scoped = getattr(self._backend, "recall_scoped", None)
        if self._app_id is not None and callable(scoped):
            hits = await scoped(
                query,
                agent_id=self._agent_id,
                top_k=k,
                app_id=self._app_id,
                project_id=self._project_id,
                **self._recall_kwargs,
            )
        elif self._memory_type == "agent_skill" and callable(getattr(self._backend, "recall_skills", None)):
            hits = await self._backend.recall_skills(query, agent_id=self._agent_id, top_k=k)
        else:
            hits = await self._backend.recall(query, agent_id=self._agent_id, top_k=k)

        out: list[RouterHit] = []
        for m in hits:
            if self._memory_type is not None and (m.metadata or {}).get("type") != self._memory_type:
                continue
            native_id = (m.metadata.get("id") if m.metadata else None) or _stable_id_for(m.text)
            name = (m.metadata.get("name") if m.metadata else None) or _short_name_for(m.text)
            out.append(
                RouterHit(
                    qualified_id=f"memory/{native_id}",
                    name=name,
                    content=m.text,
                    score=m.score,
                    meta={
                        "source": "memory",
                        # The original Memory.metadata flows through —
                        # the after-turn feedback dispatcher reads
                        # things like ``owner_type`` / ``episode_type``
                        # / confidence when forming feedback signals.
                        **(m.metadata or {}),
                    },
                ),
            )
        return out


__all__ = ["MemorySkillSource"]
