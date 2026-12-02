"""Workspace-bound memory and observation storage."""

from __future__ import annotations

import logging
import threading

from .core import ProteaMemory
from .storage.mv2 import ArchiveWriteUncertain, MV2Archive, safe_id


class NativeArchive:
    def __init__(self, root, *, project, user_id, agent_id, embedder, artifact_roots=()):
        self.project = safe_id(project)
        self.identities = {"user": safe_id(user_id), "agent": safe_id(agent_id)}
        self.archive = MV2Archive(root, embedder=embedder)
        marker = self.archive.get("agent", "system", "metadata", "project")
        if marker is not None and marker.get("project") != self.project:
            self.archive.close()
            raise ValueError("Archive belongs to a different project")
        if marker is not None and marker.get("skill_format") != "unified-v1":
            self.archive.close()
            raise ValueError("Unsupported archive format; start a fresh unified skill archive")
        if marker is None:
            if self.archive.stats()["records"]:
                self.archive.close()
                raise ValueError("Existing unbound archive needs explicit project migration")
            self.archive.put(
                "agent",
                "system",
                "metadata",
                "project",
                {"id": "project", "project": self.project, "skill_format": "unified-v1"},
                text="Project identity",
            )
        self.memories = {
            owner: ProteaMemory(
                root,
                owner_type=owner,
                owner_id=ident,
                archive=self.archive,
                artifact_roots=artifact_roots,
            )
            for owner, ident in self.identities.items()
        }
        from .storage.extracted_memory import ExtractedMemoryStore

        try:
            self.extracted = ExtractedMemoryStore(self.archive, self.identities)
        except BaseException:
            self.archive.close()
            raise
        from .memory.unified_cases import UnifiedCases

        self.unified_cases = UnifiedCases(self.memories["agent"], self.extracted)
        self.lock = threading.RLock()
        for memory in self.memories.values():
            memory.write_lock = self.lock

    def search(self, *, query=None, owner="agent", **filters):
        return self.unified_cases.search(owner=owner, text=query, **filters)

    def prepare(self, **kwargs):
        return self.unified_cases.prepare(**kwargs)

    def get(self, *, memory_id, owner="agent", memory_type=None):
        return self.extracted.get(owner, memory_id=memory_id, memory_type=memory_type)

    def profile(self, *, owner):
        rows = self.extracted.records(owner, memory_type=f"{owner}_profile", limit=1)
        return rows[0] if rows else None

    def sessions(self):
        return self.extracted.sessions()

    def session(self, *, session_id):
        return self.extracted.state(session_id=session_id)

    def begin(self, **kwargs):
        return self.extracted.begin(**kwargs)

    def commit(self, **kwargs):
        try:
            return self.extracted.commit(**kwargs)
        except ArchiveWriteUncertain:
            self.reopen()
            return self.extracted.commit(**kwargs)

    def fail(self, **kwargs):
        try:
            return self.extracted.fail(**kwargs)
        except ArchiveWriteUncertain:
            self.reopen()
            return self.extracted.fail(**kwargs)

    def observation(self, id):
        return self.memories["agent"].observation(id)

    def record_observation(self, observation):
        ident = self.memories["agent"].record_observation(observation)
        return dict(id=ident, record=self.observation(ident))

    def record_observations(self, observations):
        idents = self.memories["agent"].record_observations(observations)
        return [dict(id=ident, record=self.observation(ident)) for ident in idents]

    def status(self, owner="agent"):
        stats = self.memories[owner].stats()
        from .storage.extracted_memory import PRODUCTS, VERSION

        counts = {kind: self.extracted.count(owner, memory_type=kind) for kind in PRODUCTS}
        stats["total_skills"] = counts["agent_skill"]
        stats["total_cases"] = counts["agent_case"]
        stats["native_memory"] = dict(
            version=VERSION,
            products={kind: counts[kind] for kind, (track, _) in PRODUCTS.items() if track == owner},
        )
        if owner == "agent":
            stats["native_memory"]["jobs"] = self.extracted.jobs()
            stats["native_memory"]["budget_pending_count"] = sum(
                len(job["budget_pending"]) for job in stats["native_memory"]["jobs"]
            )
        return stats

    def reopen(self):
        """Drain requests, then atomically replace all archive-dependent bindings."""
        with self.lock:
            root, embedder = self.archive.root, self.archive.embedder
            artifact_roots = self.memories["agent"].artifact_roots
            self.archive.close()
            archive = MV2Archive(root, embedder=embedder)
            try:
                marker = archive.get("agent", "system", "metadata", "project")
                if (
                    marker is None
                    or marker.get("project") != self.project
                    or marker.get("skill_format") != "unified-v1"
                ):
                    raise ValueError("Archive project identity changed during recovery")
                from .memory.unified_cases import UnifiedCases
                from .storage.extracted_memory import ExtractedMemoryStore

                memories = {
                    owner: ProteaMemory(
                        root, owner_type=owner, owner_id=ident, archive=archive, artifact_roots=artifact_roots
                    )
                    for owner, ident in self.identities.items()
                }
                for memory in memories.values():
                    memory.write_lock = self.lock
                extracted = ExtractedMemoryStore(archive, self.identities)
                unified = UnifiedCases(memories["agent"], extracted)
                stats = archive.stats()
            except BaseException:
                # Keep the new instance reachable if its close fails, retaining
                # its writer lease until an explicit recovery can close it.
                self.archive = archive
                try:
                    archive.close()
                except BaseException:
                    logging.getLogger(__name__).exception("Archive cleanup failed during recovery")
                raise
            self.archive, self.memories = archive, memories
            self.extracted, self.unified_cases = extracted, unified
            return dict(status="reopened", write_blocked=stats.get("write_blocked"))

    def close(self):
        with self.lock:
            self.archive.close()
