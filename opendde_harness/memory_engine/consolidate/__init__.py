"""The readable long-term memory files (user.md + episodes.md).

:class:`MemoryStore` is the single owner of both: the section-aware read the
prompt uses, the episode append, the one-section profile splice, and the
transactional discipline behind all of them -- one advisory lock, atomic writes
through a unique temp file, and a versioned state file whose damaged contents are
preserved rather than reset.

These files may still contain user-maintained context from older workspaces.
"""

from opendde_harness.memory_engine.consolidate.consolidator import MemoryStore

__all__ = ["MemoryStore"]
