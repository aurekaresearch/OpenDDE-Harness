"""Inspect the embedded memory installation without opening an archive."""

from dataclasses import dataclass
from importlib.util import find_spec


@dataclass
class MemoryInfo:
    backend: str | None = None
    root: str | None = None
    broken: bool = False
    disabled_reason: str | None = None


def probe_memory(config):
    backend = config.memory.backend
    if backend != "protea":
        return MemoryInfo(backend=backend)
    settings = config.plugins.config.get("protea", {})
    project = settings.get("project_id", "default")
    try:
        from opendde_harness.memory_engine.protea.storage.mv2 import safe_id

        root = config.workspace_path / ".protea" / safe_id(project)
    except (ImportError, ValueError) as exc:
        return MemoryInfo(backend=backend, broken=True, disabled_reason=str(exc))
    missing = any(find_spec(name) is None for name in ("opendde_harness.memory_engine.protea", "memvid_sdk"))
    return MemoryInfo(backend=backend, root=str(root), broken=missing)


def render_memory(console, memory):
    if memory.disabled_reason:
        console.print(f"  Disabled: {memory.disabled_reason}; recall returns nothing.")
    elif memory.backend == "protea":
        console.print(f"  Archive:    {memory.root}")
        console.print("  Runtime:    missing Protea or MV2" if memory.broken else "  Runtime:    embedded Protea / MV2")
