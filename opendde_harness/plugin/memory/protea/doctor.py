"""Inspect the embedded memory installation without opening an archive."""

from dataclasses import dataclass
from importlib.util import find_spec


@dataclass
class MemoryInfo:
    backend: str | None = None
    root: str | None = None
    broken: bool = False
    disabled_reason: str | None = None
    embedding_ready: bool | None = None
    mmseqs_path: str | None = None
    mmseqs_error: str | None = None
    foldseek_path: str | None = None
    foldseek_error: str | None = None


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
    if missing:
        return MemoryInfo(backend=backend, root=str(root), broken=True)
    from opendde_harness.memory_engine.protea.memory.text_embeddings import TextEmbeddings
    from opendde_harness.memory_engine.protea.retrieval.binaries import probe_tool

    embedding_ready = TextEmbeddings.is_ready()
    mmseqs_ok, mmseqs_path, mmseqs_err = probe_tool("mmseqs")
    foldseek_ok, foldseek_path, foldseek_err = probe_tool("foldseek")
    return MemoryInfo(
        backend=backend,
        root=str(root),
        broken=False,
        embedding_ready=embedding_ready,
        mmseqs_path=mmseqs_path if mmseqs_ok else None,
        mmseqs_error=None if mmseqs_ok else (mmseqs_err or "not found"),
        foldseek_path=foldseek_path if foldseek_ok else None,
        foldseek_error=None if foldseek_ok else (foldseek_err or "not found"),
    )


def render_memory(console, memory):
    if memory.disabled_reason:
        console.print(f"  Disabled: {memory.disabled_reason}; recall returns nothing.")
    elif memory.backend == "protea":
        console.print(f"  Archive:    {memory.root}")
        console.print("  Runtime:    missing Protea or MV2" if memory.broken else "  Runtime:    embedded Protea / MV2")
        if memory.embedding_ready is not None:
            console.print(
                "  Embeddings: ready (BAAI/bge-small-en-v1.5)"
                if memory.embedding_ready
                else "  Embeddings: [yellow]missing (run ddeharness onboard)[/yellow]"
            )
        if memory.mmseqs_path is not None or memory.mmseqs_error is not None:
            console.print(
                f"  MMseqs2:    {memory.mmseqs_path}"
                if memory.mmseqs_path
                else f"  MMseqs2:    [yellow]{memory.mmseqs_error} (run ddeharness onboard)[/yellow]"
            )
        if memory.foldseek_path is not None or memory.foldseek_error is not None:
            console.print(
                f"  Foldseek:   {memory.foldseek_path}"
                if memory.foldseek_path
                else f"  Foldseek:   [yellow]{memory.foldseek_error} (run ddeharness onboard)[/yellow]"
            )
