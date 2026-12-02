"""Protea's native writer and search engine embedded in the Harness process."""

import json
import threading
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from pathlib import Path

import portalocker

from opendde_harness.memory_engine.protea.archive import NativeArchive
from opendde_harness.memory_engine.protea.memory.text_embeddings import TextEmbeddings
from opendde_harness.memory_engine.protea.storage.mv2 import safe_id
from opendde_harness.plugin.memory.protea.harness import HarnessBackend, make_tool


def _conversation_row(message):
    """Translate pi blocks without copying image bytes or private reasoning into MV2."""
    row = dict(message)
    if row.get("role") == "toolResult":
        row["role"] = "tool"
        row["tool_call_id"] = row.pop("toolCallId", None)
        row.pop("details", None)
    if isinstance(row.get("content"), list):
        parts = []
        calls = list(row.get("tool_calls") or [])
        for block in row["content"]:
            kind = block.get("type") if isinstance(block, dict) else None
            if kind in {"thinking", "redacted_thinking"}:
                continue
            if kind == "toolCall" and row.get("role") == "assistant":
                args = block["arguments"]
                calls.append(
                    {
                        "id": block["id"],
                        "type": "function",
                        "function": {
                            "name": block["name"],
                            "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                        },
                    }
                )
            elif kind in {"text", "input_text", "output_text"} and isinstance(block.get("text"), str):
                parts.append(block)
            else:
                parts.append({"type": "text", "text": block if isinstance(block, str) else f"[{kind or 'content'}]"})
        row["content"] = parts
        if calls:
            row["tool_calls"] = calls
    return row


class EmbeddedBackend(HarnessBackend):
    @staticmethod
    def _memory_route(provider):
        from opendde_harness.providers.base import GenerationSettings

        generation = getattr(provider, "generation", None)
        if isinstance(generation, GenerationSettings) and generation.retries:
            provider = copy(provider)
            provider.generation = replace(generation, retries=0)
        return provider

    def bind_provider(self, provider, model):
        super().bind_provider(self._memory_route(provider), model)

    def bind_session_resolver(self, resolve):
        self._session_binding = resolve

    async def extract_conversation(self, session_id, messages, *, metadata=None, provider=None, model=None):
        if self._session_binding is not None and provider is None and model is None:
            binding = self._session_binding(session_id)
            provider, model = self._memory_route(binding.provider), binding.model
        return await super().extract_conversation(
            session_id, [_conversation_row(m) for m in messages], metadata=metadata, provider=provider, model=model
        )

    async def feedback(self, signals):
        """Usage telemetry is optional; this backend has no usage-based ranking."""

    def _configure_workspace(self, ctx):
        workspace = ctx.services.workspace.resolve()
        self.root = workspace / ".protea" / safe_id(self.project_id)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.artifact_roots = [
            workspace,
            *(Path(p).expanduser().resolve() for p in ctx.config.get("artifact_roots", [])),
        ]
        self.embedder = None
        self._embedder_lock = threading.Lock()
        self._session_binding = None
        self._startup_error = None

    async def start(self):
        self._startup_error = None
        try:
            await super().start()
        except Exception as exc:
            self._startup_error = str(exc) or type(exc).__name__
            raise

    @contextmanager
    def _archive_session(self):
        # The TUI and detached design workers can share a workspace. Lease the
        # archive through close, so each process sees the previous commit.
        if self._startup_error is not None:
            raise RuntimeError(f"Protea startup failed: {self._startup_error}")
        with self._embedder_lock:
            if self.embedder is None:
                self.embedder = TextEmbeddings(model_dir=self.settings.get("model_dir"))
        with portalocker.Lock(self.root / "harness.lock", timeout=float(self.settings.get("timeout", 180))):
            service = NativeArchive(
                self.root,
                project=self.project_id,
                user_id=self.user_id,
                agent_id=self.agent_id,
                embedder=self.embedder,
                artifact_roots=self.artifact_roots,
            )

            try:
                yield service
            finally:
                service.close()

    def _access(self, method, **kwargs):
        with self._archive_session() as archive:
            return method(archive, **kwargs)


def make_backend(ctx):
    return EmbeddedBackend(replace(ctx, config={"project_id": "default", "memory_format_repairs": 1, **ctx.config}))


def _tool(ctx, operation):
    if not isinstance(ctx.services.memory_backend, EmbeddedBackend):
        return None
    return make_tool(replace(ctx, config={**ctx.config, "enabled": True}), operation)


def make_recall(ctx):
    return _tool(ctx, "recall")


def make_get(ctx):
    return _tool(ctx, "get")
