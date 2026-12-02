from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from opendde_harness.memory_engine.protea.archive import NativeArchive
from opendde_harness.plugin.context import PluginContext, ServiceLocator
from opendde_harness.plugin.memory.protea.backend import make_backend, make_recall


class TestEmbeddings:
    model_name = "test-only"
    dimension = 3

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


@pytest.mark.asyncio
async def test_workspace_backend_reopens_native_archive_and_keeps_scopes(tmp_path):
    ctx = PluginContext(config={}, services=ServiceLocator(tmp_path, "user", "agent"))
    backend = make_backend(ctx)
    backend.embedder = TestEmbeddings()
    await backend.start()
    reply = SimpleNamespace(
        content='{"reasoning":"One topic","boundaries":[]}', tool_calls=[], finish_reason="stop", usage={}
    )
    backend.bind_provider(SimpleNamespace(chat=AsyncMock(return_value=reply)), "fixture")
    receipt = await backend.extract_conversation(
        "run", [{"role": "user", "content": "Remember the trial reference.", "timestamp": 1800000000000}]
    )
    assert receipt["tail"]
    assert (tmp_path / ".protea/default/memory.mv2").is_file()
    reopened = make_backend(ctx)
    reopened.embedder = TestEmbeddings()
    assert reopened._access(NativeArchive.session, session_id="run")["tail"]
    with pytest.raises(ValueError, match="User mismatch"):
        await reopened.recall("reference", user_id="another-user")
    unrelated = make_backend(PluginContext(config={"project_id": "other"}, services=ctx.services))
    unrelated.embedder = TestEmbeddings()
    assert not unrelated._access(NativeArchive.session, session_id="run")["tail"]


@pytest.mark.asyncio
async def test_agent_tool_accepts_sequence_without_text(tmp_path):
    from dataclasses import replace

    ctx = PluginContext(config={}, services=ServiceLocator(tmp_path, "user", "agent"))
    backend = make_backend(ctx)
    backend.embedder = TestEmbeddings()
    tool = make_recall(replace(ctx, services=replace(ctx.services, memory_backend=backend)))
    assert "query" not in tool.parameters["required"]
    assert await tool.execute(sequence="ACDEFGHIK") == "[]"
    with pytest.raises(ValueError, match="Provide"):
        await tool.execute()


def test_embedded_writer_owns_retry_budget(tmp_path):
    from opendde_harness.providers.base import GenerationSettings

    ctx = PluginContext(config={}, services=ServiceLocator(tmp_path, "user", "agent"))
    provider = SimpleNamespace(generation=GenerationSettings(retries=5))
    backend = make_backend(ctx)
    backend.bind_provider(provider, "model")
    assert backend._memory_provider.generation.retries == 0
    assert provider.generation.retries == 5
    assert backend.settings["memory_format_repairs"] == 1


def test_incomplete_case_needs_attention_until_case_is_published(tmp_path):

    service = NativeArchive(tmp_path, project="p", user_id="u", agent_id="a", embedder=TestEmbeddings())
    try:
        store = service.extracted
        store._put("job", "original", {"id": "original", "request": {"session_id": "s"}})
        store._put(
            "commit",
            "original",
            {
                "id": "original",
                "generation": 1,
                "records": [],
                "diagnostics": {"case_decisions": [{"reason": "case_output_incomplete"}]},
            },
        )
        assert store.jobs()[0]["needs_attention"]
        for kind, expected in [("agent_skill", True), ("agent_case", False)]:
            store._put(
                "commit",
                "repair-" + kind,
                {
                    "id": "repair-" + kind,
                    "generation": 2,
                    "records": [{"memory_type": kind}],
                    "diagnostics": {"repair_of_job_id": "original"},
                },
            )
            store._commit_cache = None
            assert store.jobs()[0]["needs_attention"] is expected
    finally:
        service.close()


@pytest.mark.asyncio
async def test_incomplete_summary_returns_original_observation_receipt(monkeypatch):
    from unittest.mock import AsyncMock

    from opendde_harness.plugin.memory.protea.design_recording import record_cycle

    monkeypatch.setattr(
        "opendde_harness.plugin.memory.protea.harness.evaluation_objective",
        lambda config: {"metric": "iptm"},
    )
    observations = {}

    def record(observation):
        observations[observation["id"]] = observation
        return {"id": observation["id"]}

    store = SimpleNamespace(record_observation=record, observation=observations.get)
    backend = SimpleNamespace(
        _archive_session=lambda: nullcontext(store),
        extract_conversation=AsyncMock(
            return_value={"id": "original", "diagnostics": {"case_decisions": [{"reason": "case_output_incomplete"}]}}
        ),
    )
    config = SimpleNamespace(
        target="test", objective_key="iptm", minimize=False, design_type="antibody", hotspots={}, fixed_residues={}
    )
    receipts = await record_cycle(
        backend,
        task_id="task",
        cycle=0,
        config=config,
        parent=None,
        candidates=[{"candidate_id": "seed", "sequence": "AG", "objective": 0.2}],
        skill_id="mock",
        protocol="test",
    )
    assert receipts == [{"id": next(iter(observations))}]
    assert backend.extract_conversation.await_args.kwargs["metadata"]["source_id"] == "task:cycle:0"
    backend.extract_conversation.side_effect = OSError("disk full")
    with pytest.raises(OSError, match="disk full"):
        await record_cycle(
            backend,
            task_id="task",
            cycle=0,
            config=config,
            parent=None,
            candidates=[{"candidate_id": "seed", "sequence": "AG", "objective": 0.2}],
            skill_id="mock",
            protocol="test",
        )


@pytest.mark.asyncio
async def test_cycle_shares_archive_then_releases_it_before_extraction(tmp_path, monkeypatch):
    from opendde_harness.plugin.memory.protea import backend as embedded
    from opendde_harness.plugin.memory.protea.design_recording import record_cycle

    ctx = PluginContext(config={}, services=ServiceLocator(tmp_path, "user", "agent"))
    backend = make_backend(ctx)
    backend.embedder = TestEmbeddings()
    opens = 0
    real_service = embedded.NativeArchive

    def counted(*args, **kwargs):
        nonlocal opens
        opens += 1
        return real_service(*args, **kwargs)

    async def extract(*args, **kwargs):
        # A new handle must be able to access the same workspace before the LLM step.
        other = make_backend(ctx)
        other.embedder = TestEmbeddings()
        assert other._access(NativeArchive.status)["observation_count"] == 4
        return {"diagnostics": {"case_decisions": []}}

    monkeypatch.setattr(embedded, "NativeArchive", counted)
    monkeypatch.setattr(backend, "extract_conversation", extract)
    monkeypatch.setattr("opendde_harness.plugin.memory.protea.harness.protocol_id", lambda config: "test")
    config = SimpleNamespace(
        target="test", objective_key="iptm", minimize=False, design_type="antibody", hotspots={}, fixed_residues={}
    )
    rows = [{"candidate_id": f"seed{i}", "sequence": "AG", "objective": 0.2} for i in range(4)]
    args = dict(task_id="task", cycle=0, config=config, parent=None, candidates=rows, skill_id="mock", protocol="test")
    first = await record_cycle(backend, **args)
    assert opens == 2  # One observation session plus the independent reader.
    retry = await record_cycle(backend, **args)
    assert [r["id"] for r in retry] == [r["id"] for r in first]
    assert opens == 4
    rows[-1]["objective"] = 0.3
    with pytest.raises(ValueError, match="changed on retry"):
        await record_cycle(backend, **args)
    assert backend._access(NativeArchive.observation, id=first[-1]["id"])["outcome"]["objective"] == 0.2


@pytest.mark.asyncio
async def test_pi_batch_preserves_calls_and_omits_private_blocks(tmp_path, monkeypatch):
    from opendde_harness.memory_engine.backend import MemoryBackend
    from opendde_harness.memory_engine.protea.memory.extraction import conversation_items
    from opendde_harness.plugin.memory.protea.harness import HarnessBackend
    from opendde_harness.providers import messages as msg

    captured = AsyncMock()
    monkeypatch.setattr(HarnessBackend, "extract_conversation", captured)
    backend = make_backend(PluginContext(config={}, services=ServiceLocator(tmp_path, "user", "agent")))
    original = [
        msg.user_message([msg.text_block("inspect"), msg.image_block("PRIVATEIMAGE", "image/png")]),
        msg.assistant_message(
            "", reasoning_content="PRIVATECHAIN", tool_calls=[msg.tool_call_block("id1", "read", {"k": 2})]
        ),
        msg.tool_result_message("id1", "read", "done"),
    ]
    assert await backend.store("chat", original)
    rows = captured.await_args.args[1]
    assert "PRIVATE" not in repr(rows)
    assert original[2]["role"] == "toolResult"
    items = conversation_items(rows, session_id="chat", user_id="user", agent_id="agent", ingested_at_ms=1)
    assert items[0].content == "inspect\n[image]"
    assert items[1].tool_calls[0].id == items[2].tool_call_id == "id1"
    assert items[1].tool_calls[0].function.name == "read"
    assert items[2].content == "done"
    assert isinstance(backend, MemoryBackend)
    await backend.feedback({"kind": "skill_usage"})


@pytest.mark.asyncio
async def test_session_extraction_uses_its_own_current_binding(tmp_path, monkeypatch):
    from opendde_harness.plugin.memory.protea.harness import HarnessBackend
    from opendde_harness.providers.base import GenerationSettings

    sent = AsyncMock()
    monkeypatch.setattr(HarnessBackend, "extract_conversation", sent)
    backend = make_backend(PluginContext(config={}, services=ServiceLocator(tmp_path, "user", "agent")))
    provider = SimpleNamespace(generation=GenerationSettings(retries=3))
    routes = {"a": "first", "b": "other"}
    backend.bind_session_resolver(lambda key: SimpleNamespace(provider=provider, model=routes[key]))
    await backend.store("a", [])
    routes["a"] = "switched"
    await backend.store("b", [])
    await backend.store("a", [])
    assert [c.kwargs["model"] for c in sent.await_args_list] == ["first", "other", "switched"]
    assert sent.await_args.kwargs["provider"].generation.retries == 0
    assert provider.generation.retries == 3


@pytest.mark.asyncio
async def test_generic_router_requests_only_skills_before_top_k(tmp_path, monkeypatch):
    from opendde_harness.memory_engine.skill_forge.memory_source import MemorySkillSource

    backend = make_backend(PluginContext(config={}, services=ServiceLocator(tmp_path, "user", "agent")))

    def search(op, *, owner, **args):
        assert op is NativeArchive.search and owner == "agent"
        assert args["memory_type"] == "agent_skill" and args["generic_only"] and args["top_k"] == 1
        return [
            dict(case_id="s", memory_type="agent_skill", content="body", score=1, record={"data": {"name": "Reader"}})
        ]

    monkeypatch.setattr(backend, "_access", search)
    hits = await MemorySkillSource(backend, "agent", memory_type="agent_skill").search("query", [], 1)
    assert [(hit.qualified_id, hit.name) for hit in hits] == [("memory/s", "Reader")]


def test_invalid_project_fails_doctor_and_runtime(tmp_path):
    from opendde_harness.plugin.memory.protea.doctor import probe_memory

    config = {"project_id": "../other"}
    report = probe_memory(
        SimpleNamespace(
            workspace_path=tmp_path,
            memory=SimpleNamespace(backend="protea"),
            plugins=SimpleNamespace(config={"protea": config}),
        )
    )
    assert report.broken and "Invalid memory identifier" in report.disabled_reason
    with pytest.raises(ValueError, match="Invalid memory identifier"):
        make_backend(PluginContext(config=config, services=ServiceLocator(tmp_path, "user", "agent")))


@pytest.mark.asyncio
async def test_failed_native_cycle_is_preserved_and_replayed(tmp_path):
    from opendde_harness.plugin.protein_design.core.contracts import WorkflowConfig
    from opendde_harness.plugin.protein_design.core.memory import DesignMemory

    record = AsyncMock(side_effect=OSError("unavailable"))
    memory = DesignMemory(SimpleNamespace(record_cycle=record), agent_id="agent", pending_dir=tmp_path)
    config = WorkflowConfig(target="fixture")
    cycle = dict(config=config, task_id="task", cycle=3, parent=None, candidates=[], skill_id="test")
    assert await memory.record_native_cycle(**cycle) is None
    assert len(list(tmp_path.glob("*.json"))) == 1
    record.side_effect = None
    different = DesignMemory(SimpleNamespace(record_cycle=record), agent_id="other", pending_dir=tmp_path)
    await different.retry_pending_cycles("task")
    assert record.await_count == 1 and len(list(tmp_path.glob("*.json"))) == 1
    await memory.retry_pending_cycles("task")
    record.assert_awaited_with(**cycle)
    assert not list(tmp_path.glob("*.json"))
    unavailable = DesignMemory(None, agent_id="agent", pending_dir=tmp_path, startup_error="failed to start")
    assert await unavailable.record_native_cycle(**cycle) is None
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_embedding_initialization_leaves_workspace_lock_available(tmp_path, monkeypatch):
    import portalocker

    from opendde_harness.plugin.memory.protea import backend as embedded

    backend = make_backend(PluginContext(config={}, services=ServiceLocator(tmp_path, "user", "agent")))

    def provision(**kwargs):
        with portalocker.Lock(backend.root / "harness.lock", timeout=0):
            return TestEmbeddings()

    monkeypatch.setattr(embedded, "TextEmbeddings", provision)
    assert backend._access(NativeArchive.status)["observation_count"] == 0


def test_case_summary_schema_allows_extended_context_and_observation_bounds():
    from pydantic import ValidationError

    from opendde_harness.memory_engine.protea.memory.agent.evidence_replies import case_summary_schema

    schema = case_summary_schema({"parent_0", "child_1"})
    valid = schema.model_validate(
        {
            "problem": {"text": "p" * 260, "evidence_ids": ["parent_0"]},
            "actions": {"text": "a" * 220, "evidence_ids": ["child_1"]},
            "outcomes": {"text": "o" * 420, "evidence_ids": ["parent_0", "child_1"]},
            "structural_insight": {"text": "s" * 350, "evidence_ids": ["child_1"]},
            "design_advice": {"text": "d" * 350, "evidence_ids": ["child_1"]},
            "applicability": {"text": "k" * 240, "evidence_ids": ["parent_0"]},
            "limitations": {"text": "l" * 450, "evidence_ids": ["child_1"]},
        }
    )
    assert len(valid.outcomes.text) == 420
    assert len(valid.limitations.text) == 450
    with pytest.raises(ValidationError):
        schema.model_validate(
            {
                **valid.model_dump(),
                "limitations": {"text": "l" * 501, "evidence_ids": ["child_1"]},
            }
        )


def test_protein_scope_bounds_hash_lists_while_preserving_source_cases_and_clusters():
    from opendde_harness.memory_engine.protea.memory.protein_case import MAX_APPLICABILITY_HASHES, protein_scope

    values = [
        dict(
            target="CCL24_EPI01",
            protocol="proto",
            source_case_ids=[f"case-{i}"],
            source_case_versions={f"case-{i}": f"v-{i}"},
            sequence_sha256=[f"seq-{i:04d}"],
            structure_sha256=[f"str-{i:04d}"],
            cluster_refs=["interface-stable-1"],
            conditions=[{"design_type": "antibody"}],
        )
        for i in range(95)
    ]
    bound = protein_scope(values)
    assert len(bound["source_case_ids"]) == 95
    assert bound["cluster_refs"] == ["interface-stable-1"]
    assert len(bound["sequence_sha256"]) == MAX_APPLICABILITY_HASHES
    assert len(bound["structure_sha256"]) == MAX_APPLICABILITY_HASHES
    # Incremental merges must stay associative with full recomputation from source cases.
    incremental = protein_scope([protein_scope(values[:70]), protein_scope(values[70:])])
    assert incremental == bound
    assert protein_scope(list(reversed(values))) == bound


def test_text_embeddings_download_falls_back_to_hf_mirror_and_reuses_it(tmp_path, monkeypatch):
    import hashlib

    import httpx

    from opendde_harness.cli import _download as dl
    from opendde_harness.memory_engine.protea.memory.text_embeddings import TextEmbeddings

    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("PROTEA_OFFLINE", raising=False)
    monkeypatch.delenv("PROTEA_EMBEDDING_DIR", raising=False)

    payloads = {
        "config.json": b'{"hidden_size": 384}',
        "model_optimized.onnx": b"onnx-bytes",
        "tokenizer.json": b'{"version": "1.0"}',
    }
    monkeypatch.setattr(
        TextEmbeddings,
        "model_files",
        {name: (len(body), hashlib.sha256(body).hexdigest()) for name, body in payloads.items()},
    )

    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if request.url.host == "huggingface.co":
            raise httpx.ConnectError("Network is unreachable", request=request)
        assert request.url.host == "www.modelscope.cn"
        name = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, content=payloads[name], headers={"Content-Length": str(len(payloads[name]))})

    monkeypatch.setattr(dl, "new_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))

    assert not TextEmbeddings.is_ready(cache_dir=tmp_path)
    target = TextEmbeddings.prepare(cache_dir=tmp_path)
    assert target == (tmp_path / "bge-small-en-v1.5").resolve()
    assert TextEmbeddings.is_ready(cache_dir=tmp_path)
    # Only the first file probes huggingface.co; remaining files go straight to ModelScope domestic mirror.
    assert sum("huggingface.co" in url for url in requested_urls) == 1
    assert sum("www.modelscope.cn" in url for url in requested_urls) == len(payloads)


def test_text_embeddings_download_prefers_explicit_hf_endpoint(monkeypatch):
    from opendde_harness.memory_engine.protea.memory.text_embeddings import TextEmbeddings

    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.internal/hf/")
    sources = TextEmbeddings._download_sources("config.json")
    assert sources[0].startswith("https://mirror.internal/hf/Qdrant/bge-small-en-v1.5-onnx-Q/resolve/")
    assert sources[1].startswith("https://www.modelscope.cn/models/Qdrant/bge-small-en-v1.5-onnx-Q/resolve/")
    assert sources[2].startswith("https://huggingface.co/Qdrant/bge-small-en-v1.5-onnx-Q/resolve/")


def test_bio_tool_prepare_extracts_verifies_and_resolves_from_cache(tmp_path, monkeypatch):
    import io
    import tarfile

    import httpx

    from opendde_harness.cli import _download as dl
    from opendde_harness.memory_engine.protea import core
    from opendde_harness.memory_engine.protea.retrieval import binaries

    monkeypatch.setenv("PROTEA_BIN_CACHE", str(tmp_path))
    monkeypatch.delenv("PROTEA_MMSEQS", raising=False)
    monkeypatch.delenv("PROTEA_FOLDSEEK", raising=False)
    monkeypatch.delenv("PROTEA_OFFLINE", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(binaries.shutil, "which", lambda cmd: cmd if binaries.Path(cmd).is_file() else None)

    def make_tar(member_path: str, script: str) -> bytes:
        buf = io.BytesIO()
        data = script.encode("utf-8")
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            info = tarfile.TarInfo(member_path)
            info.size = len(data)
            info.mode = 0o755
            tar.addfile(info, io.BytesIO(data))
        return buf.getvalue()

    archives = {
        "mmseqs": make_tar("mmseqs/bin/mmseqs", "#!/bin/sh\necho mmseqs-test-1.0\n"),
        "foldseek": make_tar("foldseek/bin/foldseek", "#!/bin/sh\necho easy-interfacesearch usage\n"),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        key = "foldseek" if "foldseek" in request.url.path else "mmseqs"
        body = archives[key]
        return httpx.Response(200, content=body, headers={"Content-Length": str(len(body))})

    monkeypatch.setattr(dl, "new_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))

    for name in ("mmseqs", "foldseek"):
        ok, _, _ = binaries.probe_tool(name, cache_dir=tmp_path)
        assert not ok
        installed = binaries.prepare_tool(name, cache_dir=tmp_path)
        assert installed == (tmp_path / name).resolve()
        ok, resolved, reason = binaries.probe_tool(name, cache_dir=tmp_path)
        assert ok and resolved == str(installed) and reason is None

    assert core._resolve_tool("PROTEA_MMSEQS", "mmseqs") == str((tmp_path / "mmseqs").resolve())
    assert core._resolve_tool("PROTEA_FOLDSEEK", "foldseek") == str((tmp_path / "foldseek").resolve())


def test_doctor_reports_memory_embedding_and_bio_tools(tmp_path, monkeypatch):
    import io

    from rich.console import Console

    from opendde_harness.memory_engine.protea.memory.text_embeddings import TextEmbeddings
    from opendde_harness.memory_engine.protea.retrieval import binaries
    from opendde_harness.plugin.memory.protea.doctor import probe_memory, render_memory

    monkeypatch.setattr(TextEmbeddings, "is_ready", classmethod(lambda cls, **kw: False))
    monkeypatch.setattr(
        binaries,
        "probe_tool",
        lambda name, **kw: (True, f"/opt/bin/{name}", None) if name == "mmseqs" else (False, None, "not found"),
    )
    info = probe_memory(
        SimpleNamespace(
            workspace_path=tmp_path,
            memory=SimpleNamespace(backend="protea"),
            plugins=SimpleNamespace(config={"protea": {}}),
        )
    )
    assert not info.broken
    assert info.embedding_ready is False
    assert info.mmseqs_path == "/opt/bin/mmseqs"
    assert info.foldseek_path is None and info.foldseek_error == "not found"

    buf = io.StringIO()
    render_memory(Console(file=buf, force_terminal=False, width=160), info)
    rendered = buf.getvalue()
    assert "Embeddings: missing (run ddeharness onboard)" in rendered
    assert "MMseqs2:    /opt/bin/mmseqs" in rendered
    assert "Foldseek:   not found (run ddeharness onboard)" in rendered
