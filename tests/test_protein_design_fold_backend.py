import pytest


def test_local_cpu_fold_command_uses_runtime_python_and_no_gpu(tmp_path, monkeypatch):
    import sys

    from opendde_harness.plugin.protein_design.servers.backends.fold import FoldConfig, StructurePredictor

    config = FoldConfig(execution_mode="local", device="cpu", gpus="none", diffusion_samples=5)
    predictor = object.__new__(StructurePredictor)
    predictor.config = config
    monkeypatch.setenv("STRUCTPRED_OPENDDE_ROOT_DIR", str(tmp_path))
    monkeypatch.setenv("STRUCTPRED_OPENDDE_CODE_DIR", str(tmp_path / "code"))
    monkeypatch.setattr(predictor, "_get_opendde_checkpoint_args", lambda: ("/weights/checkpoint/opendde_v2.pt", []))
    command = predictor._build_opendde_command("unused", tmp_path / "job.json", tmp_path / "run")
    assert command[command.index("--model_name") + 1] == "opendde_v2"
    assert sys.executable in command
    assert "--gpus" not in command
    assert command[command.index("--device") + 1] == "cpu"
    assert command[command.index("--sample_diffusion.N_sample") + 1] == "5"
    assert "CUDA_VISIBLE_DEVICES=" in command


def test_context_parallel_setting_rejected_for_builtin_rc():
    from opendde_harness.plugin.protein_design.servers.backends.fold import FoldConfig

    with pytest.raises(ValueError, match="cp_degree=1"):
        FoldConfig(execution_mode="local", device="cuda", gpus="2,3", cp_degree=2)


@pytest.mark.parametrize("gpus", ["1", "1,2,3,4"])
def test_gpu_list_without_explicit_cp_keeps_single_process_inference(tmp_path, monkeypatch, gpus):
    from opendde_harness.cli import compute_environment
    from opendde_harness.plugin.protein_design.servers.backends.fold import FoldConfig, StructurePredictor

    monkeypatch.setattr(compute_environment, "resolve_device", lambda *args, **kwargs: "cuda")
    config = FoldConfig(execution_mode="local", device="cuda", gpus=gpus)
    predictor = object.__new__(StructurePredictor)
    predictor.config = config
    monkeypatch.setenv("STRUCTPRED_OPENDDE_ROOT_DIR", str(tmp_path))
    monkeypatch.setenv("STRUCTPRED_OPENDDE_CODE_DIR", str(tmp_path / "code"))
    monkeypatch.setattr(predictor, "_get_opendde_checkpoint_args", lambda: ("/weights/checkpoint/opendde_v2.pt", []))

    command = predictor._build_opendde_command("unused", tmp_path / "job.json", tmp_path / "run")

    assert "CUDA_VISIBLE_DEVICES=1" in command
    assert not any("nproc_per_node" in item for item in command)
    assert not [item for item in command if item.startswith("--foldcp") or item.startswith("OPENDDE_FOLDCP")]


def test_api_folding_does_not_require_a_local_device(monkeypatch):
    from opendde_harness.plugin.protein_design.servers.backends.fold import FoldConfig

    monkeypatch.setenv("OPENDDE_HARNESS_COMPUTE_DEVICE", "cuda")
    config = FoldConfig(execution_mode="api", gpus="none", api_url="https://example.invalid")
    assert config.execution_mode == "api"


@pytest.mark.parametrize(
    "payload, valid", [({"openapi": "3.1.0", "paths": {"/jobs": {"post": {}}}}, True), ({"status": "ok"}, False)]
)
def test_api_probe_requires_the_opendde_job_schema(payload, valid):
    import httpx

    from opendde_harness.plugin.protein_design.servers.backends.opendde_api import OpenDDEAPIError, OpenDDEJobClient

    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    with OpenDDEJobClient("https://example.invalid", transport=transport) as client:
        if valid:
            client.probe()
        else:
            with pytest.raises(OpenDDEAPIError, match="job API"):
                client.probe()


@pytest.mark.parametrize(
    "configured, environment, expected",
    [
        (None, None, "https://api.aurekabio.cloud"),
        (None, "https://gateway.example.org/", "https://gateway.example.org"),
        ("https://explicit.example.org/", "https://gateway.example.org", "https://explicit.example.org"),
    ],
)
def test_api_gateway_resolution(configured, environment, expected, monkeypatch):
    from opendde_harness.plugin.protein_design.servers.backends.fold import FoldConfig
    from opendde_harness.plugin.protein_design.servers.backends.opendde_api import OpenDDEJobClient

    monkeypatch.delenv("OPENDDE_HARNESS_OPENDDE_API_URL", raising=False)
    if environment:
        monkeypatch.setenv("OPENDDE_HARNESS_OPENDDE_API_URL", environment)
    config = FoldConfig(execution_mode="api", api_url=configured)
    assert config.api_url == expected
    with OpenDDEJobClient(configured) as client:
        assert str(client._client.base_url).rstrip("/") == expected


def test_external_gateway_job_downloads_nested_artifacts(tmp_path, monkeypatch):
    import io
    import json
    import zipfile

    import httpx

    from opendde_harness.plugin.protein_design.servers.backends.opendde_api import OpenDDEJobClient

    monkeypatch.delenv("OPENDDE_HARNESS_OPENDDE_API_URL", raising=False)
    contents = io.BytesIO()
    structure = "ab1/ab1/seed_0/predictions/ab1_sample_0.cif"
    with zipfile.ZipFile(contents, "w") as archive:
        archive.writestr(structure, "data_ab1\n")
    requests = []

    def handle(request):
        assert request.url.host == "api.aurekabio.cloud"
        assert request.url.scheme == "https"
        requests.append((request.method, request.url.path))
        if request.method == "POST":
            body = json.loads(request.content)
            assert body == {
                "instances": [{"name": "ab1", "chains": [{"id": "H", "sequence": "EVQLVESGGG"}]}],
                "parameters": {"n_samples": 1, "n_step": 200, "need_atom_confidence": True, "dry_run": False},
            }
            return httpx.Response(202, json={"run_id": "test-job", "state": "PENDING", "done": False})
        if request.url.path.endswith("/download"):
            return httpx.Response(200, content=contents.getvalue())
        return httpx.Response(
            200,
            json={
                "done": True,
                "state": "COMPLETE",
                "response": {"predictions": [{"structure_cif": None, "output_dir": "/nfs/remote/output"}]},
            },
        )

    with OpenDDEJobClient(transport=httpx.MockTransport(handle)) as client:
        job = client.submit(
            [{"name": "ab1", "chains": [{"id": "H", "sequence": "EVQLVESGGG"}]}], n_samples=1, n_step=200
        )
        client.wait(job["run_id"], poll_interval_seconds=1, timeout_seconds=10)
        archive = client.download(job["run_id"], tmp_path / "result.zip")
        client.extract_download(archive, tmp_path / "output")
    assert (tmp_path / "output" / structure).read_text() == "data_ab1\n"
    assert requests == [
        ("POST", "/api/v1/folding/opendde/jobs"),
        ("GET", "/api/v1/folding/opendde/jobs/test-job"),
        ("GET", "/api/v1/folding/opendde/jobs/test-job/download"),
    ]


def test_validate_and_resolve_fold_seeds_validation():
    from opendde_harness.plugin.protein_design.servers.backends.fold import (
        resolve_fold_seeds,
        validate_fold_seeds_spec,
    )

    assert validate_fold_seeds_spec([973520, "42", "random"]) == [973520, 42, "random"]
    assert resolve_fold_seeds([7, 7, 3]) == [7, 3]
    random_pair = resolve_fold_seeds(["random", "random"])
    assert len(random_pair) == 2 and len(set(random_pair)) == 2
    assert all(1 <= seed <= 999999 for seed in random_pair)

    for bad in ([], 42, [True], [-1], [2**32], ["not_a_seed"]):
        with pytest.raises(ValueError):
            validate_fold_seeds_spec(bad)
    for bad_seed in ([True], [-1], [2**32]):
        with pytest.raises(ValueError):
            resolve_fold_seeds(bad_seed)


def test_derive_fold_seeds_rotates_reproducibly_and_avoids_overlap():
    from opendde_harness.plugin.protein_design.servers.backends.fold import derive_fold_seeds

    assert derive_fold_seeds([973520], task_seed=42, cycle=-1, phase="initial", rotate=True) == [973520]

    used = {973520}
    first_run = []
    for cycle in range(20):
        cycle_seeds = derive_fold_seeds(
            [973520],
            task_seed=42,
            cycle=cycle,
            phase="search",
            rotate=True,
            avoid=used,
        )
        assert len(cycle_seeds) == 1
        assert cycle_seeds[0] not in used
        used.update(cycle_seeds)
        first_run.append(cycle_seeds[0])

    # Identical inputs reproduce the exact same cycle-seed schedule.
    used_again = {973520}
    second_run = []
    for cycle in range(20):
        cycle_seeds = derive_fold_seeds(
            [973520],
            task_seed=42,
            cycle=cycle,
            phase="search",
            rotate=True,
            avoid=used_again,
        )
        used_again.update(cycle_seeds)
        second_run.append(cycle_seeds[0])
    assert first_run == second_run
    assert len(set(first_run)) == 20

    # A different task seed produces a different rotation trajectory.
    other_seed_cycle0 = derive_fold_seeds([973520], task_seed=99, cycle=0, phase="search", rotate=True, avoid={973520})
    assert other_seed_cycle0 != [first_run[0]]

    # Post-refold holds out disjoint seeds matching the configured seed count.
    post_seeds = derive_fold_seeds(
        [10, 20],
        task_seed=42,
        phase="post_refold",
        rotate=True,
        avoid=used | {10, 20},
    )
    assert len(post_seeds) == 2 and len(set(post_seeds)) == 2
    assert set(post_seeds).isdisjoint(used | {10, 20})

    # Fixed-seed opt-out preserves concrete seeds, while "random" still draws fresh values.
    assert derive_fold_seeds([973520], task_seed=42, cycle=3, phase="search", rotate=False) == [973520]
    fresh_random = derive_fold_seeds(["random"], task_seed=42, cycle=3, phase="search", rotate=False, avoid={123})
    assert len(fresh_random) == 1 and fresh_random[0] != 123


def test_harness_fold_reuses_cached_predictor_across_seed_changes_and_random(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from opendde_harness.plugin.protein_design.core import asset_paths
    from opendde_harness.plugin.protein_design.servers.backends import fold
    from opendde_harness.plugin.protein_design.servers.harness import PythonProteinDesignHarness

    monkeypatch.setattr(asset_paths, "resolve_checkpoint", lambda *_: tmp_path / "opendde_v2.pt")
    monkeypatch.setattr(asset_paths, "checkpoint_status", lambda *_: {"ready": True})

    created = []
    predictor = Mock()

    def fake_predict_batch(sequences, **kwargs):
        return [
            fold.FoldResult(
                sequences={"A": "ACDE", "D": "FGHIK"},
                structure_path=[],
                confidence_path=[],
                iptm=0.8,
                ptm=0.8,
                plddt=0.9,
                ranking_score=0.85,
                backend="opendde",
                seeds=list(kwargs["seeds"]),
                success=True,
            )
            for _ in sequences
        ]

    predictor.predict_batch.side_effect = fake_predict_batch

    def fake_ctor(config):
        created.append(config)
        return predictor

    monkeypatch.setattr(fold, "StructurePredictor", fake_ctor)

    harness = PythonProteinDesignHarness(output_path=str(tmp_path))
    candidate = {"candidate_id": "c1", "sequence": "FGHIK", "chains": {"D": "FGHIK"}}
    base_options = {
        "execution_mode": "docker",
        "objective_key": "iptm",
        "target_chains": {"A": "ACDE"},
        "binder_chain_ids": ["D"],
    }

    res1 = harness._fold({"candidates": [candidate], "options": {**base_options, "seeds": [111]}})
    res2 = harness._fold({"candidates": [candidate], "options": {**base_options, "seeds": [222]}})
    draws = iter([501, 502])
    monkeypatch.setattr(fold.random, "randint", lambda _a, _b: next(draws))
    res3 = harness._fold({"candidates": [candidate], "options": {**base_options, "seeds": ["random"]}})
    res4 = harness._fold({"candidates": [candidate], "options": {**base_options, "seeds": ["random"]}})

    assert len(created) == 1
    predictor.close.assert_not_called()
    assert [call.kwargs["seeds"] for call in predictor.predict_batch.call_args_list] == [[111], [222], [501], [502]]
    assert res1["candidates"][0]["metadata"]["fold_seeds"] == [111]
    assert res2["candidates"][0]["metadata"]["fold_seeds"] == [222]
    assert res3["candidates"][0]["metadata"]["fold_seeds"] == [501]
    assert res4["candidates"][0]["metadata"]["fold_seeds"] == [502]


def test_predict_batch_threads_per_call_seeds_into_persistent_oneshot_and_api(tmp_path, monkeypatch):
    import json

    from opendde_harness.plugin.protein_design.servers.backends import fold, opendde_api

    # 1. Persistent worker path: request.json, batch_input.json, meta.json, and FoldResult all use per-call seeds.
    monkeypatch.setenv("STRUCTPRED_OPENDDE_ROOT_DIR", str(tmp_path))
    monkeypatch.setenv("STRUCTPRED_OPENDDE_CODE_DIR", str(tmp_path / "code"))
    config = fold.FoldConfig(execution_mode="local", device="cpu", gpus="none", seeds=[42], persistent_worker=True)
    predictor = object.__new__(fold.StructurePredictor)
    predictor.config = config
    predictor.backend = "opendde"
    predictor._persistent_workers = {}
    predictor._active_container_names = set()
    worker_dir = tmp_path / "worker"
    state = {"worker_dir": worker_dir, "mode": "local"}
    predictor._persistent_worker_state = lambda *_: state
    predictor._worker_is_running = lambda *_: True
    captured_requests = []

    def fake_sleep(_seconds):
        job_dir = next((worker_dir / "jobs").iterdir())
        req = json.loads((job_dir / "request.json").read_text(encoding="utf-8"))
        captured_requests.append(req)
        dump_dir = Path(req["dump_dir"])
        pred_dir = dump_dir / "input_0000" / f"seed_{req['seeds'][0]}" / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        (pred_dir / "input_0000_sample_0.cif").write_text("data_test\n_atom_site.id\n1\n", encoding="utf-8")
        (pred_dir / "input_0000_summary_confidence_sample_0.json").write_text(
            json.dumps({"iptm": 0.7, "ptm": 0.8, "plddt": 0.9, "ranking_score": 0.75}),
            encoding="utf-8",
        )
        (job_dir / "done.json").write_text("{}", encoding="utf-8")

    from pathlib import Path

    monkeypatch.setattr(fold.time, "sleep", fake_sleep)
    results = predictor.predict_batch([{"A": "ACDE", "D": "FGHIK"}], output_dir=tmp_path / "out", seeds=[314159])
    assert len(results) == 1 and results[0].success is True
    assert results[0].seeds == [314159]
    assert captured_requests[0]["seeds"] == [314159]
    batch_input = json.loads(Path(captured_requests[0]["input_json_path"]).read_text(encoding="utf-8"))
    assert batch_input[0]["modelSeeds"] == [314159]
    meta = json.loads((results[0].run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["seeds"] == [314159]

    # 2. One-shot dry-run path passes per-call --seeds into the command.
    predictor._get_opendde_checkpoint_args = lambda: ("/weights/checkpoint/opendde_v2.pt", [])
    dry_results = predictor.predict_batch([{"A": "ACDE"}], output_dir=tmp_path / "dry", dry_run=True, seeds=[271828])
    assert dry_results[0].seeds == [271828]
    dry_meta = json.loads((dry_results[0].run_dir / "meta.json").read_text(encoding="utf-8"))
    assert dry_meta["seeds"] == [271828]
    assert dry_meta["docker_cmd"][dry_meta["docker_cmd"].index("--seeds") + 1] == "271828"

    # 3. Remote API path sends per-call model_seeds overriding FoldConfig.seeds.
    submitted_instances = []

    class FakeApiClient:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def submit(self, instances, **_kwargs):
            submitted_instances.extend(instances)
            return {"run_id": "dry-run"}

    monkeypatch.setattr(opendde_api, "OpenDDEJobClient", FakeApiClient)
    api_predictor = object.__new__(fold.StructurePredictor)
    api_predictor.config = fold.FoldConfig(execution_mode="api", api_url="https://example.invalid", seeds=[42])
    api_predictor.backend = "opendde"
    api_results = api_predictor.predict_batch(
        [{"A": "ACDE"}], output_dir=tmp_path / "api", dry_run=True, seeds=[654321]
    )
    assert api_results[0].seeds == [654321]
    assert submitted_instances[0]["model_seeds"] == [654321]


def test_persistent_inference_worker_updates_configs_seeds_per_job(tmp_path, monkeypatch):
    import importlib
    import sys
    import types

    seen_seeds = []
    loaded_jobs = [[{"name": "input_0000", "modelSeeds": [111111]}]]

    fake_inference = types.ModuleType("runner.inference")
    fake_inference.DIST_WRAPPER = types.SimpleNamespace(rank=0, world_size=1)
    fake_inference.DataDumper = lambda **kwargs: types.SimpleNamespace(**kwargs)
    fake_inference.load_inference_jobs = lambda _path: loaded_jobs[0]

    fake_runner_pkg = types.ModuleType("runner")
    fake_runner_pkg.inference = fake_inference
    fake_torch = types.ModuleType("torch")
    fake_torch_dist = types.ModuleType("torch.distributed")
    fake_torch.distributed = fake_torch_dist

    monkeypatch.setitem(sys.modules, "runner", fake_runner_pkg)
    monkeypatch.setitem(sys.modules, "runner.inference", fake_inference)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_torch_dist)
    sys.modules.pop("opendde_harness.plugin.protein_design.servers.backends.persistent_inference_worker", None)

    worker = importlib.import_module(
        "opendde_harness.plugin.protein_design.servers.backends.persistent_inference_worker"
    )

    configs = types.SimpleNamespace(
        input_json_path="",
        dump_dir="",
        seeds=[973520],
        need_atom_confidence=True,
        sorted_by_ranking_score=True,
    )

    class FakeRunner:
        def __init__(self, cfg):
            self.configs = cfg
            self.error_dir = ""
            self.dumper = None

        def run_jobs(self, jobs):
            seen_seeds.append((list(self.configs.seeds), [item.get("modelSeeds") for item in jobs]))

    runner = FakeRunner(configs)
    base_job = {"input_json_path": str(tmp_path / "in.json"), "dump_dir": str(tmp_path / "out")}

    assert worker._run_job(runner, configs, {**base_job, "seeds": [111111]}, default_seeds=[973520]) is None
    assert worker._run_job(runner, configs, {**base_job, "seeds": [222222]}, default_seeds=[973520]) is None
    loaded_jobs[0] = [{"name": "input_0000", "modelSeeds": [333333]}]
    assert worker._run_job(runner, configs, base_job, default_seeds=[973520]) is None
    loaded_jobs[0] = [{"name": "input_0000"}]
    assert worker._run_job(runner, configs, base_job, default_seeds=[973520]) is None

    assert seen_seeds == [
        ([111111], [[111111]]),
        ([222222], [[111111]]),
        ([], [[333333]]),
        ([973520], [None]),
    ]


def test_yaml_loader_validates_fold_seed_rotation_options():
    from pathlib import Path

    import yaml

    from opendde_harness.cli.protein_design_commands import _workflow_summary
    from opendde_harness.plugin.protein_design.core.runtime import WorkflowConfigLoader

    data = yaml.safe_load((Path(__file__).parents[1] / "docs/examples/crlf2_quickstart.yaml").read_text())
    default_cfg = WorkflowConfigLoader._normalize_config(data)
    assert default_cfg.fold_options["rotate_seeds"] is True
    assert _workflow_summary(default_cfg)["fold"]["rotate_seeds"] is True

    data["fold"]["rotate_seeds"] = False
    data["fold"]["post_refold_seeds"] = [101, 202, 303]
    custom_cfg = WorkflowConfigLoader._normalize_config(data)
    assert custom_cfg.fold_options["rotate_seeds"] is False
    assert custom_cfg.fold_options["post_refold_seeds"] == [101, 202, 303]
    assert _workflow_summary(custom_cfg)["fold"]["post_refold_seeds"] == [101, 202, 303]

    bad_rotate = {**data, "fold": {**data["fold"], "rotate_seeds": "yes"}}
    with pytest.raises(ValueError, match="rotate_seeds"):
        WorkflowConfigLoader._normalize_config(bad_rotate)

    bad_post = {**data, "fold": {**data["fold"], "post_refold_seeds": []}}
    with pytest.raises(ValueError, match="post_refold_seeds"):
        WorkflowConfigLoader._normalize_config(bad_post)
