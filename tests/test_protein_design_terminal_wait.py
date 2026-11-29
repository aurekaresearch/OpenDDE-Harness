import asyncio
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from opendde_harness.plugin.protein_design.servers import client
from opendde_harness.plugin.protein_design.servers.backends import fold


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [False, True])
async def test_queued_fold_crosses_hour(monkeypatch, terminal):
    compute = object.__new__(client.ProteinDesignComputeClient)
    clock = [0.0]
    monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: clock[0])

    async def status(job_id):
        if clock[0] == 0:
            clock[0] = 4000.0
            return SimpleNamespace(status=client.JobState.QUEUED)
        return SimpleNamespace(status=client.JobState.SUCCEEDED)

    compute.fold_status = status
    if terminal:
        result = await compute.wait_fold("slow", timeout=None, poll_interval=0)
        assert result.status == client.JobState.SUCCEEDED
    else:
        with pytest.raises(TimeoutError, match="3600s"):
            await compute.wait_fold("slow", poll_interval=0)


@pytest.mark.asyncio
async def test_unbounded_wait_honors_stop():
    compute = object.__new__(client.ProteinDesignComputeClient)
    stop = asyncio.Event()
    compute.cancel_fold = AsyncMock()

    async def running(job_id):
        stop.set()
        return SimpleNamespace(status=client.JobState.RUNNING)

    compute.fold_status = running
    with pytest.raises(client.ProteinDesignComputeError, match="cancelled"):
        await compute.wait_fold("slow", timeout=None, poll_interval=0, stop_event=stop)
    compute.cancel_fold.assert_awaited_once_with("slow")


@pytest.mark.parametrize("finishes", [True, False])
def test_resident_batch_renews_only_for_new_outputs(tmp_path, monkeypatch, finishes):
    predictor = object.__new__(fold.StructurePredictor)
    predictor.backend = "opendde"
    predictor.config = SimpleNamespace(persistent_worker_timeout_seconds=1)
    state = {"worker_dir": tmp_path / "worker", "mode": "local"}
    predictor._persistent_workers = {predictor.backend: state}
    predictor._persistent_worker_state = lambda *_: state
    predictor._worker_is_running = lambda *_: True
    predictor._stop_local_worker = Mock()
    clock = [0.0]

    def tick(seconds):
        clock[0] += seconds
        if clock[0] == 1:
            (tmp_path / "output/input_0000/seed_1/predictions").mkdir(parents=True)
        if clock[0] == 2 and finishes:
            job = next((state["worker_dir"] / "jobs").iterdir())
            (job / "done.json").touch()

    monkeypatch.setattr(fold, "time", SimpleNamespace(sleep=tick, monotonic=lambda: clock[0]))
    progress = fold._BatchProgress(tmp_path)
    if finishes:
        predictor._run_persistent_batch(tmp_path / "input", tmp_path, tmp_path, progress=progress)
        predictor._stop_local_worker.assert_not_called()
    else:
        with pytest.raises(TimeoutError):
            predictor._run_persistent_batch(tmp_path / "input", tmp_path, tmp_path, progress=progress)
        predictor._stop_local_worker.assert_called_once_with(state)
    assert clock[0] == 2


@pytest.mark.parametrize("finishes", [True, False])
def test_one_shot_batch_renews_only_for_new_outputs(tmp_path, monkeypatch, finishes):
    predictor = object.__new__(fold.StructurePredictor)
    predictor.backend = "opendde"
    predictor.config = SimpleNamespace(subprocess_timeout_seconds=5)
    proc = Mock(returncode=0)
    waits = []

    def communicate(timeout):
        waits.append(timeout)
        if len(waits) == 1:
            (tmp_path / "output/input_0000/seed_1/predictions").mkdir(parents=True)
            raise subprocess.TimeoutExpired("docker", timeout)
        if len(waits) == 2 and not finishes:
            raise subprocess.TimeoutExpired("docker", timeout)

    proc.communicate.side_effect = communicate
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=proc))
    remove = Mock()
    monkeypatch.setattr(subprocess, "run", remove)
    args = ([fold.DOCKER_EXECUTABLE, "run", "image"], tmp_path / "log", "test")
    if finishes:
        predictor._run_docker_with_timeout(*args, progress=fold._BatchProgress(tmp_path))
        assert waits == [5, 5]
        remove.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="timed out"):
            predictor._run_docker_with_timeout(*args, progress=fold._BatchProgress(tmp_path))
        assert waits == [5, 5, 10]
        assert remove.call_args.args[0][1:3] == ["rm", "-f"]


@pytest.mark.parametrize(
    ("mode", "terminal", "options", "renew"),
    [
        ("docker", False, {}, False),
        ("docker", True, {}, True),
        ("docker", True, {"persistent_worker_timeout_seconds": 2345}, False),
        ("docker", True, {"persistent_worker": False}, True),
        ("docker", True, {"persistent_worker": False, "subprocess_timeout_seconds": 4567}, False),
        ("api", True, {}, False),
    ],
)
def test_harness_routes_terminal_timeout_policy(tmp_path, monkeypatch, mode, terminal, options, renew):
    from opendde_harness.plugin.protein_design.core import asset_paths
    from opendde_harness.plugin.protein_design.servers.harness import PythonProteinDesignHarness

    monkeypatch.setattr(asset_paths, "resolve_checkpoint", lambda *_: tmp_path / "weights")
    monkeypatch.setattr(asset_paths, "checkpoint_status", lambda *_: {"ready": True})
    predictor = Mock()
    predictor.predict_batch.return_value = []
    monkeypatch.setattr(fold, "StructurePredictor", lambda *_: predictor)
    harness = PythonProteinDesignHarness(output_path=str(tmp_path))
    harness._fold({"options": {"execution_mode": mode, "post_refold": terminal, **options}})
    assert predictor.predict_batch.call_args.kwargs.get("progress_based_wait", False) is renew
