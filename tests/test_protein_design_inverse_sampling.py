"""Inverse folding must honor the workflow's unique-candidate budget."""

import pytest

from opendde_harness.plugin.protein_design.agents.proposals import (
    ProposalContext,
    ProposalExecutor,
    ProposalValidationError,
)
from opendde_harness.plugin.protein_design.core.contracts import DesignAgentOutput


class Compute:
    def __init__(self, batches):
        self.batches = iter(batches)
        self.requests = []

    async def generate_soluble_mpnn(self, request):
        self.requests.append(request)
        return {"candidates": [{"id": "backend-id", "chains": {"B": sequence}} for sequence in next(self.batches)]}


def context(count):
    return ProposalContext("parent", {"B": "ACDE"}, {"B": [0, 1]}, "/parent.cif", count)


def output(*plans):
    return DesignAgentOutput(skill_id="antibody-inverse-folding", candidates=list(plans))


@pytest.mark.parametrize("model_count", [1, 3, 4, 100])
async def test_model_cannot_override_configured_sample_count(model_count):
    compute = Compute([[aa + "CDE" for aa in "GHIKLMNP"]])
    result = await ProposalExecutor(compute)._execute_inverse_folding(
        output({"metadata": {"soluble_mpnn_parameters": {"num_sequences": model_count}}}), context(8)
    )
    assert compute.requests[0].num_sequences == 8
    assert "num_sequences" not in compute.requests[0].parameters
    assert len(result) == len({p.candidate_id for p in result}) == 8


async def test_all_anchor_plans_receive_a_share_of_the_cycle_budget():
    compute = Compute([["GCDE", "GADE"], ["HCDE", "HADE"]])
    result = await ProposalExecutor(compute)._execute_inverse_folding(
        output(
            {"id": "g", "mutations": [["B", 1, "G"]], "strategy": "first hypothesis"},
            {"id": "h", "mutations": [["B", 1, "H"]], "strategy": "second hypothesis"},
        ),
        context(4),
    )
    assert [r.num_sequences for r in compute.requests] == [2, 2]
    assert [r.anchor_mutations[0]["to_aa"] for r in compute.requests] == ["G", "H"]
    assert [p.metadata["anchor_plan_id"] for p in result] == ["g", "g", "h", "h"]
    assert [p.strategy for p in result] == ["first hypothesis"] * 2 + ["second hypothesis"] * 2


async def test_duplicates_and_invalid_sequences_are_replaced_with_oversampled_unique_draws():
    compute = Compute([["GCDE", "GCDE", "GCDA"], ["GCDE", "HCDE", "ICDE", "JCDE"]])
    result = await ProposalExecutor(compute)._execute_inverse_folding(
        output({"metadata": {"soluble_mpnn_parameters": {"seed": 42}}}), context(3)
    )
    assert [r.num_sequences for r in compute.requests] == [3, 4]
    assert [r.parameters["seed"] for r in compute.requests] == [42, 43]
    assert [p.chains["B"] for p in result] == ["GCDE", "HCDE", "ICDE"]


async def test_partial_unique_inverse_folding_batch_is_kept_and_zero_valid_raises():
    compute = Compute([["GCDE", "GCDE"], ["GCDE", "GCDE", "GCDE", "GCDE"], ["GCDE", "GCDE", "GCDE", "GCDE"]])
    executor = ProposalExecutor(compute)
    result = await executor._execute_inverse_folding(output({}), context(2))
    assert len(compute.requests) == 3
    assert [r.num_sequences for r in compute.requests] == [2, 4, 4]
    assert [p.chains["B"] for p in result] == ["GCDE"]
    assert any("1/2 valid unique candidates" in err for err in executor.last_errors)

    invalid_compute = Compute([["GCDA", "GCDA"], ["GCDA", "GCDA", "GCDA", "GCDA"], ["GCDA", "GCDA", "GCDA", "GCDA"]])
    with pytest.raises(ProposalValidationError, match="0/2 valid unique candidates after 3 sampling rounds"):
        await ProposalExecutor(invalid_compute)._execute_inverse_folding(output({}), context(2))
    assert len(invalid_compute.requests) == 3


async def test_design_positions_intersects_mutable_and_accepts_four_item_mutations():
    compute = Compute([["GCDE", "GADE"]])
    result = await ProposalExecutor(compute)._execute_inverse_folding(
        output(
            {
                "id": "anchor",
                "mutations": [["B", 1, "A", "G"]],
                "metadata": {"soluble_mpnn_parameters": {"design_positions": {"B": [1, 2, 3, 4]}}},
            }
        ),
        context(2),
    )
    assert compute.requests[0].parameters["design_positions"] == {"B": [0, 1]}
    assert compute.requests[0].anchor_mutations[0]["from_aa"] == "A"
    assert compute.requests[0].anchor_mutations[0]["to_aa"] == "G"
    assert len(result) == 2

    with pytest.raises(ProposalValidationError, match="no mutable residues"):
        await ProposalExecutor(Compute([]))._execute_inverse_folding(
            output({"metadata": {"soluble_mpnn_parameters": {"design_positions": {"B": [3, 4]}}}}),
            context(2),
        )


async def test_inverse_folding_is_repaired_in_design_cycle_and_dedups_cycle_prefix():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from opendde_harness.plugin.protein_design.agents.phases import ProteinDesignPhases
    from opendde_harness.plugin.protein_design.core.contracts import AnalyzeAgentOutput, WorkflowConfig
    from opendde_harness.plugin.protein_design.core.memory import DesignMemory

    bad = output({"id": "p1"}, {"id": "p2"}, {"id": "p3"})
    good = output({"id": "c0001_anchor_01", "mutations": [["B", 1, "G"]], "strategy": "test anchor"})
    review = {"consistent": True, "explanation": "consistent"}
    session = SimpleNamespace(run=AsyncMock(side_effect=[bad, good]))
    compute = Compute([["GCDE", "GADE"]])
    phases = ProteinDesignPhases(session, compute, DesignMemory(None, agent_id="test"))
    config = WorkflowConfig(
        target="T",
        binder_chains={"B": "ACDE"},
        target_chains={"A": "VVIP"},
        mutable_positions={"B": [0, 1]},
        candidates_per_cycle=2,
        initial_structure_path="/parent.cif",
        skill_weights={"antibody-inverse-folding": 1.0},
    )
    parent = {
        "candidate_id": "c0000_seed",
        "sequence": "ACDE",
        "chains": {"B": "ACDE"},
        "structure_path": "/parent.cif",
    }
    cycle_result = await phases.design_cycle(config, 1, AnalyzeAgentOutput(downstream_header="ok"), [parent], None)
    assert session.run.await_count == 2  # initial + repair only; MPNN samples skip LLM prose audit
    assert [item["candidate_id"] for item in cycle_result.fold_candidates] == [
        "c0001_inverse_folding_001",
        "c0001_inverse_folding_002",
    ]
    point_out = DesignAgentOutput(
        skill_id="cdr-point-mutation",
        candidates=[
            {"id": "c0002_c0001_mut_01", "mutations": [["B", 1, "G"]], "strategy": "test"},
            {"id": "c0001_mut_02", "mutations": [["B", 2, "A"]], "strategy": "test"},
        ],
    )
    session.run = AsyncMock(side_effect=[point_out, review, review])
    config_pm = config.model_copy(update={"skill_weights": {"cdr-point-mutation": 1.0}})
    pm_result = await phases.design_cycle(config_pm, 2, AnalyzeAgentOutput(downstream_header="ok"), [parent], None)
    assert [item["candidate_id"] for item in pm_result.fold_candidates] == [
        "c0002_mut_01",
        "c0002_mut_02",
    ]


async def test_prepare_post_mpnn_deduplicates_sequences_across_parents():
    import asyncio

    from opendde_harness.plugin.protein_design.core.contracts import Candidate, WorkflowConfig
    from opendde_harness.plugin.protein_design.core.post_mpnn import MPNN_SAMPLE_COUNT, prepare_post_mpnn

    aas = "ACDEFGHIKLMNPQRSTVWY"
    all_40 = [a + b + "DE" for a in aas[:4] for b in aas[:10]]
    assert len(all_40) == MPNN_SAMPLE_COUNT

    class PoolCompute:
        async def generate_soluble_mpnn(self, request):
            return {
                "candidates": [
                    {"chains": {"B": seq}, "metadata": {"soluble_mpnn_scores": {"B": float(i)}}}
                    for i, seq in enumerate(all_40)
                ]
            }

    parents = [
        Candidate(candidate_id=f"p{i}", sequence="ACDE", structure_path=f"/{i}.cif", metadata={"chains": {"B": "ACDE"}})
        for i in range(2)
    ]
    config = WorkflowConfig(target="T", binder_chains={"B": "ACDE"}, mutable_positions={"B": [0, 1]})
    children = await prepare_post_mpnn(PoolCompute(), parents, config, "task", asyncio.Event())
    seqs = [c.sequence for c in children]
    assert len(seqs) == 8
    assert len(set(seqs)) == 8


async def test_prepare_post_mpnn_supports_parent_baselines_survivor_cap_and_temperature():
    import asyncio

    from opendde_harness.plugin.protein_design.core.contracts import Candidate, WorkflowConfig
    from opendde_harness.plugin.protein_design.core.post_mpnn import prepare_post_mpnn

    aas = "ACDEFGHIKLMNPQRSTVWY"
    all_40 = [a + b + "DE" for a in aas[:4] for b in aas[:10]]
    seen_params = []

    class PoolCompute:
        async def generate_soluble_mpnn(self, request):
            seen_params.append(dict(request.parameters))
            return {
                "candidates": [
                    {"chains": {"B": seq}, "metadata": {"soluble_mpnn_scores": {"B": float(i)}}}
                    for i, seq in enumerate(all_40)
                ]
            }

    parents = [
        Candidate(candidate_id="p0", sequence="ACDE", structure_path="/0.cif", metadata={"chains": {"B": "ACDE"}}),
        Candidate(candidate_id="p1", sequence="GGDE", structure_path="/1.cif", metadata={"chains": {"B": "GGDE"}}),
    ]
    config = WorkflowConfig(
        target="T",
        binder_chains={"B": "ACDE"},
        mutable_positions={"B": [0, 1]},
        post_refold_mpnn_survivors_per_parent=2,
        post_refold_include_parents=True,
        post_refold_mpnn_temperature=0.1,
    )
    children = await prepare_post_mpnn(PoolCompute(), parents, config, "task", asyncio.Event())
    assert seen_params == [{"temperature": 0.1}, {"temperature": 0.1}]
    parent_rows = [c for c in children if c.metadata.get("is_parent_baseline")]
    mpnn_rows = [c for c in children if not c.metadata.get("is_parent_baseline")]
    assert [c.candidate_id for c in parent_rows] == ["p0", "p1"]
    assert len(mpnn_rows) == 4
    assert len({c.sequence for c in children}) == 6


async def test_inverse_folding_partial_repair_renumbers_ids_and_esm2_skips_llm_audit():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from opendde_harness.plugin.protein_design.agents.phases import ProteinDesignPhases
    from opendde_harness.plugin.protein_design.core.contracts import AnalyzeAgentOutput, WorkflowConfig
    from opendde_harness.plugin.protein_design.core.memory import DesignMemory

    plan1 = output({"id": "anchor1", "mutations": [["B", 1, "G"]], "strategy": "first anchor"})
    plan2 = output({"id": "anchor2", "mutations": [["B", 1, "H"]], "strategy": "second anchor"})
    session = SimpleNamespace(run=AsyncMock(side_effect=[plan1, plan2]))
    compute = Compute(
        [
            ["GCDE", "GCDE"],
            ["GCDE", "GCDE", "GCDE", "GCDE"],
            ["GCDE", "GCDE", "GCDE", "GCDE"],
            ["HCDE"],
        ]
    )
    phases = ProteinDesignPhases(session, compute, DesignMemory(None, agent_id="test"))
    config = WorkflowConfig(
        target="T",
        binder_chains={"B": "ACDE"},
        target_chains={"A": "VVIP"},
        mutable_positions={"B": [0, 1]},
        candidates_per_cycle=2,
        initial_structure_path="/parent.cif",
        skill_weights={"antibody-inverse-folding": 1.0},
    )
    parent = {
        "candidate_id": "c0000_seed",
        "sequence": "ACDE",
        "chains": {"B": "ACDE"},
        "structure_path": "/parent.cif",
    }
    cycle_result = await phases.design_cycle(config, 1, AnalyzeAgentOutput(downstream_header="ok"), [parent], None)
    assert session.run.await_count == 2  # initial + repair only; no LLM prose audit for inverse folding
    repair_prompt = session.run.call_args_list[1].args[1]
    assert "at most 1 anchor plan(s)" in repair_prompt
    assert [item["candidate_id"] for item in cycle_result.fold_candidates] == [
        "c0001_inverse_folding_001",
        "c0001_inverse_folding_002",
    ]
    assert [item["sequence"] for item in cycle_result.fold_candidates] == ["GCDE", "HCDE"]

    # Point-mutation repair must cap total candidates at candidates_per_cycle (never overflow).
    review = {"consistent": True, "explanation": "consistent"}
    first_pm = DesignAgentOutput(
        skill_id="cdr-point-mutation",
        candidates=[{"id": "mut_01", "mutations": [["B", 1, "G"]], "strategy": "test"}],
    )
    repair_pm = DesignAgentOutput(
        skill_id="cdr-point-mutation",
        candidates=[
            {"id": "mut_02", "mutations": [["B", 1, "H"]], "strategy": "test"},
            {"id": "mut_03", "mutations": [["B", 1, "I"]], "strategy": "test"},
        ],
    )
    pm_session = SimpleNamespace(run=AsyncMock(side_effect=[first_pm, review, repair_pm, review, review]))
    pm_phases = ProteinDesignPhases(pm_session, compute, DesignMemory(None, agent_id="test"))
    pm_config = config.model_copy(update={"skill_weights": {"cdr-point-mutation": 1.0}})
    pm_result = await pm_phases.design_cycle(pm_config, 2, AnalyzeAgentOutput(downstream_header="ok"), [parent], None)
    assert len(pm_result.fold_candidates) == 2
    assert "Return 1 replacement candidate(s)" in pm_session.run.call_args_list[2].args[1]

    class EsmCompute:
        async def generate_esm2_guided(self, request):
            return SimpleNamespace(
                available=True,
                result={"candidates": [{"chains": {"B": "GCDE"}}, {"chains": {"B": "HCDE"}}]},
            )

    esm_out = DesignAgentOutput(skill_id="esm2-guided-mutation", candidates=[])
    esm_session = SimpleNamespace(run=AsyncMock(return_value=esm_out))
    esm_phases = ProteinDesignPhases(esm_session, EsmCompute(), DesignMemory(None, agent_id="test"))
    esm_config = config.model_copy(update={"skill_weights": {"esm2-guided-mutation": 1.0}})
    esm_result = await esm_phases.design_cycle(
        esm_config, 2, AnalyzeAgentOutput(downstream_header="ok"), [parent], None
    )
    assert len(esm_result.fold_candidates) == 2
    assert esm_session.run.await_count == 1  # Design call only; no redundant LLM prose audit


async def test_soluble_mpnn_reports_one_based_anchor_errors_and_design_positions(tmp_path, monkeypatch):
    from opendde_harness.plugin.protein_design.servers.backends import soluble_mpnn
    from opendde_harness.plugin.protein_design.servers.harness import PythonProteinDesignHarness

    with pytest.raises(ProposalValidationError, match="immutable or unknown residue: B:3"):
        await ProposalExecutor(Compute([]))._execute_inverse_folding(
            output({"id": "bad_anchor", "mutations": [["B", 3, "G"]]}),
            context(2),
        )

    class FakeClient:
        weights_sha256 = "abc"

        def __init__(self, **kwargs):
            pass

        def design(self, **kwargs):
            return [{"sequence": "GCDE", "mpnn_score": 0.5, "mpnn_seqid": 0.75}]

    monkeypatch.setattr(soluble_mpnn, "SolubleMPNNClient", FakeClient)
    structure = tmp_path / "parent.cif"
    structure.write_text("data_x\n")
    harness = PythonProteinDesignHarness(output_path=str(tmp_path))
    base_payload = {
        "structure_path": str(structure),
        "parent_chains": {"B": "ACDE"},
        "mutable_positions": ["B:0", "B:1"],
        "num_sequences": 1,
        "parameters": {"device": "cpu"},
    }
    try:
        res = harness._generate_soluble_mpnn(
            {**base_payload, "anchor_mutations": [{"chain_id": "B", "position": 0, "to_aa": "G"}]}
        )
        assert res["candidates"][0]["metadata"]["design_positions"] == {"B": [1, 2]}

        with pytest.raises(ValueError, match="immutable or unknown residue: B:3"):
            harness._generate_soluble_mpnn(
                {**base_payload, "anchor_mutations": [{"chain_id": "B", "position": 2, "to_aa": "G"}]}
            )
    finally:
        harness.close()


async def test_orchestrator_runs_native_memory_write_in_background_and_drains_before_completion():
    import asyncio
    from types import SimpleNamespace

    from opendde_harness.plugin.protein_design.agents.phases import DesignCycleResult
    from opendde_harness.plugin.protein_design.core.contracts import (
        AnalyzeAgentOutput,
        QualityBatchOutput,
        WorkflowConfig,
    )
    from opendde_harness.plugin.protein_design.core.orchestrator import DesignOrchestrator

    memory_started = asyncio.Event()
    release_memory = asyncio.Event()
    events: list[str] = []

    class FakeCompute:
        def __init__(self):
            self.fold_calls = 0

        async def submit_fold(self, request):
            self.fold_calls += 1
            if self.fold_calls == 3:
                # Cycle 1's fold starts while cycle 0's memory write is still in flight.
                events.append("cycle1_fold_started")
                release_memory.set()
            return SimpleNamespace(job_id=f"job-{self.fold_calls}", candidates=request.candidates)

        async def wait_fold(self, job_id, **kwargs):
            idx = int(job_id.split("-")[1])
            cands = (
                [
                    {
                        "candidate_id": "seed",
                        "sequence": "ACDE",
                        "objective": 1.0,
                        "metrics": {"loss": 1.0, "iptm": 0.5, "gate_passed": 1.0},
                        "structure_path": "/seed.cif",
                        "metadata": {"chains": {"B": "ACDE"}, "success": True, "gate_passed": True},
                    }
                ]
                if idx == 1
                else [
                    {
                        "candidate_id": f"c{idx}_0",
                        "sequence": "GCDE" if idx == 2 else "HCDE",
                        "objective": 2.0,
                        "metrics": {"loss": 2.0, "iptm": 0.5, "gate_passed": 1.0},
                        "structure_path": f"/{idx}.cif",
                        "metadata": {
                            "chains": {"B": "GCDE" if idx == 2 else "HCDE"},
                            "success": True,
                            "gate_passed": True,
                        },
                    }
                ]
            )
            return SimpleNamespace(result={"candidates": cands})

        async def update_population(self, payload):
            return {}

        async def read_structure(self, path, task_id=None):
            return SimpleNamespace(filename="s.cif", format="cif", byte_count=4, text="data")

    class FakeMemory:
        def __init__(self):
            self.recorded_cycles: list[int] = []

        async def record_native_cycle(self, **kwargs):
            cycle = kwargs["cycle"]
            events.append(f"memory_start_{cycle}")
            if cycle == 0:
                memory_started.set()
                await release_memory.wait()
            self.recorded_cycles.append(cycle)
            events.append(f"memory_done_{cycle}")
            return True

    class FakePhases:
        async def analyze_once(self, config):
            return AnalyzeAgentOutput(downstream_header="ok")

        async def design_cycle(self, config, cycle, analysis, parents, best):
            return DesignCycleResult(
                fold_candidates=[
                    {
                        "candidate_id": f"c{cycle:04d}_0",
                        "sequence": "GCDE" if cycle == 0 else "HCDE",
                        "chains": {"A": "VVIP", "B": "GCDE" if cycle == 0 else "HCDE"},
                        "metadata": {"skill_id": "cdr-point-mutation"},
                    }
                ],
                selected_skill_id="cdr-point-mutation",
                memories=[],
                learned_skill_ids=(),
                applied_learned_skill_ids=(),
            )

        async def quality_cycle(self, config, cycle, candidates, analysis):
            return QualityBatchOutput(results={})

    memory = FakeMemory()
    orchestrator = DesignOrchestrator(FakeCompute(), memory, FakePhases(), fold_poll_interval=0.0)
    config = WorkflowConfig(
        target="T",
        target_chains={"A": "VVIP"},
        binder_chains={"B": "ACDE"},
        mutable_positions={"B": [0, 1]},
        initial_candidates=[{"candidate_id": "seed", "sequence": "ACDE", "chains": {"B": "ACDE"}}],
        cycles=2,
        candidates_per_cycle=1,
        reflection_interval=5,
        post_filter_enabled=False,
        skip_failed_cycles=False,
    )
    snapshot = await orchestrator.run("bg-mem", config, stop_event=asyncio.Event(), adjustments={})
    assert snapshot.status.value == "completed"
    assert memory.recorded_cycles == [0, 1]
    assert events.index("cycle1_fold_started") < events.index("memory_done_0")
