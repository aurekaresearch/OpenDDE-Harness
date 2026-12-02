import pytest

from opendde_harness.plugin.protein_design.agents.proposals import (
    ProposalContext,
    ProposalExecutor,
    ProposalValidationError,
)
from opendde_harness.plugin.protein_design.core.runtime import WorkflowConfigLoader


@pytest.mark.parametrize("count", [1, 2, 4, 5])
def test_antibody_budget_checks_actual_substitutions(count):
    config = WorkflowConfigLoader._normalize_config(
        {
            "target": {"name": "test", "chains": {"A": {"sequence": "AAAA"}}},
            "initial_binders": [
                {"name": "seed", "chains": {"D": {"sequence": "ACDEFG", "cdr_regions": "1:6", "chain_type": "VHH"}}}
            ],
            "design": {"num_mutations": "2-4"},
        }
    )
    assert config.mutation_count_bounds == (2, 4)
    context = ProposalContext(
        "seed", {"D": "ACDEFG"}, {"D": list(range(6))}, None, 1, mutation_count_bounds=config.mutation_count_bounds
    )
    raw = {"candidate_id": "child", "mutations": [["D", i + 1, "W"] for i in range(count)]}
    executor = ProposalExecutor(None)
    if count in (1, 5):
        with pytest.raises(ProposalValidationError, match="required budget 2-4"):
            executor._materialize_llm(raw, "cdr-point-mutation", context)
    else:
        result = executor._materialize_llm(raw, "cdr-point-mutation", context)
        assert result.chains["D"].count("W") == count
