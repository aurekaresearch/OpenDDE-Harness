"""Design memory uses compact queries and durable, deferred appends."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from opendde_harness.plugin.protein_design.agents.phases import ProteinDesignPhases
from opendde_harness.plugin.protein_design.core.memory import DesignMemory


@pytest.mark.asyncio
@pytest.mark.parametrize("design_type,region", [("antibody", "antibody CDR"), ("minibinder", "binder interface")])
async def test_recall_query_excludes_candidate_dump(design_type, region):
    class RecallComplete(Exception):
        pass

    memory = SimpleNamespace(
        retrieve_bundle=AsyncMock(side_effect=RecallComplete),
    )
    phases = ProteinDesignPhases(None, None, memory)
    best = SimpleNamespace(model_dump=lambda: pytest.fail("Do not serialize candidates for keyword recall"))
    config = SimpleNamespace(
        target="test-target", design_type=design_type, objective_key="loss", target_chain_ids=["A"]
    )
    for cycle in (1, 99):
        with pytest.raises(RecallComplete):
            await phases.design_cycle(config, cycle, None, [{"sequence": "A" * 10000}], best)
    queries = [call.args[1] for call in memory.retrieve_bundle.call_args_list]
    assert queries[0] == queries[1]
    assert region in queries[0] and "loss" in queries[0]
    assert len(queries[0]) < 200
    assert memory.retrieve_bundle.call_args.kwargs["sequence"] == "A" * 10000


@pytest.mark.asyncio
async def test_retrieve_bundle_splits_cases_and_skills_in_one_recall():
    backend = SimpleNamespace(
        search_multi_modal=AsyncMock(),
        recall_scoped=AsyncMock(
            return_value=[
                SimpleNamespace(text="case-1 evidence", score=0.9, metadata={"id": "c1", "type": "case"}),
                SimpleNamespace(
                    text="skill guidance", score=0.8, metadata={"id": "s1", "name": "CDR Triage", "type": "skill"}
                ),
                SimpleNamespace(
                    text="skill guidance", score=0.7, metadata={"id": "s1", "name": "CDR Triage", "type": "skill"}
                ),
            ]
        ),
    )
    mem = DesignMemory(backend, agent_id="default", app_id="protea", project_id="p1")
    cases, skills = await mem.retrieve_bundle(
        "CCL24_EPI01",
        "query",
        sequence="EVQL",
        structure_path="/tmp/x.cif",
        protocol="protein-eval-1",
        conditions={"design_type": "antibody"},
    )
    assert backend.recall_scoped.await_count == 1
    assert cases == ["case-1 evidence"]
    assert [(s.native_id, s.name) for s in skills] == [("s1", "CDR Triage")]


def test_tiered_learned_skill_preserves_description_and_full_body():
    from opendde_harness.memory_engine.backend import Memory
    from opendde_harness.memory_engine.protea.memory.unified_cases import skill_card
    from opendde_harness.memory_engine.skill_forge.loader import SkillLoader
    from opendde_harness.plugin.protein_design.agents.skills import ProteinDesignSkillCatalog
    from opendde_harness.plugin.protein_design.core.memory import DesignMemory

    full_content = (
        "## Applicability\nCDR redesign.\n\n"
        "## Reasoning principles\n" + ("Keep gate and loss separate. " * 120) + "\n\n"
        "## Steps\n1. Filter by gate_passed.\n2. Switch to inverse folding on plateau.\n\n"
        "## Limitations\nStatic geometry only."
    )
    row = {
        "logical_id": "skill-abc123",
        "data": {
            "name": "CDR Gate Triage",
            "description": "Separate static hotspot gate from scalar loss during CDR redesign.",
            "content": full_content,
            "applicability": {
                "domain": "protein_design",
                "target": "CCL24_EPI01",
                "protocol": "proto-1",
                "source_case_ids": [f"case-{i}" for i in range(50)],
                "sequence_sha256": ["a" * 64 for _ in range(400)],
                "structure_sha256": ["b" * 64 for _ in range(400)],
            },
        },
    }

    # Compact applicability keeps normal-sized skills unclipped in skill_card().
    card = skill_card(row)
    assert "Summary; consult the full skill" not in card
    assert "## Steps" in card
    assert "Switch to inverse folding on plateau." in card
    assert "a" * 64 not in card

    # Even if hit.text was pre-clipped, DesignMemory resolves the full body for Tier-2 use_skill
    # and carries the one-line description into Tier-1 SkillDocument.as_hit().
    clipped_hit = Memory(
        text="Advisory skill: CDR Gate Triage\nSummary; consult the full skill for conditions and limitations.",
        score=0.91,
        metadata={
            "id": "skill-abc123",
            "type": "skill",
            "name": "CDR Gate Triage",
            "record": row,
        },
    )
    dm = DesignMemory(None, agent_id="default")
    learned = dm._learned_from_memories([clipped_hit], top_k=5)
    assert len(learned) == 1
    assert learned[0].description == "Separate static hotspot gate from scalar loss during CDR redesign."
    assert "Switch to inverse folding on plateau." in learned[0].content
    assert "## Limitations" in learned[0].content

    catalog = ProteinDesignSkillCatalog.builtin().overlay_learned(learned)
    mem_docs = [doc for doc in catalog.documents() if doc.source == "memory"]
    assert len(mem_docs) == 1
    hit = mem_docs[0].as_hit()
    assert hit.meta["description"] == "Separate static hotspot gate from scalar loss during CDR redesign."

    loaded = SkillLoader(documents=mem_docs).load(mem_docs[0].qualified_id)
    assert "## Steps" in loaded.content
    assert "Switch to inverse folding on plateau." in loaded.content
    assert "## Limitations" in loaded.content
