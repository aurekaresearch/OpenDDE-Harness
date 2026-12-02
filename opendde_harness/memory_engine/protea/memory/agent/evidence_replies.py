"""Citation-bearing protein-domain output types for the source fork."""

from typing import Literal

from pydantic import Field, create_model

from opendde_harness.memory_engine.protea.llm import StrictOutputModel


class CitedText(StrictOutputModel):
    text: str = Field(min_length=1, max_length=500)
    evidence_ids: list[str] = Field(min_length=1)


class CaseContext(CitedText):
    text: str = Field(min_length=1, max_length=300)


class CaseObservation(CitedText):
    text: str = Field(min_length=1, max_length=500)


class CaseSummary(StrictOutputModel):
    problem: CaseContext
    actions: CaseContext
    outcomes: CaseObservation
    structural_insight: CitedText
    design_advice: CitedText
    applicability: CaseContext
    limitations: CaseObservation


class SkillProposal(StrictOutputModel):
    hypothesis: str
    applicability: str
    test_steps: list[str]
    evidence_ids: list[str]
    limitation: str


class Advisory(StrictOutputModel):
    title: str
    steps: list[str]
    when_to_use: str
    counterexamples: list[str]
    limitations: str


class DreamSkillProposal(SkillProposal):
    id: str


class DreamCandidate(StrictOutputModel):
    id: str
    skills: list[DreamSkillProposal]


class DreamProposal(StrictOutputModel):
    candidates: list[DreamCandidate]


def case_summary_schema(candidate_ids):
    """Expose the same citation boundary to the model and local validation."""
    candidate_ids = tuple(sorted(set(candidate_ids)))
    if not candidate_ids:
        raise ValueError("Protein case requires candidate evidence")
    fields = {}
    for name, field in CaseSummary.model_fields.items():
        cited = create_model(
            "CandidateCitedText_" + name,
            __base__=field.annotation,
            evidence_ids=(list[Literal[candidate_ids]], Field(min_length=1)),
        )
        fields[name] = (cited, ...)
    return create_model("CaseSummary", __base__=CaseSummary, **fields)
