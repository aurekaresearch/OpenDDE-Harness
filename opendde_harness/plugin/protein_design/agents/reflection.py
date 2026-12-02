"""Structured output contract for the Reflect Agent."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class MiniBinderReflection(BaseModel):
    summary: str
    evidence: list[str] = Field(default_factory=list)
    next_cycle_recommendations: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)

    def to_design_directives(self) -> str:
        return self.model_dump_json()


class MetricSnapshot(BaseModel):
    candidate_id: str
    backend: Optional[str] = None
    mutations: List[str] = Field(default_factory=list)
    iptm: Optional[float] = None
    plddt: Optional[float] = None
    ranking_score: Optional[float] = None
    loglikelihood: Optional[float] = None
    cdr_rmsd: Optional[float] = None


class ImprovementCounts(BaseModel):
    iptm: int = Field(ge=0)
    plddt: int = Field(ge=0)
    ranking_score: int = Field(ge=0)


class PerformanceBreakdown(BaseModel):
    category: Literal["backend", "cdr", "mechanism"]
    label: str
    candidate_count: int = Field(ge=0)
    improved_count: int = Field(ge=0)
    summary: str


class PerformanceSummary(BaseModel):
    parent: MetricSnapshot
    best_candidate: Optional[MetricSnapshot] = None
    worst_candidate: Optional[MetricSnapshot] = None
    improvement_counts: ImprovementCounts
    breakdowns: List[PerformanceBreakdown] = Field(default_factory=list)
    observation: str


class PatternGroup(BaseModel):
    cdr: str
    mechanism: str
    candidate_ids: List[str]
    mutations: List[str]
    metric_evidence: List[str]
    rationale: str
    reusable_lesson: str = ""
    future_constraints: List[str] = Field(default_factory=list)


class CDRContactQuality(BaseModel):
    cdr: str
    residue_range: str
    epitope_contact_count: int = Field(ge=0)
    mean_interface_plddt: Optional[float] = None
    mean_interface_pae: Optional[float] = None
    hydrogen_bonds: int = Field(default=0, ge=0)
    salt_bridges: int = Field(default=0, ge=0)
    hydrophobic_contacts: int = Field(default=0, ge=0)
    status: str


class InterfaceResidueDirective(BaseModel):
    residue_anchor: str
    action: Literal["keep", "optimize", "avoid"]
    target_contacts: List[str] = Field(default_factory=list)
    reason: str


class UncontactedHotspot(BaseModel):
    hotspot: str
    nearest_cdr_residue: Optional[str] = None
    distance_angstrom: Optional[float] = None


class HotspotCoverage(BaseModel):
    contacted: List[str] = Field(default_factory=list)
    not_contacted: List[UncontactedHotspot] = Field(default_factory=list)


class StructureEpitopeAnalysis(BaseModel):
    available: bool
    cdr_contacts: List[CDRContactQuality] = Field(default_factory=list)
    interface_residues: List[InterfaceResidueDirective] = Field(default_factory=list)
    hotspot_coverage: HotspotCoverage = Field(default_factory=HotspotCoverage)
    summary: str


class EvidenceSection(BaseModel):
    available: bool
    summary: str
    evidence: List[str] = Field(default_factory=list, max_length=4)
    constraints: List[str] = Field(default_factory=list, max_length=4)


class NextCycleRecommendation(BaseModel):
    priority: int = Field(ge=1)
    cdr: str
    action: str
    evidence_basis: str
    confidence: Literal["high", "medium", "low"]
    mutation_budget: Optional[str] = None
    constraints: List[str] = Field(default_factory=list, max_length=4)


class ReflectionAdvice(BaseModel):
    """Structured reflection consumed by the next design cycle."""

    successful_patterns: List[PatternGroup] = Field(default_factory=list, max_length=3)
    failure_patterns: List[PatternGroup] = Field(default_factory=list, max_length=3)
    sequence_plausibility: EvidenceSection
    developability: EvidenceSection
    search_trajectory_analysis: EvidenceSection
    evolutionary_tree_analysis: EvidenceSection
    next_cycle_recommendations: List[NextCycleRecommendation] = Field(default_factory=list, max_length=6)

    def to_design_directives(self) -> str:
        """Return only compact, actionable evidence for downstream agents."""
        lines = ["### DESIGN DIRECTIVES"]

        lines.append("PATTERN_EVIDENCE:")
        for item in self.successful_patterns[:3]:
            lines.append(f"- SUCCESS {item.cdr}/{item.mechanism} | {item.reusable_lesson or item.rationale}")
        for item in self.failure_patterns[:3]:
            constraint = "; ".join(item.future_constraints) or item.reusable_lesson or item.rationale
            lines.append(f"- AVOID {item.cdr}/{item.mechanism} | {constraint}")

        lines.append("SEARCH_HISTORY:")
        lines.append(f"- {self.search_trajectory_analysis.summary}")
        for item in self.search_trajectory_analysis.constraints[:4]:
            lines.append(f"- CONSTRAINT {item}")

        lines.append("EVOLUTIONARY_HISTORY:")
        lines.append(f"- {self.evolutionary_tree_analysis.summary}")
        for item in self.evolutionary_tree_analysis.constraints[:4]:
            lines.append(f"- CONSTRAINT {item}")

        lines.append("NEXT_PRIORITY:")
        for item in sorted(self.next_cycle_recommendations, key=lambda value: value.priority)[:6]:
            budget = f" | budget={item.mutation_budget}" if item.mutation_budget else ""
            constraints = f" | constraints={'; '.join(item.constraints)}" if item.constraints else ""
            lines.append(
                f"- P{item.priority} {item.cdr}: {item.action} | "
                f"evidence={item.evidence_basis} | confidence={item.confidence}{budget}{constraints}"
            )
        return "\n".join(lines)


class ReflectOutput(ReflectionAdvice):
    """Reader for previously saved full reflection replies."""

    performance_summary: PerformanceSummary
    structure_and_epitope: StructureEpitopeAnalysis


class CycleReflection(BaseModel):
    """Recorded evidence and agent interpretation have separate provenance."""

    selected_parent: dict
    objective_key: str
    candidates: list[dict]
    interpretation: ReflectionAdvice | MiniBinderReflection

    def to_design_directives(self) -> str:
        evidence = self.model_dump_json(exclude={"interpretation"})
        return (
            f"Recorded cycle evidence:\n{evidence}\nAgent interpretation:\n{self.interpretation.to_design_directives()}"
        )
