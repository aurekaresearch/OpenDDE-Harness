"""Typed agent phase adapters for OpenDDE Harness protein design."""

from __future__ import annotations

import asyncio
import json
import math
import re
from dataclasses import dataclass, replace
from typing import Any, Mapping

from opendde_harness.plugin.protein_design.agents.policy import (
    DESIGN_SKILLS,
    FULL_REDESIGN_SKILL,
    INVERSE_FOLDING_SKILL,
    MINIBINDER_FULL_SKILL,
    MINIBINDER_INVERSE_SKILL,
    MINIBINDER_POINT_SKILL,
    MINIBINDER_SKILLS,
    POINT_MUTATION_SKILL,
    DesignRouteContext,
    route_design_skills,
    sample_design_skill,
)
from opendde_harness.plugin.protein_design.agents.profiles import AgentRole, profile_for
from opendde_harness.plugin.protein_design.agents.prompt_context import (
    bounded_design_memories,
    compact_gate,
    compact_gate_feedback,
    context_json,
    design_population,
    minibinder_prompt,
    prompt_positions,
    prompt_target_chains,
    quality_candidates,
    reflection_candidates,
)
from opendde_harness.plugin.protein_design.agents.proposal_audit import audit_proposal
from opendde_harness.plugin.protein_design.agents.proposals import ProposalContext, ProposalExecutor
from opendde_harness.plugin.protein_design.agents.reflection import CycleReflection
from opendde_harness.plugin.protein_design.agents.session import StructuredSession
from opendde_harness.plugin.protein_design.agents.skills import ProteinDesignSkillCatalog
from opendde_harness.plugin.protein_design.core.contracts import (
    AnalyzeAgentOutput,
    Candidate,
    DesignAgentOutput,
    ParentSelectionOutput,
    PostFilterAgentOutput,
    QualityBatchOutput,
    WorkflowConfig,
)
from opendde_harness.plugin.protein_design.core.design_cases import recurring_offender_ids
from opendde_harness.plugin.protein_design.core.post_filter import shortlist_candidates
from opendde_harness.plugin.protein_design.prompts import (
    ANALYZE_REPORT_PROMPT,
    DESIGN_PROMPT,
    PARENT_SELECTION_PROMPT,
    QUALITY_CHECK_BATCH_PROMPT,
    REFLECT_ANALYSIS_PROMPT,
)
from opendde_harness.plugin.protein_design.prompts.antibody_design import DESIGN_TASK_CONTEXT
from opendde_harness.plugin.protein_design.tools.agent import ToolContext


def _finite_post_filter_values(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): _finite_post_filter_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_post_filter_values(item) for item in value]
    return value


def _post_filter_excerpt(value: Any) -> Any:
    """Keep bulky raw evidence on disk; explicitly label incomplete excerpts."""
    value = _finite_post_filter_values(value)
    text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= 400:
        return value
    return {"excerpt": text[:360], "truncated": True}


def _forced_design_skill(config: WorkflowConfig, cycle: int) -> str | None:
    """Return an explicitly configured basin-reset skill, if one is due."""
    full_skill = MINIBINDER_FULL_SKILL if config.design_type == "minibinder" else FULL_REDESIGN_SKILL
    if cycle < config.bootstrap_full_redesign_cycles:
        return full_skill
    threshold = config.stagnation_full_redesign_threshold
    streak = int(config.metadata.get("no_improvement_streak", 0))
    last_cycle = int(config.metadata.get("last_stagnation_redesign_cycle", -threshold))
    if threshold and streak >= threshold and cycle - last_cycle >= threshold:
        config.metadata["last_stagnation_redesign_cycle"] = cycle
        return full_skill
    return None


@dataclass(frozen=True)
class DesignCycleResult:
    fold_candidates: list[dict[str, Any]]
    selected_skill_id: str
    memories: list[str]
    learned_skill_ids: tuple[str, ...] = ()
    applied_learned_skill_ids: tuple[str, ...] = ()


class ProteinDesignPhases:
    def __init__(
        self,
        session: StructuredSession,
        compute: Any,
        memory: Any,
        *,
        catalog: ProteinDesignSkillCatalog | None = None,
    ) -> None:
        self._session = session
        self._compute = compute
        self._memory = memory
        self._catalog = catalog or ProteinDesignSkillCatalog.builtin()
        self._executor = ProposalExecutor(compute)

    async def analyze_once(self, config: WorkflowConfig) -> AnalyzeAgentOutput:
        prompt = ANALYZE_REPORT_PROMPT.format(
            target_name=config.target,
            target_sequence=context_json(prompt_target_chains(config.target_chains)),
            target_length=len(config.target_sequence),
            hotspots=prompt_positions(config.fold_options.get("target_hotspots", config.hotspots)),
            binder_name=self._initial_parent(config).get("candidate_id", "initial_binder"),
            binder_sequence=self._parent_chains(self._initial_parent(config)),
            binder_length=sum(len(value) for value in self._parent_chains(self._initial_parent(config)).values()),
            binder_fixed_residues=prompt_positions(config.fixed_residues),
            binder_cdr_regions=prompt_positions(config.cdr_regions),
        )
        if config.design_type == "minibinder":
            prompt = minibinder_prompt(config, parent=self._initial_parent(config))
        profile = profile_for(AgentRole.ANALYZE, config.design_type)
        output = await self._session.run(
            profile,
            prompt,
            skills=self._catalog.select(profile.default_skills),
            tool_context=ToolContext(
                compute=self._compute,
                metadata=self._tool_metadata(
                    config,
                    target=config.target,
                    task_id=config.metadata.get("task_id"),
                ),
            ),
        )
        if not isinstance(output, AnalyzeAgentOutput):
            output = AnalyzeAgentOutput.model_validate(output)
        return output

    async def select_parent(
        self,
        config: WorkflowConfig,
        cycle: int,
        candidates: list[Candidate],
    ) -> Candidate:
        ordered = sorted(
            candidates,
            key=lambda candidate: float(candidate.objective) if candidate.objective is not None else float("inf"),
            reverse=not config.minimize,
        )
        lines = [
            f"Optimization metric: {config.objective_key} ({'lower' if config.minimize else 'higher'} is better)",
            "| Candidate | Parent | Score | ipTM | pLDDT | ipSAE |",
            "|:--|:--|--:|--:|--:|--:|",
        ]
        for candidate in ordered:
            lines.append(
                f"| {candidate.candidate_id} | "
                f"{candidate.metadata.get('parent_id', 'None')} | "
                f"{candidate.objective} | {self._metric(candidate, 'iptm')} | "
                f"{self._metric(candidate, 'plddt')} | "
                f"{self._metric(candidate, 'ipsae')} |"
            )
        prompt = PARENT_SELECTION_PROMPT.format(
            cycle_num=cycle,
            candidate_table="\n".join(lines),
            reflect_feedback=config.metadata.get(
                "reflection",
                "No reflection feedback is available yet.",
            ),
        )
        if config.design_type == "minibinder":
            prompt = minibinder_prompt(
                config,
                candidates=[item.model_dump(mode="json") for item in ordered],
                reflection=config.metadata.get("reflection"),
            )
        profile = profile_for(AgentRole.PARENT_SELECTION, config.design_type)
        try:
            output = await self._session.run(
                profile,
                prompt,
                skills=(),
                tool_context=ToolContext(
                    compute=self._compute,
                    metadata=self._tool_metadata(
                        config,
                        task_id=config.metadata.get("task_id"),
                        cycle=cycle,
                    ),
                ),
            )
            if not isinstance(output, ParentSelectionOutput):
                output = ParentSelectionOutput.model_validate(output)
            selected_name = output.parent_selection.selected_parent_name
            selected = next(candidate for candidate in ordered if candidate.candidate_id == selected_name)
            config.metadata["parent_selection"] = output.model_dump(mode="json")
            return selected
        except Exception as exc:
            config.metadata["parent_selection"] = {
                "strategy": "llm",
                "fallback": "population_best",
                "error": str(exc),
            }
            return ordered[0]

    async def design_cycle(
        self,
        config: WorkflowConfig,
        cycle: int,
        analysis: AnalyzeAgentOutput,
        parents: list[dict[str, Any]],
        best: Candidate | None,
    ) -> DesignCycleResult:
        parent = parents[0] if parents else self._initial_parent(config)
        chains = self._parent_chains(parent)
        # Keyword recall needs reusable design concepts, not a serialized fold
        # result (sequences, paths and contact arrays can overwhelm the index).
        region = "binder interface" if config.design_type == "minibinder" else "antibody CDR"
        query = f"{region} optimization {config.objective_key[:64]} hotspot contact gate mutation lessons"
        sequence = parent.get("sequence") or "".join(chains.values()) or None
        structure_path = parent.get("structure_path")
        chain_roles = {
            **{chain: "target" for chain in config.target_chain_ids},
            **{chain: "binder" for chain in chains},
        }
        protocol = None
        if hasattr(config, "fold_options"):
            from opendde_harness.plugin.protein_design.core.runtime import evaluation_protocol_id

            protocol = evaluation_protocol_id(config)
        conditions = (
            json.loads(
                json.dumps(
                    {
                        "design_type": config.design_type,
                        "hotspots": config.hotspots,
                        "fixed_residues": config.fixed_residues,
                        "cdr_regions": getattr(config, "cdr_regions", {}),
                    }
                )
            )
            if hasattr(config, "hotspots") and hasattr(config, "fixed_residues")
            else None
        )
        raw_memories, learned = await self._memory.retrieve_bundle(
            config.target,
            query,
            sequence=sequence,
            structure_path=structure_path,
            chain_roles=chain_roles,
            protocol=protocol,
            conditions=conditions,
        )
        memories = bounded_design_memories(raw_memories)
        catalog = self._catalog.overlay_learned(learned)
        learned_names = tuple(
            name
            for name in catalog.names()
            if name not in self._catalog.names() and "design" in catalog.require(name).roles
        )
        route = route_design_skills(
            DesignRouteContext(
                design_type=config.design_type,
                parent_sequences=chains,
                mutable_positions=config.mutable_positions,
                population_size=int(config.metadata.get("population_size", len(parents))),
                inverse_folding_available=(bool(parent.get("structure_path") or config.initial_structure_path)),
                esm2_available=config.esm2_available,
                skill_weights=(
                    {
                        key: config.skill_weights.get(key, 0.0)
                        for key in (MINIBINDER_SKILLS if config.design_type == "minibinder" else DESIGN_SKILLS)
                    }
                    if config.router_selection_strategy == "weighted" and config.skill_weights is not None
                    else config.skill_weights
                ),
                force_skill_id=_forced_design_skill(config, cycle),
            )
        )
        if config.router_selection_strategy == "weighted":
            route = sample_design_skill(route, seed=config.seed, cycle=cycle)
        gate_feedback = compact_gate_feedback(config.metadata.get("gate_feedback", "not available"))
        parent_metrics = parent.get("metrics") or {}
        prompt = DESIGN_PROMPT.format(
            target_name=config.target,
            target_sequence=context_json(prompt_target_chains(config.target_chains)),
            target_length=len(config.target_sequence),
            hotspots=context_json(prompt_positions(config.fold_options.get("target_hotspots", config.hotspots))),
            binder_chain_ids=context_json(sorted(chains)),
            parent_id=parent.get("candidate_id") or parent.get("id"),
            parent_binder_sequence=context_json(chains),
            parent_binder_length=sum(len(value) for value in chains.values()),
            parent_structure_path=parent.get("structure_path") or config.initial_structure_path,
            parent_iptm=parent_metrics.get("iptm"),
            parent_plddt=parent_metrics.get("plddt"),
            parent_ipsae=parent_metrics.get("ipsae"),
            parent_ranking_score=parent_metrics.get("ranking_score"),
            metric_context=context_json(parent_metrics),
            mutable_positions_formatted=context_json(prompt_positions(config.mutable_positions)),
            antibody_population_info=context_json(design_population(parents, parent, gate_feedback)),
            parent_selection_mode="python_deterministic",
            parent_selection_guidance="Python selected the parent; do not replace it.",
            phase_analyze_summary=analysis.downstream_header,
            cdr_contact_gate_feedback=context_json(gate_feedback),
            design_skill_route=route.prompt_block(),
            no_improvement_streak=config.metadata.get("no_improvement_streak", 0),
            stagnation_guidance=config.metadata.get("stagnation_guidance", "Use current evidence."),
            long_term_memory_context="\n".join(memories) or "none",
            feedback_summary=context_json(config.metadata.get("reflection", "none")),
            quality_check_summary=context_json(config.metadata.get("quality", "none")),
            num_sequences=config.candidates_per_cycle,
            cycle_num=cycle,
            num_mutations_instruction=config.mutation_count_instruction,
        )
        if config.design_type == "minibinder":
            prompt = minibinder_prompt(
                config,
                parent=parent,
                analysis=analysis.downstream_header,
                structure_path=parent.get("structure_path") or config.initial_structure_path,
                route=route.prompt_block(),
                candidate_count=config.candidates_per_cycle,
                mutation_budget=config.mutation_count_bounds,
                cycle=cycle,
                population=parents,
                reflection=config.metadata.get("reflection"),
                gate_feedback=config.metadata.get("gate_feedback"),
                memories=memories,
            )
        profile = self._design_profile(config)
        skill_names = route.allowed_skill_ids
        output = await self._session.run(
            profile,
            prompt,
            skills=catalog.for_role("design", (*skill_names, *learned_names)),
            tool_context=ToolContext(
                compute=self._compute,
                metadata=self._tool_metadata(
                    config,
                    target=config.target,
                    task_id=config.metadata.get("task_id"),
                    cycle=cycle,
                    parent=parent,
                ),
            ),
        )
        if not isinstance(output, DesignAgentOutput):
            output = DesignAgentOutput.model_validate(output)
        applied_learned = self._validated_learned_skill_ids(output.applied_learned_skill_ids, learned_names)
        context = ProposalContext(
            parent_id=str(parent.get("candidate_id") or parent.get("id") or "parent"),
            parent_sequences=chains,
            mutable_positions=config.mutable_positions,
            parent_structure_path=parent.get("structure_path") or config.initial_structure_path,
            candidate_count=config.candidates_per_cycle,
            cycle=cycle,
            placement=config.placement,
            mutation_count_bounds=config.mutation_count_bounds,
        )
        selected_skill_id = output.skill_id
        proposals = []
        repair_prompt = prompt
        for attempt in range(3):
            attempt_context = (
                replace(context, candidate_count=max(1, config.candidates_per_cycle - len(proposals)))
                if proposals and selected_skill_id in {INVERSE_FOLDING_SKILL, MINIBINDER_INVERSE_SKILL}
                else context
            )
            try:
                batch = await self._executor.execute(output, route, attempt_context)
            except Exception as exc:
                batch = []
                self._executor.last_errors = [str(exc)]
            existing_ids = {proposal.candidate_id for proposal in proposals}
            existing_sequences = {tuple(sorted(proposal.chains.items())) for proposal in proposals}
            pending: list[tuple[Any, tuple[tuple[str, str], ...]]] = []
            batch_ids = set(existing_ids)
            batch_sequences = set(existing_sequences)
            for proposal in batch:
                fingerprint = tuple(sorted(proposal.chains.items()))
                if fingerprint in batch_sequences:
                    continue
                if proposal.candidate_id in batch_ids:
                    if selected_skill_id not in {INVERSE_FOLDING_SKILL, MINIBINDER_INVERSE_SKILL}:
                        continue
                    next_index = len(batch_ids) + 1
                    candidate_id = f"inverse_folding_{next_index:03d}"
                    while candidate_id in batch_ids:
                        next_index += 1
                        candidate_id = f"inverse_folding_{next_index:03d}"
                    proposal = proposal.model_copy(update={"candidate_id": candidate_id})
                batch_ids.add(proposal.candidate_id)
                batch_sequences.add(fingerprint)
                pending.append((proposal, fingerprint))
            if pending:
                to_audit: list[tuple[Any, tuple[tuple[str, str], ...]]] = []
                for proposal, fingerprint in pending:
                    if proposal.execution_backend in {"esm2", "inverse_folding"}:
                        if len(proposals) >= config.candidates_per_cycle:
                            break
                        proposals.append(proposal)
                        existing_ids.add(proposal.candidate_id)
                        existing_sequences.add(fingerprint)
                    else:
                        to_audit.append((proposal, fingerprint))
                if to_audit and len(proposals) < config.candidates_per_cycle:
                    audit_tool_context = ToolContext(
                        compute=self._compute,
                        metadata=self._tool_metadata(config, task_id=config.metadata.get("task_id"), cycle=cycle),
                    )
                    audit_outcomes = await asyncio.gather(
                        *(
                            audit_proposal(
                                self._session,
                                profile,
                                context,
                                proposal,
                                output.selection_reason,
                                audit_tool_context,
                            )
                            for proposal, _ in to_audit
                        ),
                        return_exceptions=True,
                    )
                    for (proposal, fingerprint), outcome in zip(to_audit, audit_outcomes, strict=True):
                        if isinstance(outcome, ValueError):
                            self._executor.last_errors = [*self._executor.last_errors, str(outcome)]
                            continue
                        if isinstance(outcome, BaseException):
                            raise outcome
                        if len(proposals) >= config.candidates_per_cycle:
                            break
                        proposals.append(proposal)
                        existing_ids.add(proposal.candidate_id)
                        existing_sequences.add(fingerprint)
            if len(proposals) >= config.candidates_per_cycle:
                break
            if selected_skill_id not in {
                POINT_MUTATION_SKILL,
                FULL_REDESIGN_SKILL,
                INVERSE_FOLDING_SKILL,
                MINIBINDER_POINT_SKILL,
                MINIBINDER_FULL_SKILL,
                MINIBINDER_INVERSE_SKILL,
            }:
                break
            if attempt == 2:
                break
            remaining_slots = max(1, config.candidates_per_cycle - len(proposals))
            slot_guidance = (
                f"Return at most {remaining_slots} anchor plan(s) in `candidates` "
                f"(remaining cycle budget: {remaining_slots})."
                if selected_skill_id in {INVERSE_FOLDING_SKILL, MINIBINDER_INVERSE_SKILL}
                else f"Return {remaining_slots} replacement candidate(s) (remaining cycle budget: {remaining_slots})."
            )
            repair_prompt = (
                f"{prompt}\n\n"
                "Repair only the missing invalid candidates. Preserve the selected "
                f"skill_id {selected_skill_id!r}. {slot_guidance} Do not repeat valid candidate IDs "
                f"{sorted(existing_ids)}. Validation errors: "
                f"{self._executor.last_errors}. Return corrected JSON only."
            )
            output = await self._session.run(
                profile,
                repair_prompt,
                skills=catalog.for_role("design", (*skill_names, *learned_names)),
                tool_context=ToolContext(
                    compute=self._compute,
                    metadata=self._tool_metadata(
                        config,
                        target=config.target,
                        task_id=config.metadata.get("task_id"),
                        cycle=cycle,
                        parent=parent,
                        repair_attempt=attempt + 1,
                    ),
                ),
            )
            if not isinstance(output, DesignAgentOutput):
                output = DesignAgentOutput.model_validate(output)
            if output.skill_id != selected_skill_id:
                output = output.model_copy(update={"skill_id": selected_skill_id})
            applied_learned = self._validated_learned_skill_ids(output.applied_learned_skill_ids, learned_names)
        if not proposals:
            raise ValueError(
                f"Design Agent produced no valid candidates after format repair: {self._executor.last_errors}"
            )
        fold_candidates = []
        used_fold_ids: set[str] = set()
        for proposal in proposals:
            sequence = "".join(proposal.chains.values())
            stem = re.sub(r"^(?:c\d{4}_)+", "", proposal.candidate_id) or proposal.candidate_id
            candidate_id = f"c{cycle:04d}_{stem}"
            if candidate_id in used_fold_ids:
                candidate_id = f"c{cycle:04d}_{proposal.candidate_id}"
            used_fold_ids.add(candidate_id)
            fold_candidates.append(
                {
                    "candidate_id": candidate_id,
                    "sequence": sequence,
                    "chains": {**config.target_chains, **proposal.chains},
                    "metadata": {
                        **proposal.metadata,
                        "design_type": config.design_type,
                        "parent_id": proposal.parent_id,
                        "skill_id": selected_skill_id,
                        "applied_learned_skill_ids": list(applied_learned),
                        "mutations": [item.model_dump() for item in proposal.mutations],
                        "strategy": proposal.strategy,
                        "risk_level": proposal.risk_level,
                        "execution_backend": proposal.execution_backend,
                    },
                }
            )
        config.metadata["learned_skills_retrieved"] = list(learned_names)
        config.metadata["learned_skills_applied"] = list(applied_learned)
        return DesignCycleResult(
            fold_candidates,
            selected_skill_id,
            memories,
            learned_names,
            applied_learned,
        )

    @staticmethod
    def _validated_learned_skill_ids(requested: list[str], available: tuple[str, ...]) -> tuple[str, ...]:
        """Keep only retrieved advisory skills; never let memory bypass the Router."""
        allowed = set(available)
        return tuple(name for name in dict.fromkeys(requested) if name in allowed)[:3]

    async def quality_cycle(
        self,
        config: WorkflowConfig,
        cycle: int,
        candidates: list[Candidate],
        analysis: AnalyzeAgentOutput,
    ) -> QualityBatchOutput:
        payload = {
            "task_id": config.metadata.get("task_id"),
            "candidates": [item.model_dump(mode="json") for item in candidates],
            "binder_chain_ids": list(config.binder_chains),
            "output_dir": config.fold_options.get("output_dir"),
        }
        try:
            objective = (
                {
                    "available": False,
                    "reason": "antibody developability tools are not applicable to minibinders",
                    "results": {},
                }
                if config.design_type == "minibinder"
                else await self._compute.developability(payload)
            )
        except Exception as exc:
            objective = {"available": False, "error": str(exc), "results": []}
        summaries = quality_candidates(payload["candidates"], minibinder=config.design_type == "minibinder")
        prompt = QUALITY_CHECK_BATCH_PROMPT.format(
            phase_analyze_summary=analysis.downstream_header,
            objective_tool_results=context_json(objective),
            candidates=context_json(summaries),
        )
        if config.design_type == "minibinder":
            prompt = json.dumps(
                {
                    "instruction": "Assess every supplied candidate ID exactly once. Missing evidence is unknown; "
                    "omitted execution records are not evidence of failure.",
                    "design_type": "minibinder",
                    "objective_key": config.objective_key,
                    "minimize": config.minimize,
                    "developability": json.loads(context_json(objective)),
                    "candidates": json.loads(context_json(summaries)),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        profile = profile_for(AgentRole.QUALITY, config.design_type)
        output = await self._session.run(
            profile,
            prompt,
            skills=self._catalog.select(profile.default_skills),
            tool_context=ToolContext(
                compute=self._compute,
                metadata=self._tool_metadata(
                    config,
                    task_id=config.metadata.get("task_id"),
                    cycle=cycle,
                ),
            ),
        )
        if not isinstance(output, QualityBatchOutput):
            output = QualityBatchOutput.model_validate(output)
        objective_results = objective.get("results") if isinstance(objective, Mapping) else None
        if not isinstance(objective_results, Mapping):
            objective_results = {}
        # Candidates are the durable data passed to the population and later
        # post-filter stage. Persist both objective evidence and the Quality
        # Agent decision so post-filter never has to infer or recompute it.
        for candidate in candidates:
            candidate.metadata["developability_evidence"] = dict(objective_results.get(candidate.candidate_id) or {})
            if config.design_type == "minibinder":
                candidate.metadata["developability_evidence"] = {"available": False, "reason": objective["reason"]}
            decision = output.results.get(candidate.candidate_id)
            if decision is not None:
                candidate.metadata["quality_check"] = decision.model_dump(mode="json")
        return output

    async def reflect_cycle(
        self,
        config: WorkflowConfig,
        cycle: int,
        candidates: list[Candidate],
        parent: Candidate | dict[str, Any] | None,
        analysis: AnalyzeAgentOutput,
        quality: QualityBatchOutput | None,
    ) -> CycleReflection:
        if isinstance(parent, Candidate):
            parent = parent.model_dump()
        parent = parent or {}
        parent_metrics = parent.get("metrics") or {}
        parent_id = parent.get("candidate_id") or parent.get("id")
        parent_sequence = parent.get("sequence") or "".join((parent.get("chains") or {}).values())
        structure_paths = [item.structure_path for item in candidates if item.structure_path]
        summaries = reflection_candidates(
            [item.model_dump(mode="json") for item in candidates], minibinder=config.design_type == "minibinder"
        )
        prompt = REFLECT_ANALYSIS_PROMPT.format(
            target_name=config.target,
            target_sequence=config.target_sequence,
            target_length=len(config.target_sequence),
            hotspots=context_json(prompt_positions(config.hotspots)),
            quality_check_summary=context_json(quality.model_dump() if quality else "unavailable"),
            trajectory_summary=context_json(config.metadata.get("trajectory_summary", "unavailable")),
            cycle_num=cycle,
            parent_name=parent_id,
            parent_backend=config.fold_backend,
            parent_sequence=parent_sequence,
            parent_iptm=parent_metrics.get("iptm"),
            parent_plddt=parent_metrics.get("plddt"),
            parent_ranking_score=parent_metrics.get("ranking_score"),
            parent_loglikelihood=parent_metrics.get("loglikelihood"),
            parent_metric_context=context_json(parent_metrics),
            fold_results_table=context_json(summaries),
            phase_analyze_summary=analysis.downstream_header,
            candidates_json_path=config.metadata.get("candidates_json_path", "in-memory"),
            objective_key=config.objective_key,
            minimize=config.minimize,
            binder_chain_ids=context_json(sorted(config.binder_chains)),
            target_chain_ids=context_json(config.target_chain_ids),
            structure_path_catalog=context_json(structure_paths),
            epitope_analysis=context_json(config.metadata.get("epitope_analysis", "unavailable")),
        )
        if config.design_type == "minibinder":
            prompt = minibinder_prompt(
                config,
                cycle=cycle,
                parent=parent,
                candidates=summaries,
                analysis=analysis.model_dump(),
                quality=quality.model_dump() if quality else None,
                trajectory=config.metadata.get("trajectory_summary"),
            )
        profile = profile_for(AgentRole.REFLECTION, config.design_type)
        advice = await self._session.run(
            profile,
            prompt,
            skills=self._catalog.select(profile.default_skills),
            tool_context=ToolContext(
                compute=self._compute,
                metadata=self._tool_metadata(
                    config,
                    task_id=config.metadata.get("task_id"),
                    cycle=cycle,
                ),
            ),
        )

        def observation(row):
            recorded = {
                key: row[key]
                for key in ("candidate_id", "parent_id", "objective", "metrics", "mutations")
                if key in row
            }
            recorded["gate_evidence"] = {
                k: v for k, v in row["gate_evidence"].items() if not isinstance(v, (list, dict))
            }
            if (
                row.get("parent_id") == parent_id
                and parent_id is not None
                and parent.get("objective") is not None
                and row.get("objective") is not None
            ):
                delta = row["objective"] - parent["objective"]
                recorded["objective_improvement"] = -delta if config.minimize else delta
            return recorded

        return CycleReflection(
            selected_parent={
                "candidate_id": parent_id,
                "objective": parent.get("objective"),
                "metrics": parent_metrics,
            },
            objective_key=config.objective_key,
            candidates=[observation(row) for row in summaries],
            interpretation=advice,
        )

    async def post_filter_run(
        self,
        config: WorkflowConfig,
        candidates: list[Candidate],
        analysis: AnalyzeAgentOutput,
    ) -> PostFilterAgentOutput:
        candidates = shortlist_candidates(
            candidates,
            top_k=config.post_filter_top_k,
            minimize=config.minimize,
            design_type=config.design_type,
            shortlist_limit=getattr(config, "post_filter_shortlist_size", None),
        )
        top_k = min(config.post_filter_top_k, len(candidates))
        recurring_offenders = recurring_offender_ids(config.metadata.get("recurring_offenders"))
        candidate_ids = {candidate.candidate_id for candidate in candidates}
        short_ids = [f"C{index:03d}" for index in range(1, len(candidates) + 1)]
        alias_map = {
            alias: candidate.candidate_id
            for alias, candidate in zip(short_ids, candidates, strict=True)
            if alias not in candidate_ids
        }
        candidate_evidence = [
            self._post_filter_evidence(
                item,
                recurring_offenders,
                design_type=config.design_type,
                short_id=short_id,
            )
            for short_id, item in zip(short_ids, candidates, strict=True)
        ]
        prompt = json.dumps(
            {
                "target": config.target,
                "objective_key": config.objective_key,
                "minimize": config.minimize,
                "analysis": analysis.downstream_header[:2000],
                "cdr_regions": prompt_positions(config.cdr_regions),
                "metric_definitions": {
                    "iptm": "Interface confidence, 0-1; higher is generally better, not measured affinity.",
                    "ptm": "Global fold confidence, 0-1; higher is generally better.",
                    "plddt": "Normalized local confidence, 0-1; higher is generally better.",
                    "ranking_score": "Backend composite ranking score; overlaps with other confidence metrics.",
                    "binder_rmsd": "Angstroms, binder CA RMSD after target alignment to the pre-refold pose; lower indicates pose consistency, not affinity.",
                    "ipsae": "Interface confidence derived from aligned error; higher is generally better.",
                    "cdr_contact_fraction": "CDR share of binder contacts; interpret with interface and hotspot evidence.",
                    "framework_contact_fraction": "Framework share of binder contacts; lower is generally preferred.",
                    "loglikelihood": "Sequence-model compatibility; higher is generally better for comparable sequences.",
                    "objective": "Search objective only; direction is given by minimize. Do not let it dictate final order.",
                },
                "top_k": top_k,
                "rank_count": top_k,
                "candidate_evidence": candidate_evidence,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        if config.design_type == "minibinder":
            prompt = minibinder_prompt(
                config,
                top_k=top_k,
                rank_count=top_k,
                candidate_evidence=candidate_evidence,
            )
        profile = profile_for(AgentRole.POST_FILTER, config.design_type)

        def _validate_output(output: PostFilterAgentOutput) -> None:
            output.resolve_aliases(alias_map)
            output.validate_ranking(candidate_ids, top_k=top_k)

        result = await self._session.run(
            profile,
            prompt,
            output_validator=_validate_output,
            skills=self._catalog.select(profile.default_skills),
            tool_context=ToolContext(
                compute=self._compute,
                metadata=self._tool_metadata(
                    config,
                    task_id=config.metadata.get("task_id"),
                    cycle=config.cycles,
                ),
            ),
        )
        result.resolve_aliases(alias_map)
        return result

    @staticmethod
    def _post_filter_evidence(
        candidate: Candidate,
        recurring_offenders: list[str],
        *,
        design_type: str = "antibody",
        short_id: str | None = None,
    ) -> dict[str, Any]:
        metrics = candidate.metrics
        metadata = candidate.metadata
        gate = metadata.get("gate_evidence")
        gate = gate if isinstance(gate, Mapping) else {}
        loss = metadata.get("loss")
        loss = loss if isinstance(loss, Mapping) else {}
        components = loss.get("components") or loss.get("terms") or {}
        if not isinstance(components, Mapping):
            components = {}
        metric_names = (
            "iptm",
            "plddt",
            "ipsae",
            "ranking_score",
            "ptm",
            "binder_rmsd",
            "cdr_contact_fraction",
            "framework_contact_fraction",
            "loglikelihood",
        )
        supplied = {
            name: value if value is not None and math.isfinite(value) else None
            for name in metric_names
            for value in [metrics.get(name)]
        }
        evidence = {
            **({"short_id": short_id} if short_id is not None else {}),
            "candidate_id": candidate.candidate_id,
            "sequence": candidate.sequence,
            "objective": candidate.objective,
            "objective_components": _post_filter_excerpt(components),
            "refold_metrics": supplied,
            "binder_rmsd_evidence": _post_filter_excerpt(metadata.get("binder_rmsd_evidence", {"available": False})),
            "gate_evidence": _post_filter_excerpt(compact_gate(gate, minibinder=design_type == "minibinder")),
            "gate_passed": metadata.get("gate_passed", metrics.get("gate_passed")),
            "interface": {
                "cdr_contact_fraction": metrics.get("cdr_contact_fraction"),
                "framework_contact_fraction": metrics.get("framework_contact_fraction"),
                "contacted_hotspots": _post_filter_excerpt(gate.get("contacted_hotspots", [])),
                "missed_hotspots": _post_filter_excerpt(gate.get("missed_hotspots", [])),
                "cdr3_target_contacts": gate.get("cdr3_total_target_contacts"),
                "recurring_offenders": _post_filter_excerpt(recurring_offenders),
            },
            "developability": {
                "objective": _post_filter_excerpt(metadata.get("developability_evidence", {})),
                "quality_agent": _post_filter_excerpt(metadata.get("quality_check", {})),
            },
            "lineage": {
                "parent_id": metadata.get("parent_id"),
                "skill_id": metadata.get("skill_id"),
            },
            "missing_fields": [name for name, value in supplied.items() if value is None],
        }
        if design_type == "minibinder":
            for name in ("cdr_contact_fraction", "framework_contact_fraction"):
                evidence["refold_metrics"].pop(name, None)
                evidence["interface"].pop(name, None)
                if name in evidence["missing_fields"]:
                    evidence["missing_fields"].remove(name)
            evidence["interface"].pop("cdr3_target_contacts", None)
            evidence["interface"].update(
                {
                    name: gate.get(name)
                    for name in ("total_binder_contacts", "binder_interface_residues", "coverage_ratio")
                }
            )
            evidence["not_applicable"] = ["cdr_contact_fraction", "framework_contact_fraction", "cdr3_target_contacts"]
        # JSON permits NaN by default, but it is not measured evidence. Normalize
        # all nested values, not only the named refold metrics.
        return _finite_post_filter_values(evidence)

    @staticmethod
    def _tool_metadata(config: WorkflowConfig, **values: Any) -> dict[str, Any]:
        metadata = {
            "objective_key": config.objective_key,
            "minimize": config.minimize,
            "reflection_interval": config.reflection_interval,
            "binder_chain_ids": list(config.binder_chains),
            "cdr_regions": config.cdr_regions,
            "candidates_json_path": str(config.metadata.get("candidates_json_path") or "in-memory"),
            **values,
        }
        if config.llm_model:
            metadata["llm_model"] = config.llm_model
        if config.llm_max_tokens is not None:
            metadata["llm_max_tokens"] = config.llm_max_tokens
        return metadata

    @classmethod
    def _design_profile(cls, config: WorkflowConfig):
        profile = profile_for(AgentRole.DESIGN, config.design_type)
        if config.design_type == "minibinder":
            return profile
        # Derive task constants from configuration, never the current parent,
        # cycle number, Router choice, reflection, or retrieved memories.
        task_context = DESIGN_TASK_CONTEXT.format(
            target_name=context_json(config.target),
            target_sequence=context_json(prompt_target_chains(config.target_chains) or config.target_sequence),
            target_length=len(config.target_sequence),
            hotspots=context_json(prompt_positions(config.fold_options.get("target_hotspots", config.hotspots))),
            binder_chain_ids=context_json(sorted(cls._parent_chains(cls._initial_parent(config)))),
            mutable_positions_formatted=context_json(prompt_positions(config.mutable_positions)),
            fixed_residues=context_json(prompt_positions(config.fixed_residues)),
            objective_key=config.objective_key,
            minimize=context_json(config.minimize),
        )
        return replace(profile, system_prompt=profile.system_prompt.rstrip() + "\n\n" + task_context.strip())

    @staticmethod
    def _initial_parent(config: WorkflowConfig) -> dict[str, Any]:
        if config.initial_candidates:
            return config.initial_candidates[0]
        return {
            "candidate_id": "initial",
            "chains": config.binder_chains,
            "structure_path": config.initial_structure_path,
        }

    @staticmethod
    def _parent_chains(parent: Mapping[str, Any]) -> dict[str, str]:
        chains = parent.get("chains") or (parent.get("metadata") or {}).get("chains")
        if isinstance(chains, Mapping):
            return {str(key): str(value) for key, value in chains.items()}
        sequence = parent.get("sequence")
        chain_id = str((parent.get("metadata") or {}).get("chain_id", "D"))
        return {chain_id: str(sequence or "")}

    @staticmethod
    def _metric(candidate: Candidate | None, name: str) -> Any:
        return candidate.metrics.get(name) if candidate else None
