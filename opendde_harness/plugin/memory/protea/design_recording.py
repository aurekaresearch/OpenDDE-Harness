"""Record immutable design observations and publish one canonical AgentCase."""

import asyncio
import json
import logging
from pathlib import Path

from opendde_harness.memory_engine.protea.observations import finite as _finite
from opendde_harness.memory_engine.protea.observations import sequence_changes
from opendde_harness.memory_engine.protea.storage.mv2 import digest


async def record_cycle(self, *, task_id, cycle, config, parent, candidates, skill_id, protocol, **kwargs):
    from opendde_harness.plugin.protein_design.core.search_history import normalize_search_candidate

    def normalize(value):
        raw = value.model_dump(mode="json") if hasattr(value, "model_dump") else value
        from opendde_harness.memory_engine.protea.observations import capture_candidate_evidence

        row = normalize_search_candidate(raw, objective_key=config.objective_key, minimize=config.minimize)
        row["biological_evidence"] = capture_candidate_evidence(raw)
        return row

    parent = normalize(parent) if parent else None
    rows = [parent] if parent else []
    rows += [normalize(c) for c in candidates]

    def persist():
        with self._archive_session() as store:
            return _persist_observations(store, task_id, cycle, config, parent, rows, protocol)

    receipts, observed = await asyncio.to_thread(persist)
    manifests = []
    for row in observed:
        if not row:
            raise ValueError("Recorded observation disappeared before case extraction")
        manifests.append(
            dict(
                candidate_id=row["candidate_id"],
                parent_id=row.get("parent_candidate_id"),
                role="input" if parent and row["candidate_id"] == parent["candidate_id"] else "evaluated",
                sequence=row.get("sequence"),
                structure_path=row.get("structure_path"),
                chain_roles=row.get("chain_roles", {}),
                evaluation=row.get("outcome", {}),
                source_observation_id=row["id"],
            )
        )
    manifest = dict(
        schema="protein-artifacts-v1",
        target=config.target,
        protocol=protocol,
        conditions=observed[0].get("conditions", {}) if observed else {},
        candidates=manifests,
    )
    call_id = f"record-cycle-{cycle}"
    event = [
        dict(
            role="assistant",
            content="Recorded protein-design cycle event.",
            tool_calls=[
                dict(
                    id=call_id,
                    type="function",
                    function=dict(
                        name="record_design_cycle",
                        arguments=json.dumps(dict(task_id=task_id, cycle=cycle, skill_id=skill_id)),
                    ),
                )
            ],
        ),
        dict(role="tool", tool_call_id=call_id, content=json.dumps(dict(protein_artifacts=manifest))),
    ]
    extraction = await self.extract_conversation(
        task_id,
        event,
        metadata=dict(
            target=config.target,
            protocol=protocol,
            memory_type="design_case",
            is_final=True,
            source_id=f"{task_id}:cycle:{cycle}",
        ),
    )
    if any(d.get("reason") == "case_output_incomplete" for d in extraction["diagnostics"]["case_decisions"]):
        # The native commit includes the request, model receipts, validation error and source IDs.
        # Repair runs independently against that immutable request.
        logging.getLogger(__name__).warning(
            "AgentCase pending repair for %s cycle %s, extraction receipt %s", task_id, cycle, extraction["id"]
        )
    return receipts


def _persist_observations(store, task_id, cycle, config, parent, rows, protocol):
    from .harness import evaluation_objective

    receipts = []
    pending = []
    for row in rows:
        if not row:
            continue
        score = row.get("objective")
        finite = _finite(score)
        ident = "observation-" + digest([task_id, row["candidate_id"]])[:24]
        existing = store.observation(ident)
        parent_id = row.get("parent_id")
        linked_parent = parent if parent and parent_id == parent.get("candidate_id") else None
        if parent_id and linked_parent is None:
            archived_parent = store.observation("observation-" + digest([task_id, parent_id])[:24])
            if archived_parent is not None:
                if (
                    archived_parent.get("task_id"),
                    archived_parent.get("target"),
                    archived_parent.get("protocol"),
                ) != (task_id, config.target, protocol):
                    raise ValueError("Parent observation scope mismatch")
                linked_parent = dict(
                    sequence=archived_parent.get("sequence"),
                    objective=(archived_parent.get("outcome") or {}).get("objective"),
                    structure_path=archived_parent.get("structure_path"),
                    biological_evidence=archived_parent.get("biological_evidence") or {},
                )
        parent_seq = linked_parent.get("sequence") if linked_parent else None
        # Root observations legitimately have no parent. New descendants must
        # carry a resolvable producer, never a guessed sequence or residue.
        is_root = not parent_id and (row is parent or (parent is None and cycle == 0))
        if existing is None and not is_root and not parent_id:
            raise ValueError("New child observation lacks parent_id")
        if existing is None and parent_id and (not isinstance(parent_seq, str) or not parent_seq):
            raise ValueError("New child observation lacks verified parent sequence: " + str(parent_id))
        child_seq = row.get("sequence")
        mutations = None
        if isinstance(parent_seq, str) and isinstance(child_seq, str) and len(parent_seq) == len(child_seq):
            mutations = [
                dict(position=i, **{"from": a, "to": b}) for i, a, b in sequence_changes(parent_seq, child_seq)
            ]
        case = dict(
            id=ident,
            case_kind="protein_design",
            candidate_id=row["candidate_id"],
            cycle=row.get("cycle"),
            task_id=task_id,
            target=config.target,
            protocol=protocol,
            evaluation=evaluation_objective(config),
            sequence=row.get("sequence"),
            parent_sequence=parent_seq,
            parent_candidate_id=parent_id,
            parent_structure_path=linked_parent.get("structure_path") if linked_parent else None,
            lineage_status="root" if is_root else "verified_parent" if parent_seq else "unavailable",
            position_semantics={
                "conditions.cdr_regions": "zero_based_chain_sequence_position",
                "conditions.fixed_residues": "zero_based_chain_sequence_position",
                "conditions.hotspots": "zero_based_target_chain_sequence_position",
                "action.mutations.position": "one_based_candidate_sequence_position",
                "structure_residue_ids": "file_author_numbering_not_sequence_position",
            },
            child_sequence=row.get("sequence"),
            outcome={
                "objective": score if finite else None,
                "scoring_status": "recorded" if finite else "unavailable",
                "direction": "lower" if config.minimize else "higher",
                "objective_key": config.objective_key,
                "parent_objective": linked_parent.get("objective")
                if linked_parent and _finite(linked_parent.get("objective"))
                else None,
                "gate_passed": row.get("gate_passed") if type(row.get("gate_passed")) is bool else None,
                "gate_reason": row.get("gate_reason"),
            },
            biological_evidence=row["biological_evidence"],
            parent_biological_evidence=linked_parent["biological_evidence"] if linked_parent else {},
            action={
                "kind": "design",
                "name": row.get("skill_id") or "unspecified",
                "mutations": mutations,
                "mutation_evidence": "actual_sequence_diff" if mutations is not None else "not_comparable",
            },
            description=f"Recorded predicted design result for {config.target}; no experimental binding validation",
            conditions={
                "design_type": config.design_type,
                "hotspots": config.hotspots,
                "fixed_residues": config.fixed_residues,
                "cdr_regions": getattr(config, "cdr_regions", {}),
            },
        )
        structure = row.get("structure_path")
        if structure and Path(structure).is_file():
            case["structure_path"] = structure
            case["chain_roles"] = {
                **{c: "target" for c in config.target_chain_ids},
                **{c: "binder" for c in config.binder_chains},
            }
        # Observation identity does not depend on when this candidate became a parent.
        if existing is not None:
            if (
                existing.get("sequence") != case["sequence"]
                or any(
                    (existing.get("outcome") or {}).get(k) != case["outcome"].get(k)
                    for k in ("objective", "scoring_status", "direction", "objective_key")
                )
                or any(
                    (existing.get("outcome") or {}).get(k) is not None
                    and case["outcome"].get(k) is not None
                    and existing["outcome"][k] != case["outcome"][k]
                    for k in ("parent_objective", "gate_passed", "gate_reason")
                )
                or (
                    existing.get("parent_sequence") is not None
                    and case["parent_sequence"] is not None
                    and existing["parent_sequence"] != case["parent_sequence"]
                )
                or existing.get("protocol") != protocol
                or existing.get("target") != config.target
            ):
                raise ValueError("Recorded candidate changed on retry")
            receipts.append({"id": case["id"]})
            continue
        pending.append(case)
    # Validate the complete batch before persisting any new observations.
    if pending:
        if hasattr(store, "record_observations"):
            receipts.extend(store.record_observations(pending))
        else:
            for case in pending:
                receipts.append(store.record_observation(case))
    # Raw evaluation observations remain evidence; only the unified extractor publishes AgentCases.
    observed = [store.observation(r["id"]) for r in receipts]
    return receipts, observed
