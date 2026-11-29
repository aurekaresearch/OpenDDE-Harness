"""Evidence validation utilities; no Dream worker, scheduling or replay execution."""

import copy

from opendde_harness.memory_engine.protea.observations import finite as number
from opendde_harness.memory_engine.protea.observations import observed_change, sequence_edits
from opendde_harness.memory_engine.protea.storage.serialization import canonical as encoded
from opendde_harness.memory_engine.protea.storage.serialization import (
    digest as sha256,  # noqa: F401 - public shared hash helper
)


def normalize_for_replay(tree):
    """Replace metric blobs by the recorded utility (idempotent). Applied before replay and verify."""
    tree = copy.deepcopy(tree)
    for obs, value in [(tree["initial_observation"], tree["initial_utility"])] + [
        (n["observation"], n["utility"]) for n in tree["nodes"]
    ]:
        if "metrics" in obs:
            obs["metrics"] = {"loss": value}
    return tree


def ask_validated(agent, phase, payload, contract, validate, attempts=3):
    """Correct validated, completed output only; provider failures never reissue."""
    request = copy.deepcopy(payload)
    for attempt in range(attempts):
        response = agent.ask(phase, request, contract)
        try:
            validate(response)
            return response
        except (ValueError, TypeError, KeyError) as exc:
            if attempt + 1 == attempts:
                raise ValueError(str(exc)) from exc
            request["correction"] = dict(validation_error=str(exc), previous_response=response)


def evidence_facts(trees):
    """Arithmetic and actual sequence diffs, independent of model-written mutation labels."""
    facts = {}
    for tree in trees:
        root_val = tree["initial_utility"]
        parents = {"root": dict(utility=root_val, observation=tree["initial_observation"])}
        for node in tree["nodes"]:
            parent = parents[node["parent_id"]]
            before = parent["observation"].get("sequence")
            after = node["observation"].get("sequence")
            edits = None
            if isinstance(before, str) and isinstance(after, str) and len(before) == len(after):
                edits = sequence_edits(before, after)
            delta = (
                node["utility"] - parent["utility"] if number(node["utility"]) and number(parent["utility"]) else None
            )
            root_delta = node["utility"] - root_val if number(node["utility"]) and number(root_val) else None
            vs_parent = (
                "unavailable"
                if delta is None
                else "equal"
                if delta == 0
                else "better"
                if (delta < 0) == (tree["direction"] == "lower")
                else "worse"
            )
            vs_root = (
                "unavailable"
                if root_delta is None
                else "equal"
                if root_delta == 0
                else "better"
                if (root_delta < 0) == (tree["direction"] == "lower")
                else "worse"
            )
            gate = node["observation"].get("gate_passed")
            gate_verdict = "passed" if gate is True else "not_passed" if gate is False else "not_evaluated"
            edit_isolation = (
                "unavailable"
                if edits is None
                else "no_sequence_edit"
                if not edits
                else "isolated_single_edit"
                if len(edits) == 1
                else "joint_edits_only"
            )
            facts[tree["id"] + ":" + node["id"]] = dict(
                target=tree.get("target"),
                parent_id=node["parent_id"],
                parent_value=parent["utility"],
                child_value=node["utility"],
                child_minus_parent=delta,
                direction=tree["direction"],
                observed_change=observed_change(delta, tree["direction"]),
                comparison_vs_parent=vs_parent,
                comparison_vs_root=vs_root,
                gate_verdict=gate_verdict,
                edit_isolation=edit_isolation,
                edits_1based=edits,
                position_semantics={"edits_1based": "one_based_candidate_sequence_position"},
                edit_count=len(edits) if edits is not None else None,
                status=node["status"],
                gate_passed=gate,
                gate_reason=node["observation"].get("gate_reason"),
                interpretation="joint_edit_observation_not_single_site_causality"
                if edits and len(edits) > 1
                else "observation_not_causal_proof",
            )
            parents[node["id"]] = node
    return facts


SKILL_FIELDS = {"id", "title", "when_to_use", "steps", "evidence_ids", "counterexamples", "limitations"}


def validate_skills(skills, allowed_refs):
    if not isinstance(skills, list) or len(skills) > 12:
        raise ValueError("At most 12 Skills per set")
    if len(encoded(skills).encode()) > 6000:
        raise ValueError("Skill set exceeds 6000 byte delivery contract")
    seen = set()
    for skill in skills:
        if not isinstance(skill, dict) or set(skill) != SKILL_FIELDS:
            raise ValueError("Invalid Skill fields")
        for name in ("id", "title", "when_to_use", "limitations"):
            if not isinstance(skill[name], str) or not skill[name].strip():
                raise ValueError("Empty Skill field")
        if skill["id"] in seen:
            raise ValueError("Duplicate Skill identity")
        seen.add(skill["id"])
        for name in ("steps", "evidence_ids", "counterexamples"):
            if not isinstance(skill[name], list) or any(not isinstance(x, str) for x in skill[name]):
                raise ValueError("Invalid Skill list")
        if not skill["steps"] or not skill["evidence_ids"] or not set(skill["evidence_ids"]) <= allowed_refs:
            raise ValueError(
                "Missing steps or unknown source evidence: " + str(set(skill["evidence_ids"]) - allowed_refs)
            )
    return skills
