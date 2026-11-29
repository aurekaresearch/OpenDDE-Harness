"""Exact case filters evaluated before any retrieval lane is ranked."""

from __future__ import annotations

import jsonschema

from ..observations import finite, observed_change

_TEXT = {"type": "string", "minLength": 1, "maxLength": 16000}
FILTER_SCHEMA = {
    "type": "object",
    "properties": {
        "parent_id": _TEXT,
        "candidate_id": _TEXT,
        "gate_passed": {"type": "boolean"},
        "outcome": {"type": "string", "enum": ["improved", "equal", "worsened", "unavailable"]},
    },
    "required": [],
    "additionalProperties": False,
}


def _validate_filter(value):
    try:
        jsonschema.validate(value, FILTER_SCHEMA)
    except jsonschema.ValidationError as exc:
        raise ValueError(
            f"Invalid query field {'.'.join(map(str, exc.absolute_path)) or 'arguments'}: {exc.validator}"
        ) from None


def conditions_match(recorded, query):
    """Scope match on the keys the caller supplied; unrecorded keys are not equality."""
    if query is None:
        return True
    if not isinstance(recorded, dict) or not isinstance(query, dict):
        return False
    return all(recorded.get(key) == value for key, value in query.items())


def matching_candidates(row, filters):
    candidates = row.get("data", {}).get("protein", {}).get("candidates", [])
    by_id = {c["candidate_id"]: c for c in candidates}
    matched = []
    for candidate in candidates:
        evaluation = candidate.get("evaluation", {})
        if any(
            filters.get(key) is not None and candidate.get(key) != filters[key] for key in ("parent_id", "candidate_id")
        ):
            continue
        if "gate_passed" in filters and evaluation.get("gate_passed") is not filters["gate_passed"]:
            continue
        if "outcome" in filters:
            parent = by_id.get(candidate.get("parent_id"), {}).get("evaluation", {})
            parent_value = evaluation.get("parent_objective", parent.get("objective"))
            value = evaluation.get("objective")
            direction = evaluation.get("direction")
            outcome = (
                observed_change(value - parent_value, direction)
                if finite(value) and finite(parent_value) and isinstance(direction, str)
                else "unavailable"
            )
            if outcome != filters["outcome"]:
                continue
        matched.append(candidate["candidate_id"])
    return matched


def accepts(row, filters):
    return not filters or bool(matching_candidates(row, filters))


def validate_filters(filters):
    if filters is not None:
        _validate_filter(filters)
