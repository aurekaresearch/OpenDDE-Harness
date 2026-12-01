"""Deterministic context reduction, not a replacement for agent selection."""

from __future__ import annotations

import math
from collections import deque

from opendde_harness.plugin.protein_design.core.contracts import Candidate


def shortlist_candidates(
    candidates: list[Candidate],
    *,
    top_k: int,
    minimize: bool,
    design_type: str = "antibody",
    shortlist_limit: int | None = None,
) -> list[Candidate]:
    """Round-robin metric leaders, preferring distinct sequences before filling.

    No weighted score is computed. Missing measurements do not become zero.
    A sparse-evidence queue preserves candidates that lack finite primary metrics.
    Default limit leaves headroom above top_k (at least max(80, min(2 * top_k, top_k + 80)))
    so the agent can reject weak interfaces rather than ranking an already-saturated list.
    """
    if not candidates:
        raise ValueError("PostFilter requires at least one candidate")
    if len({item.candidate_id for item in candidates}) != len(candidates):
        raise ValueError("PostFilter candidate IDs must be unique")
    if top_k < 1:
        raise ValueError("PostFilter top_k must be positive")
    ordered = sorted(candidates, key=lambda item: item.candidate_id)
    default_limit = max(80, min(top_k * 2, top_k + 80))
    limit = max(top_k, shortlist_limit) if shortlist_limit is not None else default_limit
    if len(ordered) <= limit:
        return ordered

    primary_metrics = [
        ("iptm", False),
        ("ipsae", False),
        ("plddt", False),
        ("ptm", False),
        ("binder_rmsd", True),
        ("loglikelihood", False),
        ("objective", minimize),
    ]
    secondary_metrics: list[tuple[str, bool]] = []
    if design_type != "minibinder":
        secondary_metrics.extend([("cdr_contact_fraction", False), ("framework_contact_fraction", True)])

    def _finite_metric(item: Candidate, name: str) -> float | None:
        value = item.objective if name == "objective" else item.metrics.get(name)
        if value is not None and not isinstance(value, bool) and math.isfinite(float(value)):
            return float(value)
        return None

    def _is_collapsed(item: Candidate) -> bool:
        iptm = _finite_metric(item, "iptm")
        ipsae = _finite_metric(item, "ipsae")
        return (iptm is not None and iptm < 0.5) or (ipsae is not None and ipsae < 0.2)

    pool_tiers = (
        [item for item in ordered if not _is_collapsed(item)],
        [item for item in ordered if _is_collapsed(item)],
    )
    selected: list[Candidate] = []
    seen: set[str] = set()
    for tier in pool_tiers:
        if not tier or len(selected) >= limit:
            continue
        queues = []
        for name, lower in primary_metrics + secondary_metrics:
            finite = [(item, val) for item in tier if (val := _finite_metric(item, name)) is not None]
            queues.append(
                [
                    item
                    for item, _ in sorted(
                        finite, key=lambda pair: (pair[1] if lower else -pair[1], pair[0].candidate_id)
                    )
                ]
            )
        sparse = [item for item in tier if all(_finite_metric(item, name) is None for name, _ in primary_metrics)]
        if sparse:
            queues.append(sparse)
        for prefer_diversity in (True, False):
            pending = [deque(queue) for queue in queues]
            while any(pending) and len(selected) < limit:
                for queue in pending:
                    while queue:
                        item = queue.popleft()
                        if item.candidate_id in seen:
                            continue
                        if prefer_diversity and any(
                            _similar_sequence(item.sequence, other.sequence) for other in selected
                        ):
                            continue
                        selected.append(item)
                        seen.add(item.candidate_id)
                        break
                    if len(selected) == limit:
                        break
    if len(selected) < limit:
        for item in ordered:
            if item.candidate_id not in seen:
                selected.append(item)
                seen.add(item.candidate_id)
                if len(selected) == limit:
                    break
    return selected


def _similar_sequence(left: str, right: str) -> bool:
    """Cheap, explicit shortlist heuristic; not an alignment or affinity model."""
    if not left or not right:
        return False
    return sum(a == b for a, b in zip(left, right)) / max(len(left), len(right)) >= 0.9


def shortlist_audit(candidates: list[Candidate], shortlist: list[Candidate]) -> dict:
    return {
        "method": "metric_round_robin_sequence_diversity",
        "eligible_count": len(candidates),
        "candidate_ids": [item.candidate_id for item in shortlist],
        "sequence_identity_threshold": 0.9,
        "description": "Metric leaders and ID-ordered coverage; prefer sequence diversity, then fill. "
        "Missing metrics remain unknown. Shortlist order is not a final ranking.",
    }
