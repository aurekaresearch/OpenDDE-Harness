"""Biological chain-role extraction and target-binder interface verification."""

from __future__ import annotations

import hashlib
import json
import math

NAMESPACES = {"auth_asym_id", "label_asym_id"}


def _hash(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _digest(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _chains(value) -> list[str]:
    if isinstance(value, str):
        return [c for c in value.split(",") if c]
    return list(value) if isinstance(value, list) else []


def extract_chain_roles(item: dict, namespace: str = "auth_asym_id") -> tuple[dict[str, str] | None, str | None]:
    """Extract chain->role mapping ('target' | 'binder') from a role_manifest or chain_roles dict.

    Supports both full H34 role_manifest objects (with structure_sha256 / annotation_sha256 /
    auth_asym_id / label_asym_id) and simple {'A': 'target', 'B': 'binder'} mappings.
    """
    if not isinstance(item, dict):
        return None, "missing_role_item"
    direct = item.get("chain_roles")
    if isinstance(direct, dict) and direct:
        roles = {}
        for chain, role in direct.items():
            if not isinstance(chain, str) or not chain or role not in {"target", "binder"}:
                return None, "invalid_chain_role"
            roles[chain] = role
        return roles, None

    manifest = item.get("role_manifest") if "role_manifest" in item else item if "chains" in item else None
    if not isinstance(manifest, dict):
        return None, "missing_chain_roles"
    declared_ns = manifest.get("namespace", "auth_asym_id")
    if namespace not in NAMESPACES or declared_ns not in NAMESPACES:
        return None, "role_namespace_mismatch"
    if "annotation_sha256" in manifest and not _digest(manifest.get("annotation_sha256")):
        return None, "missing_role_annotation_source"
    digest = item.get("structure", {}).get("sha256") or item.get("sha256")
    if "structure_sha256" in manifest:
        if not _digest(manifest.get("structure_sha256")):
            return None, "role_structure_binding_mismatch"
        if digest and manifest["structure_sha256"] != digest:
            return None, "role_structure_binding_mismatch"
    if manifest.get("sequence_binding_verified") is False or (
        manifest.get("derived_structure") is True and manifest.get("sequence_binding_verified") is not True
    ):
        return None, "sequence_binding_unverified"
    chains = manifest.get("chains")
    if not isinstance(chains, dict) or not chains:
        return None, "missing_chain_roles"
    sequence_chain = manifest.get("sequence_chain")
    if sequence_chain is not None and (sequence_chain not in chains or chains[sequence_chain].get("role") != "binder"):
        return None, "invalid_sequence_chain_binding"
    names = {name: set() for name in NAMESPACES}
    roles = {}
    for key, chain in chains.items():
        if isinstance(chain, str):
            if chain not in {"target", "binder"} or not isinstance(key, str) or not key:
                return None, "invalid_chain_role"
            roles[key] = chain
            continue
        if not isinstance(chain, dict) or chain.get("role") not in {"target", "binder"}:
            return None, "invalid_chain_role"
        if "entity_id" in chain and not chain.get("entity_id"):
            return None, "invalid_chain_role"
        if declared_ns in chain and key != chain.get(declared_ns):
            return None, "role_namespace_mismatch"
        for name in NAMESPACES:
            if name in chain:
                value = chain.get(name)
                if not isinstance(value, str) or not value or value in names[name]:
                    return None, "ambiguous_chain_namespace"
                names[name].add(value)
        mapped_chain = chain.get(namespace, key if namespace == declared_ns else None)
        if not isinstance(mapped_chain, str) or not mapped_chain:
            return None, "ambiguous_chain_namespace"
        if chain["role"] != "binder" or sequence_chain is None or sequence_chain == key:
            roles[mapped_chain] = chain["role"]
    return roles, None


def verify_interface_assignments(
    query: dict,
    target: dict,
    assignments: list[dict],
    *,
    default_namespace: str = "auth_asym_id",
) -> tuple[dict | None, list[dict]]:
    """Verify Foldseek interface assignments against target/binder chain roles.

    Ensures both query and target interfaces span exactly two distinct chains
    ({'target', 'binder'}) and that the aligned chains preserve biological roles
    (target <-> target and binder <-> binder).
    """
    valid, rejected, seen = [], [], set()
    for assignment in assignments:
        identity = _hash(assignment)
        if identity in seen:
            continue
        seen.add(identity)
        reason = None
        namespace = assignment.get("chain_namespace", default_namespace)
        qr, qerror = extract_chain_roles(query, namespace)
        tr, terror = extract_chain_roles(target, namespace)
        qc, tc = _chains(assignment.get("query_chains")), _chains(assignment.get("target_chains"))
        if qerror or terror:
            reason = qerror or terror
        elif len(qc) != 2 or len(tc) != 2 or len(set(qc)) != 2 or len(set(tc)) != 2:
            reason = "interface_requires_two_distinct_chains"
        elif any(chain not in qr for chain in qc) or any(chain not in tr for chain in tc):
            reason = "unknown_chain"
        elif {qr[c] for c in qc} != {"target", "binder"} or {tr[c] for c in tc} != {"target", "binder"}:
            reason = "not_target_binder_interface"
        elif any(qr[first] != tr[second] for first, second in zip(qc, tc)):
            reason = "role_mismatch"
        elif not isinstance(assignment.get("assignment_id"), str) or not assignment["assignment_id"]:
            reason = "missing_assignment_id"
        for field in ("interfacelddt", "query_coverage", "target_coverage"):
            if not _number(assignment.get(field)) or not 0 <= assignment[field] <= 1:
                reason = reason or "invalid_interface_score_or_coverage"
        if reason:
            rejected.append({"assignment_id": assignment.get("assignment_id"), "reason": reason})
        else:
            valid.append(dict(assignment))
    if not valid:
        return None, rejected
    valid.sort(key=lambda x: (-x["interfacelddt"], _hash(x)))
    best = valid[0]
    return {
        "score": best["interfacelddt"],
        "metric": "interfacelddt",
        "assignment": best,
        "matches": valid,
        "role_verified": True,
        "valid_assignment_count": len(valid),
        "rejected_assignments": rejected,
    }, rejected
