"""Case membership comes from native Foldseek easy-interfacecluster output only.

Full archived complexes are passed unchanged. No hand-cropped interface, text or
sequence fallback, or custom complete-link algorithm is used.
"""

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..retrieval.structure_io import read_protein_structure
from ..storage.mv2 import digest
from ..storage.serialization import canonical

# Content-addressed blobs are immutable, so verified chain inventories can be cached per sha256.
_CHAIN_ID_CACHE: dict[str, frozenset[str]] = {}


def _foldseek_threads() -> int:
    raw = os.environ.get("PROTEA_FOLDSEEK_THREADS")
    if raw is not None:
        try:
            value = int(raw)
            if 1 <= value <= 64:
                return value
        except ValueError:
            pass
    return min(8, max(2, os.cpu_count() or 2))


def parse_clusters(text, inputs):
    """Parse native representative/member interface IDs; unknown outputs fail closed."""
    groups, assigned = {}, {}

    def decode(token):
        prefix, separator, suffix = token.partition("_")
        if not separator or prefix not in inputs:
            raise ValueError("Unknown native interface ID: " + token)
        chains = suffix.split("_")
        roles = inputs[prefix]["chain_roles"]
        if len(chains) != 2 or set(chains) != set(roles):
            raise ValueError("Unexpected native interface chain assignment: " + token)
        return prefix

    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 2:
            raise ValueError("Malformed native interface cluster TSV")
        representative, member = fields
        decode(representative)
        decode(member)
        if member in assigned and assigned[member] != representative:
            raise ValueError("Native interface assigned to multiple clusters")
        assigned[member] = representative
        groups.setdefault(representative, set()).add(member)
    result = []
    for representative, members in sorted(groups.items()):
        if representative not in members:
            raise ValueError("Native cluster lacks representative self membership")
        ids = sorted({i for token in members for i in inputs[decode(token)]["member_ids"]})
        result.append(
            dict(representative_interface_id=representative, member_interface_ids=sorted(members), case_ids=ids)
        )
    return result


def cluster_records(memory, member_ids, *, interface_min=0.5, timeout=300):
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 1 <= timeout <= 3600:
        raise ValueError("timeout must be a finite number between 1 and 3600 seconds")
    if (
        not isinstance(member_ids, list)
        or not member_ids
        or any(not isinstance(i, str) for i in member_ids)
        or len(set(member_ids)) != len(member_ids)
    ):
        raise ValueError("Unique nonempty candidate projection IDs required")
    if type(interface_min) not in (int, float) or not math.isfinite(interface_min) or not 0 < interface_min <= 1:
        raise ValueError("interface_min must be in (0, 1]")
    rows = [memory.get_candidate(i) for i in sorted(member_ids)]
    if any(r is None or r.get("case_kind") != "protein_design" for r in rows):
        raise ValueError("Only protein_design candidate projections can enter interface clustering")
    scope = {(r.get("target"), r.get("protocol"), canonical(r.get("conditions", {}))) for r in rows}
    if len(scope) != 1 or not all(next(iter(scope))[:2]):
        raise ValueError("One explicit target/protocol and matching conditions required")
    executable = shutil.which(memory.foldseek_bin)
    if executable is None:
        raise RuntimeError("Native Foldseek executable unavailable; no fallback")
    version = subprocess.run(
        [executable, "version"], capture_output=True, text=True, check=True, timeout=15
    ).stdout.strip()
    root = memory.storage_root / "analyses" / "interface-clustering"
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    folder = run / "input"
    folder.mkdir()
    try:
        receipt = _cluster_run(memory, rows, executable, version, interface_min, timeout, run, folder)
    except Exception as exc:
        receipt_path = run / "receipt.json"
        if not receipt_path.exists():
            receipt_path.write_text(
                json.dumps(dict(status="failed", error_type=type(exc).__name__, error=str(exc)), indent=2)
            )
        raise
    # Keep provenance and native membership output; discard only rebuildable bytes.
    keep = {"receipt.json", "stdout.log", "stderr.log", "clusters_cluster.tsv"}
    for path in run.iterdir():
        if path.name not in keep:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    return receipt


def _cluster_run(memory, rows, executable, version, interface_min, timeout, run, folder):
    inputs = {}
    excluded = []
    for row in rows:
        path = row.get("structure_path")
        roles = row.get("chain_roles") or {}
        if not path:
            excluded.append(dict(case_id=row["id"], reason="no_archived_structure"))
            continue
        # This adapter currently maps dimer observations unambiguously. Never treat
        # one of several possible interfaces in a larger complex as the whole case.
        binder = [c for c, v in roles.items() if v == "binder"]
        target = [c for c, v in roles.items() if v in {"target"}]
        if len(roles) != 2 or len(binder) != 1 or len(target) != 1 or any("_" in c for c in roles):
            raise ValueError(
                "Current native case adapter requires explicit two-chain binder/target roles without underscores"
            )
        asset = row.get("_artifacts", {}).get(path)
        if not asset:
            raise ValueError("Structure must have verified archived bytes")
        source = memory._materialize(row, path)
        sha = asset["sha256"]
        available = _CHAIN_ID_CACHE.get(sha)
        if available is None:
            available = frozenset(read_protein_structure(source).chain_id.tolist())
            _CHAIN_ID_CACHE[sha] = available
        if available != set(roles):
            raise ValueError("Full complex chain inventory differs from explicit binder/target roles")
        key = "s" + digest(dict(sha256=sha, roles=roles))
        if key not in inputs:
            dest = folder / (key + asset["suffix"])
            shutil.copyfile(source, dest)
            inputs[key] = dict(sha256=sha, chain_roles=roles, member_ids=[], filename=dest.name)
        inputs[key]["member_ids"].append(row["id"])
    if not inputs:
        raise ValueError("No archived complexes available for interface clustering")
    # Use native set-cover and native interface extraction. Pin relevant defaults
    # instead of allowing a binary upgrade to silently alter membership criteria.
    threads = _foldseek_threads()
    parameters = {
        "interface_lddt_threshold": interface_min,
        "multimer_tm_threshold": 0.4,
        "chain_tm_threshold": 0.0,
        "coverage": 0.0,
        "cov_mode": 0,
        "cluster_mode": 0,
        "distance_threshold": 10.0,
        "min_interface_residues_perchain": 4,
        "threads": threads,
    }
    command = [
        executable,
        "easy-interfacecluster",
        str(folder),
        str(run / "clusters"),
        str(run / "tmp"),
        "--interface-lddt-threshold",
        str(interface_min),
        "--multimer-tm-threshold",
        "0.4",
        "--chain-tm-threshold",
        "0",
        "-c",
        "0",
        "--cov-mode",
        "0",
        "--cluster-mode",
        "0",
        "--distance-threshold",
        "10",
        "--min-interface-residues-perchain",
        "4",
        "--threads",
        str(threads),
    ]
    receipt = dict(
        method="foldseek-easy-interfacecluster-v1",
        foldseek_version=version,
        binary_sha256=hashlib.sha256(Path(executable).read_bytes()).hexdigest(),
        parameters=parameters,
        inputs=inputs,
        source_record_hashes={r["id"]: digest(r) for r in rows},
        command=command,
        excluded=excluded,
        status="started",
    )
    receipt_path = run / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2))
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        (run / "stdout.log").write_text(result.stdout)
        (run / "stderr.log").write_text(result.stderr)
        if result.returncode:
            raise RuntimeError(f"Native interface clustering failed ({result.returncode}); see {run}")
        output = (run / "clusters_cluster.tsv").read_text()
        groups = parse_clusters(output, inputs)
        represented = {i for g in groups for i in g["case_ids"]}
        excluded += [
            dict(case_id=r["id"], reason="no_native_interface_cluster_assignment")
            for r in rows
            if r["id"] not in represented and not any(e["case_id"] == r["id"] for e in excluded)
        ]
        receipt.update(
            status="completed",
            groups=groups,
            cluster_tsv=output,
            cluster_tsv_sha256=hashlib.sha256(output.encode()).hexdigest(),
        )
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        receipt_path.write_text(json.dumps(receipt, indent=2))
        raise
    receipt_path.write_text(json.dumps(receipt, indent=2))
    return receipt
