"""Protein complex interface search through Foldseek."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from opendde_harness.memory_engine.protea.retrieval.chain_roles import verify_interface_assignments


def _which(executable: str) -> str | None:
    from .. import retrieval as protein

    return protein.shutil.which(executable)


def _run(args, **kwargs):
    from .. import retrieval as protein

    return protein.subprocess.run(args, **kwargs)


MAX_TARGETS = 10_000
MAX_STRUCTURE_BYTES = 100_000_000
MAX_TARGET_BYTES = 1_000_000_000


class FoldseekSearch:
    """Interface-only search. Never fall back to single-chain alignment.

    The score is interface lDDT, not binding affinity. All interface assignments and
    chain mappings are retained so the caller can check biological chain roles.
    """

    def __init__(
        self,
        executable: str = "foldseek",
        *,
        timeout: int = 120,
        threads: int = 2,
        evidence_store=None,
        index_dir: Path | None = None,
        cache_max_entries: int = 2,
        cache_max_bytes: int = 2 * 1024**3,
    ):
        if cache_max_entries < 1 or cache_max_bytes < 1:
            raise ValueError("Foldseek cache limits must be positive")
        self.cache_max_entries = cache_max_entries
        self.cache_max_bytes = cache_max_bytes
        self.executable = executable
        self.timeout = timeout
        self.threads = threads
        self.evidence_store = evidence_store
        self._checked_executable = None
        # shortcut: the persistent index measured neutral below ~500 structures (1.13s vs
        # 1.17s); kept for large structure sets where createdb dominates. DBs are content-keyed
        # and immutable, and the lock covers only the build, so searches run concurrently.
        self.index_dir = Path(index_dir) if index_dir else None

    def search(
        self,
        query: str,
        structures: dict[str, dict],
        *,
        query_roles: dict | None = None,
        chain_namespace: str = "auth_asym_id",
    ) -> list[tuple[str, float]]:
        return [
            (hit["id"], hit["score"])
            for hit in self.search_details(query, structures, query_roles=query_roles, chain_namespace=chain_namespace)
        ]

    def search_details(
        self,
        query: str,
        structures: dict[str, dict],
        *,
        query_roles: dict | None = None,
        chain_namespace: str = "auth_asym_id",
        resolve=None,
        index_dir: Path | None = None,
    ) -> list[dict]:
        """resolve/index_dir are per call so one shared instance can serve many scopes."""
        if len(structures) > MAX_TARGETS:
            raise ValueError("Foldseek target count exceeds input budget")
        executable = _which(self.executable)
        if executable is None:
            raise RuntimeError("Foldseek executable not found; install it or configure PROTEA_FOLDSEEK")
        query_path = Path(query).expanduser().resolve(strict=True)
        if not query_path.is_file() or query_path.suffix.lower() not in {".pdb", ".cif", ".mmcif"}:
            raise ValueError("Query must be a PDB/mmCIF file")
        if query_path.stat().st_size > MAX_STRUCTURE_BYTES:
            raise ValueError("Foldseek query exceeds input byte budget")
        if not structures:
            return []
        if self._checked_executable != executable:
            try:
                probe = _run(
                    [executable, "easy-interfacesearch", "-h"], capture_output=True, text=True, timeout=15, check=False
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Foldseek interface capability check timed out") from exc
            if probe.returncode or "easy-interfacesearch" not in (probe.stdout + probe.stderr):
                raise RuntimeError("Foldseek easy-interfacesearch is required; no single-chain fallback")
            self._checked_executable = executable

        with (
            tempfile.TemporaryDirectory(prefix="protea-foldseek-") as tmp,
            self._targets(structures, executable, resolve, index_dir) as targets,
        ):
            root = Path(tmp)
            output = root / "hits.tsv"
            try:
                result = _run(
                    [
                        executable,
                        "easy-interfacesearch",
                        str(query_path),
                        str(targets),
                        str(output),
                        str(root / "tmp"),
                        "--format-output",
                        "query,target,interfacelddt,qchains,tchains,complexassignid,complexqtmscore,complexttmscore,qcomplexcoverage,tcomplexcoverage",
                        "--threads",
                        str(self.threads),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"Foldseek exceeded {self.timeout} seconds") from exc
            if result.returncode:
                raise RuntimeError(f"Foldseek failed: {(result.stderr or result.stdout)[-2000:]}")
            # Some releases leave qchains/tchains empty in convertalis output.
            # The companion complex report retains the complete assignment.
            chain_reports = []
            report = Path(str(output) + "_report")
            if report.exists():
                for line in report.read_text().splitlines():
                    if not line.strip():
                        continue
                    columns = line.split("\t")
                    if len(columns) not in {9, 14}:
                        raise ValueError("Unsupported Foldseek complex report format")
                    chain_reports.append((columns[0], columns[1], columns[2], columns[3], columns[-1]))
            matches = {}
            for line in output.read_text().splitlines():
                if not line.strip():
                    continue
                fields = line.split("\t")
                if len(fields) != 10:
                    raise ValueError("Expected 10 Foldseek interface output columns")
                query_label, label, raw, qchains, tchains, assignment, qtm, ttm, qcov, tcov = fields
                if not qchains or not tchains:
                    candidates = [
                        row
                        for row in chain_reports
                        if row[4] == assignment
                        and query_label in {row[0] + "_" + c for c in row[2].split(",")}
                        and label in {row[1] + "_" + c for c in row[3].split(",")}
                    ]
                    if len(candidates) != 1:
                        raise ValueError("Missing or ambiguous Foldseek complex chain mapping")
                    query_label, label, qchains, tchains, assignment = candidates[0]
                # Interface extraction appends chain/dimer suffixes to the staged hash name.
                memory_id = label[:64]
                suffix = label[64:]
                if memory_id not in structures or (suffix and suffix[0] not in "._"):
                    raise ValueError(f"Unmapped Foldseek interface target: {label}")
                values = [float(x) for x in (raw, qtm, ttm, qcov, tcov)]
                if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
                    raise ValueError("Invalid Foldseek interface score or coverage")
                if not qchains or not tchains or not assignment:
                    raise ValueError("Foldseek interface result lacks chain mapping/assignment")
                detail = dict(
                    query=query_label,
                    target=label,
                    query_chains=qchains,
                    target_chains=tchains,
                    assignment_id=assignment,
                    interfacelddt=values[0],
                    query_tm=values[1],
                    target_tm=values[2],
                    query_coverage=values[3],
                    target_coverage=values[4],
                )
                key = (query_label, label, qchains, tchains, assignment)
                matches.setdefault(memory_id, {})[key] = detail
            hits = []
            for memory_id, assignments in matches.items():
                rows = sorted(
                    assignments.values(),
                    key=lambda r: (-r["interfacelddt"], r["query"], r["target"], r["assignment_id"]),
                )
                target_ref = structures[memory_id]
                has_target_roles = isinstance(target_ref, dict) and any(
                    k in target_ref for k in ("role_manifest", "chain_roles", "chains")
                )
                if query_roles is not None or has_target_roles:
                    query_item = (
                        query_roles
                        if isinstance(query_roles, dict)
                        and any(k in query_roles for k in ("role_manifest", "chain_roles", "chains"))
                        else {"chain_roles": query_roles}
                        if isinstance(query_roles, dict)
                        else {}
                    )
                    verified, rejected = verify_interface_assignments(
                        query_item,
                        target_ref if isinstance(target_ref, dict) else {},
                        rows,
                        default_namespace=chain_namespace,
                    )
                    if verified is None:
                        continue
                    hits.append(
                        dict(
                            id=memory_id,
                            score=verified["score"],
                            metric="interfacelddt",
                            method="foldseek:easy-interfacesearch",
                            matches=verified["matches"],
                            assignment=verified["assignment"],
                            rejected_assignments=rejected,
                            aggregation="best_role_verified_interface_assignment",
                            chain_roles_verified=True,
                        )
                    )
                else:
                    hits.append(
                        dict(
                            id=memory_id,
                            score=rows[0]["interfacelddt"],
                            metric="interfacelddt",
                            method="foldseek:easy-interfacesearch",
                            matches=rows,
                            aggregation="best_interface_assignment",
                            chain_roles_verified=False,
                        )
                    )
            return sorted(hits, key=lambda h: (-h["score"], h["id"]))

    def _write_targets(self, structures, directory, resolve=None):
        directory.mkdir(parents=True, exist_ok=True)
        if resolve is None and self.evidence_store is not None:
            resolve = self.evidence_store.get_structure_path
        total_bytes = 0
        for memory_id, ref in structures.items():
            if len(memory_id) != 64 or any(c not in "0123456789abcdef" for c in memory_id):
                raise ValueError("Structure memory ids must be SHA256 identifiers")
            if resolve is not None:
                source = resolve(memory_id, output_dir=directory / "resolved")
            else:
                source = Path(ref.get("path", ""))
                if not source.is_file():
                    raise ValueError(
                        f"Structure missing for memory {memory_id}; configure evidence_store for blob fallback"
                    )
            size = source.stat().st_size
            if size > MAX_STRUCTURE_BYTES:
                raise ValueError("Foldseek structure exceeds input byte budget")
            total_bytes += size
            if total_bytes > MAX_TARGET_BYTES:
                raise ValueError("Foldseek targets exceed input byte budget")
            with source.open("rb") as stream:
                data = stream.read(size + 1)
            if len(data) != size:
                raise ValueError("Structure size changed during search preparation")
            if hashlib.sha256(data).hexdigest() != ref["sha256"]:
                raise ValueError(f"Structure changed for memory {memory_id}; record a new observation")
            (directory / f"{memory_id}{source.suffix}").write_bytes(data)
        shutil.rmtree(directory / "resolved", ignore_errors=True)

    @contextmanager
    def _targets(self, structures, executable, resolve=None, index_dir=None):
        index_dir = Path(index_dir) if index_dir is not None else self.index_dir
        if index_dir is None:
            with tempfile.TemporaryDirectory(prefix="protea-targets-") as tmp:
                directory = Path(tmp)
                self._write_targets(structures, directory, resolve)
                yield directory
            return
        index_dir.mkdir(parents=True, exist_ok=True)
        version = _run([executable, "version"], capture_output=True, text=True, timeout=15, check=True).stdout.strip()
        signature = {
            "schema": 2,
            "executable": executable,
            "version": version,
            "structures": {
                k: {"sha256": v["sha256"], "media_type": v.get("media_type")} for k, v in sorted(structures.items())
            },
        }
        signature["binary_sha256"] = hashlib.sha256(Path(executable).read_bytes()).hexdigest()
        cache_key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        current = index_dir / cache_key
        with (index_dir / ".cache.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # All builders use the same metadata lock. Any remaining build dir
            # therefore belongs to an interrupted builder and can be reclaimed.
            for orphan in index_dir.glob(".build-*"):
                if orphan.is_dir() and not orphan.is_symlink():
                    shutil.rmtree(orphan)
            valid = False
            try:
                manifest = json.loads((current / "manifest.json").read_text())
                valid = (
                    manifest["signature"] == signature
                    and {"targets_db.dbtype", "targets_db.index"} <= set(manifest["files"])
                    and all(
                        Path(name).name == name
                        and name.startswith("targets_db")
                        and (current / name).is_file()
                        and hashlib.sha256((current / name).read_bytes()).hexdigest() == digest
                        for name, digest in manifest["files"].items()
                    )
                )
            except (OSError, ValueError, KeyError):
                pass
            if not valid:
                if current.exists():
                    raise ValueError("Corrupt immutable Foldseek index; quarantine it while workers are stopped")
                with tempfile.TemporaryDirectory(prefix=".build-", dir=index_dir) as tmp:
                    build = Path(tmp)
                    self._write_targets(structures, build / "structures", resolve)
                    result = _run(
                        [
                            executable,
                            "createdb",
                            str(build / "structures"),
                            str(build / "targets_db"),
                            "--threads",
                            str(self.threads),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=self.timeout,
                    )
                    if result.returncode:
                        raise RuntimeError(f"Foldseek createdb failed: {(result.stderr or result.stdout)[-2000:]}")
                    files = {
                        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in build.glob("targets_db*")
                        if f.is_file()
                    }
                    if "targets_db.dbtype" not in files or "targets_db.index" not in files:
                        raise RuntimeError("Foldseek createdb returned incomplete database")
                    shutil.rmtree(build / "structures")
                    (build / "manifest.json").write_text(
                        json.dumps({"signature": signature, "files": files}, sort_keys=True)
                    )
                    build.rename(current)
            reader = (current / ".readers").open("a")
            try:
                fcntl.flock(reader, fcntl.LOCK_SH)
                os.utime(current, None)
                self._prune_cache(index_dir)
            except BaseException:
                reader.close()
                raise
        try:
            yield current / "targets_db"
        finally:
            reader.close()
            # Prune again so the last reader also releases an oversized entry.
            with (index_dir / ".cache.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self._prune_cache(index_dir)

    def _prune_cache(self, index_dir):
        """Called under the metadata lock; never unlink an active reader's DB.

        Limits apply to retained, idle snapshots. Concurrent active readers may
        temporarily exceed them; releasing their leases triggers another pass.
        """
        snapshots = []
        for path in index_dir.iterdir():
            if (
                len(path.name) == 64
                and all(c in "0123456789abcdef" for c in path.name)
                and path.is_dir()
                and not path.is_symlink()
            ):
                size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
                snapshots.append((path.stat().st_mtime_ns, path, size))
        total = sum(item[2] for item in snapshots)
        count = len(snapshots)
        for _, path, size in sorted(snapshots):
            if count <= self.cache_max_entries and total <= self.cache_max_bytes:
                break
            with (path / ".readers").open("a") as reader:
                try:
                    fcntl.flock(reader, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                shutil.rmtree(path)
                total -= size
                count -= 1
