"""Local MV2 memory with separate user/agent namespaces and biological tools."""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
import tempfile
import threading
from functools import wraps
from pathlib import Path

from .memory.text_embeddings import TextEmbeddings
from .observations import validate_case_evaluation
from .storage.blobs import BlobStore, fsync_directory
from .storage.mv2 import MV2Archive, digest, safe_id
from .storage.serialization import canonical
from .utils.constants import PROTEIN_ARTIFACT_MAX_BYTES

# Module-level constant
PROTEIN_ARTIFACT_SIZE_LIMIT = PROTEIN_ARTIFACT_MAX_BYTES


def _serialized(lock_name):
    def decorate(method):
        @wraps(method)
        def wrapped(self, *args, **kwargs):
            with getattr(self, lock_name):
                return method(self, *args, **kwargs)

        return wrapped

    return decorate


def _resolve_tool(env_var: str, name: str) -> str:
    if configured := os.environ.get(env_var):
        return configured
    from .retrieval.binaries import bin_cache_dir

    for candidate in (
        Path(__file__).resolve().parent / "_bin" / name,
        Path(sys.executable).parent / name,
        bin_cache_dir() / name,
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return name


class ProteaMemory:
    def __init__(
        self,
        root_path,
        *,
        owner_type="agent",
        owner_id="default",
        embedder=None,
        archive=None,
        artifact_roots=None,
    ):
        self.write_lock = threading.RLock()
        self.view_lock = threading.RLock()
        self.root = Path(root_path).expanduser().resolve()
        self.owner_type, self.owner_id = MV2Archive.scope(owner_type, owner_id)
        self._owns_archive = archive is None
        self.embedder = embedder or (archive.embedder if archive else TextEmbeddings())
        self.archive = archive or MV2Archive(self.root, embedder=self.embedder)
        self.artifact_roots = tuple(Path(p).expanduser().resolve() for p in (artifact_roots or [self.root]))
        # root_path remains the archive directory. The service uses memory/archive;
        # direct callers with a flat archive keep blobs and views beneath that root.
        self.storage_root = self.root.parent if self.root.name == "archive" else self.root
        self.blobs = BlobStore(self.storage_root / "blobs")
        self.foldseek_bin = _resolve_tool("PROTEA_FOLDSEEK", "foldseek")
        self.mmseqs_bin = _resolve_tool("PROTEA_MMSEQS", "mmseqs")

    @property
    def namespace(self):
        return dict(owner_type=self.owner_type, owner_id=self.owner_id)

    def _path(self, path):
        path = Path(path).expanduser().resolve(strict=True)
        if not any(path.is_relative_to(p) for p in self.artifact_roots):
            raise ValueError("Artifact is outside the configured read roots")
        if not path.is_file():
            raise ValueError("Artifact must be a file")
        if path.suffix.lower() not in {".cif", ".mmcif", ".pdb", ".fa", ".fasta", ".a3m", ".npy", ".npz"}:
            raise ValueError("Only explicit protein/numeric artifact formats may be read from disk")
        if path.stat().st_size > PROTEIN_ARTIFACT_SIZE_LIMIT:
            raise ValueError(f"Artifact exceeds {PROTEIN_ARTIFACT_SIZE_LIMIT} limit")
        return path

    def _pack(self, case):
        record = json.loads(canonical(case))
        validate_case_evaluation(record)
        if "namespace" in record and record["namespace"] != self.namespace:
            raise ValueError("Cannot write into another owner namespace")
        record["namespace"] = self.namespace
        if "_artifacts" in record:
            raise ValueError("_artifacts is reserved for verified blob references")
        artifacts = {}
        paths = {}
        if record.get("structure_path"):
            paths[record["structure_path"]] = "designed_complex"
        for ref in record.get("artifact_refs", []):
            source = ref.get("locator") or ref.get("path")
            if source:
                paths.setdefault(source, ref.get("role") or "artifact")
        for source, role in paths.items():
            path = self._path(source)
            with path.open("rb") as stream:
                raw = stream.read(PROTEIN_ARTIFACT_SIZE_LIMIT + 1)
            if len(raw) > PROTEIN_ARTIFACT_SIZE_LIMIT:
                raise ValueError("Artifact exceeds size limit")
            artifacts[source] = self.blobs.put(raw, suffix=path.suffix, role=role)
        if artifacts:
            record["_artifacts"] = artifacts
        return record

    def _render_markdown(self, record):
        markdown = (
            record.get("markdown")
            or record.get("content")
            or (
                "```json\n"
                + json.dumps({k: v for k, v in record.items() if k != "_artifacts"}, ensure_ascii=False, indent=2)
                + "\n```\n"
            )
        )
        if not isinstance(markdown, str):
            markdown = canonical(markdown)
        return markdown

    @_serialized("write_lock")
    def _put(self, kind, record):
        return self._put_batch(kind, [record])[0]

    @_serialized("write_lock")
    def _put_batch(self, kind, records):
        entries = []
        idents = []
        for record in records:
            ident = safe_id(record["id"])
            idents.append(ident)
            entries.append(
                dict(
                    owner_type=self.owner_type,
                    owner_id=self.owner_id,
                    kind=kind,
                    ident=ident,
                    record=record,
                    text="",
                )
            )
        self.archive.put_batch(entries)
        for ident, record in zip(idents, records, strict=True):
            self.archive.project_markdown(self.owner_type, self.owner_id, kind, ident, self._render_markdown(record))
        return idents

    def _prepare_observation(self, observation):
        record = self._pack(observation)
        record["schema"] = "design-observation-v1"
        record["id"] = observation.get("id") or "observation-" + digest(record)[:24]

        # Enforce size limit on total record (not just artifacts)
        record_size = len(canonical(record).encode("utf-8"))
        if record_size > PROTEIN_ARTIFACT_SIZE_LIMIT:
            raise ValueError(f"Observation record size {record_size} exceeds limit {PROTEIN_ARTIFACT_SIZE_LIMIT}")
        return record

    def record_observation(self, observation):
        return self._put("observation", self._prepare_observation(observation))

    def record_observations(self, observations):
        records = [self._prepare_observation(observation) for observation in observations]
        if not records:
            return []
        return self._put_batch("observation", records)

    def _materialize(self, record, source):
        asset = record.get("_artifacts", {}).get(source)
        if not asset:
            raise ValueError("No archived bytes for artifact")
        return self.blobs.resolve(asset)

    @_serialized("view_lock")
    def rebuild_structure_view(self):
        """Rebuild this owner's browsing CSV; all referenced structures must verify."""
        folder = self.storage_root / "views"
        if (self.owner_type, self.owner_id) != ("agent", "default"):
            folder = folder / self.owner_type / self.owner_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "structures.csv"
        fields = [
            "case_id",
            "candidate_id",
            "target",
            "cycle",
            "loss",
            "gate_passed",
            "objective",
            "objective_key",
            "role",
            "sha256",
            "size",
            "structure_path",
        ]
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=".structures-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for record in self.observations():
                    for source, ref in record.get("_artifacts", {}).items():
                        if ref.get("suffix") not in {".cif", ".pdb"}:
                            continue
                        blob = self._materialize(record, source)
                        outcome = record.get("outcome") or {}
                        writer.writerow(
                            dict(
                                case_id=record["id"],
                                candidate_id=record.get("candidate_id"),
                                target=record.get("target"),
                                cycle=record.get("cycle"),
                                loss=record.get(
                                    "loss", outcome.get("objective") if outcome.get("objective_key") == "loss" else None
                                ),
                                gate_passed=record.get("gate_passed", outcome.get("gate_passed")),
                                objective=outcome.get("objective"),
                                objective_key=outcome.get("objective_key"),
                                role=ref["role"],
                                sha256=ref["sha256"],
                                size=ref["size"],
                                structure_path=str(blob),
                            )
                        )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, path)
            fsync_directory(folder)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return path

    def close(self):
        try:
            if self._owns_archive:
                self.archive.close()
        except Exception:  # noqa: BLE001 - closing must not raise, but never fail silently
            logging.getLogger(__name__).warning(
                "Archive close failed; the writer lease may still be held", exc_info=True
            )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def observation(self, ident):
        return self.archive.get(self.owner_type, self.owner_id, "observation", ident)

    def observations(self):
        return self.archive.records(self.owner_type, self.owner_id, "observation")

    def stats(self):
        return {
            **self.archive.stats(),
            "namespace": self.namespace,
            "observation_count": self.archive.count(self.owner_type, self.owner_id, "observation"),
        }
