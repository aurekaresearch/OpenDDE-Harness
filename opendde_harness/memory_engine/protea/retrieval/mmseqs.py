"""Protein sequence search through a pinned MMseqs2 binary."""

from __future__ import annotations

import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from opendde_harness.memory_engine.protea.storage.serialization import sequence_text


def _which(executable: str) -> str | None:
    from .. import retrieval as protein

    return protein.shutil.which(executable)


def _run(args, **kwargs):
    from .. import retrieval as protein

    return protein.subprocess.run(args, **kwargs)


MAX_TARGETS = 10_000
MAX_SEQUENCE_BYTES = 10_000_000


class MMseqsSearch:
    """Protein sequence search through a pinned MMseqs2 binary.

    The score is an alignment score in bits, not binding affinity or confidence.
    There is no k-mer/vector fallback: if the binary is missing the caller gets an
    explicit error instead of a silently different retrieval method.
    """

    FIELDS = ("target", "fident", "qcov", "tcov", "alnlen", "evalue", "bits")

    def __init__(
        self,
        executable: str = "mmseqs",
        *,
        timeout: int = 120,
        threads: int = 2,
        sensitivity: float = 7.5,
    ):
        self.executable = executable
        self.timeout = timeout
        self.threads = threads
        self.sensitivity = sensitivity
        # shortcut: the persistent index measured neutral below ~500 sequences
        # (1.74s vs 1.77s) and its flock serializes concurrent searches, so drop it
        # if a campaign stays small; kept for large target sets where rebuilds dominate.
        self._checked_executable = None

    def version(self) -> str:
        executable = _which(self.executable)
        if executable is None:
            raise RuntimeError("MMseqs2 executable not found; install it or configure PROTEA_MMSEQS")
        probe = _run(
            [executable, "version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        text = (probe.stdout + probe.stderr).strip()
        if probe.returncode or not text:
            raise RuntimeError("MMseqs2 version probe failed")
        return text

    def search(self, query_sequence: str, sequences: dict[str, str]) -> list[tuple[str, float]]:
        return [(hit["id"], hit["score"]) for hit in self.search_details(query_sequence, sequences)]

    def search_details(
        self,
        query_sequence: str,
        sequences: dict[str, str],
    ) -> list[dict]:
        if len(sequences) > MAX_TARGETS:
            raise ValueError("MMseqs target count exceeds input budget")
        if not isinstance(query_sequence, str) or any(not isinstance(v, str) for v in sequences.values()):
            raise ValueError("Sequences must be strings")
        total = len(query_sequence.encode())
        for value in sequences.values():
            total += len(value.encode())
            if total > MAX_SEQUENCE_BYTES:
                raise ValueError("MMseqs sequences exceed input byte budget")
        if not sequences:
            return []
        executable = _which(self.executable)
        if executable is None:
            raise RuntimeError("MMseqs2 executable not found; install it or configure PROTEA_MMSEQS")
        query_sequence = sequence_text(query_sequence)
        normalized = {}
        for key, value in sequences.items():
            if not isinstance(key, str) or not key:
                raise ValueError("Sequence target ids must be non-empty strings")
            normalized[key] = sequence_text(value)
        sequences = normalized
        if self._checked_executable != executable:
            try:
                probe = _run(
                    [executable, "version"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("MMseqs2 version probe timed out") from exc
            if probe.returncode or not (probe.stdout + probe.stderr).strip():
                raise RuntimeError("MMseqs2 version probe failed")
            self._checked_executable = executable
        with (
            tempfile.TemporaryDirectory(prefix="protea-mmseqs-") as tmp,
            self._targets(sequences) as targets,
        ):
            root = Path(tmp)
            query = root / "query.fasta"
            output = root / "hits.tsv"
            query.write_text(">query\n" + query_sequence + "\n")
            try:
                result = _run(
                    [
                        executable,
                        "easy-search",
                        str(query),
                        str(targets),
                        str(output),
                        str(root / "tmp"),
                        "--format-output",
                        ",".join(self.FIELDS),
                        "-s",
                        str(self.sensitivity),
                        "--threads",
                        str(self.threads),
                        "-v",
                        "1",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("MMseqs2 easy-search timed out") from exc
            if result.returncode or not output.is_file():
                raise RuntimeError(f"MMseqs2 easy-search failed with exit {result.returncode}")
            hits = []
            for line in output.read_text().splitlines():
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) != len(self.FIELDS):
                    raise RuntimeError("MMseqs2 returned an unexpected column count")
                target, fident, qcov, tcov, alnlen, evalue, bits = parts
                if target not in sequences:
                    # Never surface a hit the caller did not supply as a candidate.
                    continue
                hits.append(
                    {
                        "id": target,
                        "score": float(bits),
                        "metric": "sequence_bits",
                        "fident": float(fident),
                        "qcov": float(qcov),
                        "tcov": float(tcov),
                        "alnlen": int(alnlen),
                        "evalue": float(evalue),
                        "bits": float(bits),
                    }
                )
            hits.sort(key=lambda hit: (-hit["score"], -hit["fident"], hit["id"]))
            return hits

    @contextmanager
    def _targets(self, sequences: dict[str, str]):
        # shortcut: no persistent index; createdb on a temp FASTA measured inside noise
        # (1.74s vs 1.77s), and a shared index serialized concurrent searches.
        fasta = "".join(">" + key + "\n" + sequences[key] + "\n" for key in sorted(sequences))
        with tempfile.TemporaryDirectory(prefix="protea-mmseqs-targets-") as tmp:
            targets = Path(tmp) / "targets.fasta"
            targets.write_text(fasta)
            yield targets
