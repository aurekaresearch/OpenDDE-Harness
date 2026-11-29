"""Ephemeral biological candidate projections for canonical AgentCases.

No persistence or compatibility case format lives here. Hits map back to their
canonical source Case in memory.unified_cases.
"""

from ..storage.mv2 import digest


def structure_refs(record):
    refs = list(record.get("artifact_refs", []))
    if record.get("structure_path"):
        refs.insert(0, dict(kind="structure", locator=record["structure_path"], chain_roles=record.get("chain_roles")))
    seen = set()
    for ref in refs:
        source = ref.get("locator") or ref.get("path")
        if ref.get("kind") == "structure" and source and source not in seen:
            seen.add(source)
            yield dict(ref, locator=source)


class CandidateView:
    def __init__(self, memory, rows):
        self.memory, self.rows = memory, rows
        self.root, self.storage_root = memory.root, memory.storage_root
        self.owner_type, self.owner_id = memory.owner_type, memory.owner_id
        self.foldseek_bin, self.mmseqs_bin = memory.foldseek_bin, memory.mmseqs_bin

    def get_candidate(self, ident):
        return next((r for r in self.rows if r["id"] == ident), None)

    def _materialize(self, record, source):
        return self.memory._materialize(record, source)

    def _path(self, path):
        return self.memory._path(path)

    def search_by_sequence(self, sequence, top_k=10, min_identity=0.7, sensitivity=7.5, *, target=None, protocol=None):
        from .mmseqs import MMseqsSearch

        rows, sequences, owners = {}, {}, {}
        # One scoped snapshot: joins reuse member objects instead of copying each
        # sequence into every family or repeatedly deserializing source records.
        cases = {row["id"]: row for row in self.rows}
        for row in cases.values():
            if (target is not None and row.get("target") != target) or (
                protocol is not None and row.get("protocol") != protocol
            ):
                continue
            sources = [row]
            for source in sources:
                seq = source.get("child_sequence") or source.get("sequence")
                if not seq:
                    continue
                key = digest(seq)
                sequences[key] = seq
                owners.setdefault(key, set()).add(row["id"])
                rows[row["id"]] = row
        if not sequences:
            return []
        hits = MMseqsSearch(self.mmseqs_bin, sensitivity=sensitivity).search_details(sequence, sequences)
        best = {}
        for h in hits:
            if h["fident"] < min_identity:
                continue
            for ident in sorted(owners[h["id"]]):
                hit = dict(
                    case_id=ident,
                    score=h["bits"],
                    identity=h["fident"],
                    record=rows[ident],
                    match_type="sequence",
                    matched_sequence_sha256=h["id"],
                )
                if all(field in h for field in ("qcov", "tcov", "alnlen")):
                    hit["alignment"] = dict(
                        method="mmseqs2",
                        query_coverage=h["qcov"],
                        target_coverage=h["tcov"],
                        aligned_residues=h["alnlen"],
                        identity=h["fident"],
                    )
                if ident not in best or hit["score"] > best[ident]["score"]:
                    best[ident] = hit
        return sorted(best.values(), key=lambda h: (-h["score"], h["case_id"]))[:top_k]

    def search_by_structure(
        self, pdb_path, top_k=10, min_interface_score=0.5, *, chain_roles=None, target=None, protocol=None
    ):
        from .foldseek import FoldseekSearch

        if not chain_roles:
            raise ValueError("Explicit query chain_roles required for interface search")

        rows, targets, owners = {}, {}, {}
        for row in self.rows:
            if (target is not None and row.get("target") != target) or (
                protocol is not None and row.get("protocol") != protocol
            ):
                continue
            for ref in structure_refs(row):
                source, roles = ref["locator"], ref.get("chain_roles") or row.get("chain_roles")
                if not roles:
                    continue
                sha = row["_artifacts"][source]["sha256"]
                key = digest({"sha256": sha, "chain_roles": roles})
                targets[key] = dict(path=str(self._materialize(row, source)), chain_roles=roles, sha256=sha)
                rows[row["id"]] = row
                owners.setdefault(key, set()).add(row["id"])
        if not targets:
            return []
        hits = FoldseekSearch(
            self.foldseek_bin,
            index_dir=self.root / ".cache/foldseek" / self.owner_type / self.owner_id,
        ).search_details(str(self._path(pdb_path)), targets, query_roles=chain_roles)
        best = {}
        for h in hits:
            if h["score"] < min_interface_score:
                continue
            for ident in sorted(owners[h["id"]]):
                hit = dict(
                    case_id=ident,
                    score=h["score"],
                    record=rows[ident],
                    match_type="structure",
                    alignment=h,
                    matched_structure_sha256=targets[h["id"]]["sha256"],
                )
                if ident not in best or hit["score"] > best[ident]["score"]:
                    best[ident] = hit
        return sorted(best.values(), key=lambda h: (-h["score"], h["case_id"]))[:top_k]

    @staticmethod
    def _reciprocal_rank_fusion(rankings, top_k, k=60.0):
        scores, records, matches = {}, {}, {}
        for ranking in rankings:
            seen = set()
            for rank, row in enumerate(ranking, 1):
                ident = (
                    row.get("memory_type") or row.get("record", {}).get("memory_type", "candidate"),
                    row["case_id"],
                )
                if ident in seen:
                    continue
                seen.add(ident)
                scores[ident] = scores.get(ident, 0) + 1 / (k + rank)
                records.setdefault(ident, row)
                matches.setdefault(ident, []).append(
                    dict(
                        lane=row.get("match_type"),
                        rank=rank,
                        score=row.get("score"),
                        **{
                            k: row[k]
                            for k in (
                                "matched_candidate_id",
                                "identity",
                                "alignment",
                                "matched_sequence_sha256",
                                "matched_structure_sha256",
                            )
                            if k in row
                        },
                    )
                )
        return [
            {**records[i], "score": scores[i], "match_type": "multi_modal", "matches": matches[i]}
            for i in sorted(scores, key=lambda i: (-scores[i], i))
        ][:top_k]
