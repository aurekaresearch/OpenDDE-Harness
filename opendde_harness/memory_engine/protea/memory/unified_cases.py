"""One canonical AgentCase with optional protein products and multimodal projections."""

from __future__ import annotations

import logging

from ..retrieval.candidates import CandidateView
from ..storage.extracted_memory import prompt_content
from ..storage.mv2 import digest
from ..storage.serialization import canonical
from ..utils.constants import (
    MAX_SKILL_RENDER_BYTES,
    RECORDS_LIMIT_MAX,
    SEARCH_TOP_K_DEFAULT,
    SEARCH_TOP_K_MAX,
    SEARCH_TOP_K_MIN,
)
from .protein_case import manifests, snapshot


def candidate_rows(case_id, protein):
    result = []
    for c in protein["candidates"]:
        ident = "candidate-" + digest([case_id, c["candidate_id"], c.get("structure_sha256"), c["sequence_refs"]])[:32]
        base = dict(
            id=ident,
            canonical_case_id=case_id,
            candidate_id=c["candidate_id"],
            case_kind="protein_design",
            target=protein.get("target"),
            protocol=protein.get("protocol"),
            conditions=protein.get("conditions", {}),
            structure_path=c.get("structure_path"),
            chain_roles=c.get("chain_roles", {}),
            _artifacts=c["_artifacts"],
            role=c["role"],
            sequence=None,
        )
        # Each biological chain is independently searchable; no artificial concatenation.
        sequences = c["sequences"]
        for chain, seq in sequences.items():
            result.append(dict(base, id=ident + "-" + digest(chain)[:8], sequence=seq, sequence_chain=chain))
        if not sequences:
            result.append(base)
    return result


def render_case(row):
    data = row["data"]
    parts = [f"Case {row['logical_id']} ({data.get('case_kind', 'general')})"]
    if data.get("protein"):
        # Full measurements, coordinates and scope remain in the retrievable record.
        # Local citation aliases retain statement-level provenance without repeating IDs.
        narrative = data["narrative"]
        references = {}
        labels = {
            "problem": "Goal",
            "actions": "Change",
            "outcomes": "Observed",
            "structural_insight": "Structural insight",
            "design_advice": "Design advice",
            "applicability": "Applies when",
            "limitations": "Limits",
        }
        for key, label in labels.items():
            item = narrative[key]
            refs = []
            for ident in dict.fromkeys(item["evidence_ids"]):
                references.setdefault(ident, len(references) + 1)
                refs.append(str(references[ident]))
            parts.append(label + ": " + item["text"] + " [" + ",".join(refs) + "]")
        p = data["protein"]
        parts.append("Scope: " + canonical(dict(target=p.get("target"), protocol=p.get("protocol"))))
        parts.append("Evidence: " + "; ".join(f"[{n}] {ident}" for ident, n in references.items()))
        parts.append(
            "Full conditions, coordinates and measurements: retrieve case "
            + row["logical_id"]
            + ". Historical evidence; design advice is a hypothesis, not validated biological benefit."
        )
    else:
        parts.extend(
            [
                "Goal: " + data["task_intent"],
                "Approach: " + data.get("approach", ""),
                "Insight: " + data.get("key_insight", ""),
            ]
        )
    text = "\n".join(parts)
    if len(text.encode()) > MAX_SKILL_RENDER_BYTES:
        # Never publish a clipped assertion or a clipped caveat as if complete.
        return f"Case {row['logical_id']}: narrative exceeds prompt budget; retrieve full case before applying it."
    return text


def card(hit):
    """Bounded projection of one hit for a prompt; the archived record stays complete.

    A store may already answer with a card, so a hit without a record passes through.
    """
    row = hit.get("record")
    if row is None:
        return hit
    data = row["data"]
    summary = {k: data[k] for k in ("name", "case_kind", "applicability") if k in data}
    if hit["memory_type"] == "agent_skill" and len(canonical(summary).encode()) > 2000:
        summary = {
            "name": data["name"] if len(data["name"].encode()) <= 512 else row["logical_id"],
            "details_id": row["logical_id"],
        }
    return dict(
        hit,
        record={
            **{k: row[k] for k in ("id", "logical_id", "memory_type", "target", "protocol") if k in row},
            "data": summary,
        },
    )


class UnifiedCases:
    def __init__(self, memory, extracted):
        self.memory, self.extracted = memory, extracted

    def records(self):
        active = self.extracted._active("agent")
        return self.extracted.archive.records(
            "agent",
            self.extracted.identities["agent"],
            "memory",
            where=lambda r: r["id"] in active and r["memory_type"] == "agent_case" and not r.get("retired"),
        )

    def prepare(self, *, job_id, cell_id, items):
        job = self.extracted._get("job", job_id)
        if job is None or self.extracted._get("failure", job_id) or self.extracted._get("commit", job_id):
            raise ValueError("Protein preparation requires an active extraction job")
        ident = "protein-" + digest([job_id, cell_id])[:32]
        old = self.extracted._get("protein_preparation", ident)
        if old:
            if old["input_sha256"] != digest(items):
                raise ValueError("Prepared cell input changed")
            return old["protein"]
        from .extraction import conversation_items

        state = self.extracted.state(session_id=job["request"]["session_id"])
        full = state["tail"] + [
            m.model_dump(mode="json")
            for m in conversation_items(
                job["request"]["messages"],
                session_id=job["request"]["session_id"],
                user_id=self.extracted.identities["user"],
                agent_id=self.extracted.identities["agent"],
                ingested_at_ms=job["ingested_at_ms"],
            )
        ]
        if not items or not any(full[i : i + len(items)] == items for i in range(len(full))):
            raise ValueError("Prepared protein evidence is not a contiguous part of the recorded trajectory")
        supplied = manifests(items)
        if not supplied:
            return None
        scope = job["request"]["scope"]
        protein = snapshot(self.memory, supplied, target=scope.get("target"), protocol=scope.get("protocol"))
        if protein is None:
            return None
        current = candidate_rows(cell_id, protein)
        rows = list(current)
        proteins = {cell_id: protein}
        # Track existing stable cluster memberships so incremental clustering reuses cluster IDs
        # instead of re-clustering every historical structure from scratch on every cycle.
        existing_cluster_by_sha: dict[str, str] = {}
        existing_cluster_members: dict[str, set[str]] = {}
        existing_cluster_cases: dict[str, set[str]] = {}
        for row in self.records():
            previous = row["data"].get("protein")
            if previous and all(previous.get(k) == protein.get(k) for k in ("target", "protocol", "conditions")):
                proteins[row["logical_id"]] = previous
                rows.extend(candidate_rows(row["logical_id"], previous))
                for group in previous.get("clusters", []):
                    gid = group.get("id")
                    if not isinstance(gid, str) or not gid:
                        continue
                    members = group.get("member_structure_sha256") or []
                    existing_cluster_members.setdefault(gid, set()).update(members)
                    existing_cluster_cases.setdefault(gid, set()).add(row["logical_id"])
                    for sha in members:
                        existing_cluster_by_sha.setdefault(sha, gid)
        # The existing interface adapter only admits explicitly identified dimers.
        eligible = [
            r
            for r in rows
            if r.get("structure_path")
            and len(r["chain_roles"]) == 2
            and set(r["chain_roles"].values()) == {"binder", "target"}
        ]
        if eligible and protein.get("target") and protein.get("protocol"):
            from ..retrieval.interface_clustering import cluster_records

            # Above 32 structures, cluster current cycle structures against one representative
            # per existing cluster (plus any unclustered rows) so runtime stays O(clusters) instead of O(N^2).
            if len(eligible) > 32 and existing_cluster_by_sha:
                current_ids = {r["id"] for r in current}
                cluster_inputs = [r for r in eligible if r["id"] in current_ids]
                seen_ids = set(current_ids)
                rep_clusters: set[str] = set()
                for r in eligible:
                    if r["id"] in seen_ids:
                        continue
                    sha = r["_artifacts"][r["structure_path"]]["sha256"]
                    gid = existing_cluster_by_sha.get(sha)
                    if gid is None or gid not in rep_clusters:
                        cluster_inputs.append(r)
                        seen_ids.add(r["id"])
                        if gid is not None:
                            rep_clusters.add(gid)
            else:
                cluster_inputs = eligible

            try:
                receipt = cluster_records(CandidateView(self.memory, cluster_inputs), [r["id"] for r in cluster_inputs])
            except (RuntimeError, OSError, ValueError) as exc:
                protein["clustering"] = dict(status="unavailable", reason=str(exc))
            else:
                by_id = {r["id"]: r for r in cluster_inputs}
                proof = digest(receipt)
                protein["clustering"] = dict(status="completed", method=receipt["method"], receipt_sha256=proof)
                # Store the actual native receipt, not an invented similarity class.
                self.extracted._put("protein_cluster", proof, dict(id=proof, receipt=receipt))
                from ..retrieval.interface_semantics import semantic_subclusters

                for group in receipt["groups"]:
                    members = group["case_ids"]
                    local = [r for r in current if r["id"] in members]
                    if not local:
                        continue
                    local_hashes = {by_id[i]["_artifacts"][by_id[i]["structure_path"]]["sha256"] for i in members}
                    matched_existing = sorted(
                        {existing_cluster_by_sha[sha] for sha in local_hashes if sha in existing_cluster_by_sha}
                    )
                    if matched_existing:
                        cluster_id = matched_existing[0]
                        all_hashes = set(local_hashes)
                        refs = {by_id[i]["canonical_case_id"] for i in members}
                        for gid in matched_existing:
                            all_hashes.update(existing_cluster_members.get(gid, ()))
                            refs.update(existing_cluster_cases.get(gid, ()))
                        hashes = sorted(all_hashes)
                    else:
                        rep_prefix = group["representative_interface_id"].partition("_")[0]
                        rep_info = (receipt.get("inputs") or {}).get(rep_prefix) or {}
                        rep_sha = rep_info.get("sha256") or sorted(local_hashes)[0]
                        rep_roles = sorted((rep_info.get("chain_roles") or {}).items())
                        cluster_id = (
                            "interface-"
                            + digest([protein.get("target"), protein.get("protocol"), rep_sha, rep_roles])[:24]
                        )
                        hashes = sorted(local_hashes)
                        refs = {by_id[i]["canonical_case_id"] for i in members}
                    try:
                        semantics = semantic_subclusters(refs, proteins, self.memory.embedder)
                    except (RuntimeError, OSError, ValueError) as exc:
                        semantics = dict(status="unavailable", reason=str(exc), groups=[], transfer_validated=False)
                    protein["clusters"].append(
                        dict(
                            id=cluster_id,
                            method=receipt["method"],
                            receipt_sha256=proof,
                            candidate_ids=sorted({r["candidate_id"] for r in local}),
                            member_structure_sha256=hashes,
                            semantic_subclusters=semantics,
                            transfer_validated=False,
                        )
                    )
        else:
            protein["clustering"] = dict(
                status="unavailable", reason="interface_clustering_requires_explicit_dimer_roles_and_scope"
            )
        # The only MV2 write in this path: take the writer lock, not the whole service.
        with self.memory.write_lock:
            self.extracted._put(
                "protein_preparation", ident, dict(id=ident, input_sha256=digest(items), protein=protein)
            )
        return protein

    def search(
        self,
        *,
        owner="agent",
        text=None,
        sequence=None,
        structure_path=None,
        chain_roles=None,
        top_k=SEARCH_TOP_K_DEFAULT,
        memory_type=None,
        target=None,
        protocol=None,
        conditions=None,
        exact_scope=False,
        native_only=False,
        include_skills=False,
        include_record=True,
        case_filters=None,
        generic_only=False,
    ):
        """One retrieval entry: text over the requested products, plus protein lanes when biology is given.

        Biology inputs make the result set heterogeneous (text hits are any product, sequence/structure
        hits are always cases), so each lane is ranked alone and fused by reciprocal rank.
        """
        if type(top_k) is not int or not SEARCH_TOP_K_MIN <= top_k <= SEARCH_TOP_K_MAX:
            raise ValueError(f"top_k must be in {SEARCH_TOP_K_MIN}..{SEARCH_TOP_K_MAX}")
        if owner not in {"user", "agent"}:
            raise ValueError("owner must be user or agent")
        if not (text or sequence or structure_path):
            raise ValueError("text, sequence or structure_path required")
        from .query_filters import accepts, conditions_match, matching_candidates, validate_filters

        validate_filters(case_filters)
        if case_filters and memory_type not in (None, "agent_case"):
            raise ValueError("case_filters require cases")
        biology = bool(sequence or structure_path)
        if biology and owner != "agent":
            raise ValueError("Sequence and structure lanes are agent-scoped")
        if biology and memory_type not in (None, "agent_case"):
            raise ValueError("Sequence and structure lanes return agent cases only")
        if memory_type == "agent_case" and owner != "agent":
            raise ValueError("Case products are agent-scoped")
        if include_skills and owner != "agent":
            raise ValueError("Skills are agent-scoped")

        # The case population binds biological lanes and skill sources; text ranks the requested types itself.
        cases = {}
        if biology or include_skills:
            cases = {
                r["logical_id"]: r
                for r in self.records()
                if accepts(r, case_filters)
                and (target is None or r.get("target") == target)
                and (protocol is None or r.get("protocol") == protocol)
                and (not exact_scope or (r.get("target"), r.get("protocol")) == (target, protocol))
                and (not native_only or r.get("source") != "dream")
                and conditions_match((r["data"].get("protein") or {}).get("conditions"), conditions)
            }
        rankings = []
        if text:
            hits = self.extracted.search(
                owner,
                query=text,
                top_k=min(SEARCH_TOP_K_MAX, top_k * 2),
                memory_type=memory_type,
                target=target,
                protocol=protocol,
                conditions=conditions,
                exact_scope=exact_scope,
                native_only=native_only,
                case_filters=case_filters,
                generic_only=generic_only,
            )
            rankings.append([dict(h, case_id=h["record"]["logical_id"]) for h in hits])
        if biology:
            rows = [
                c
                for r in cases.values()
                if r["data"].get("protein")
                for c in candidate_rows(r["logical_id"], r["data"]["protein"])
                if not case_filters or c["candidate_id"] in matching_candidates(r, case_filters)
            ]
            by_candidate = {r["id"]: r for r in rows}
            view = CandidateView(self.memory, rows)
            sequence_queries = sequence if isinstance(sequence, list) else [sequence]
            if len(sequence_queries) > 16:
                raise ValueError("At most sixteen query sequences")
            for lane, query in [
                *(("sequence", q) for q in sequence_queries),
                ("structure", structure_path),
            ]:
                if not query:
                    continue
                if lane == "sequence":
                    hits = view.search_by_sequence(query, top_k=max(1, top_k * 2), target=target, protocol=protocol)
                else:
                    hits = view.search_by_structure(
                        query, top_k=max(1, top_k * 2), chain_roles=chain_roles, target=target, protocol=protocol
                    )
                ranked, seen = [], set()
                for hit in hits:
                    candidate = by_candidate[hit["case_id"]]
                    key = candidate["canonical_case_id"]
                    if key in seen:
                        continue
                    seen.add(key)
                    ranked.append(
                        dict(hit, case_id=key, record=cases[key], matched_candidate_id=candidate["candidate_id"])
                    )
                rankings.append(ranked[: top_k * 2])
        # RRF only when lanes disagree; a single lane keeps its own comparable score, same match shape.
        if len(rankings) > 1:
            hits = CandidateView._reciprocal_rank_fusion(rankings, top_k)
        else:
            hits = [
                dict(hit, matches=[dict(lane=hit.get("match_type"), rank=rank, score=hit.get("score"))])
                for rank, hit in enumerate(rankings[0][:top_k], 1)
            ]
        for hit in hits:
            row = hit["record"]
            hit["memory_type"] = row["memory_type"]
            hit["content"] = render_case(row) if row["memory_type"] == "agent_case" else prompt_content(row)
        if include_skills:
            hits = self.with_skills(
                hits,
                cases,
                top_k=top_k,
                has_biology=biology and protocol is not None and conditions is not None,
                native_only=native_only,
                query=text,
            )
        return [hit if include_record else card(hit) for hit in hits]

    def with_skills(self, hits, originals, *, top_k, has_biology, native_only=False, query=None):
        cases = {h["case_id"] for h in hits if h["memory_type"] == "agent_case"}
        query_embedding = None
        if query and query.strip():
            try:
                query_embedding = self.memory.embedder.embed_query(query)
            except Exception:
                query_embedding = None
        added, texts = [], []
        # Bounded, newest-first scan. Beyond the bound older skills are not
        # candidates; that is a documented limit, not a silent relevance cut.
        skill_rows = self.extracted.active_records("agent", memory_type="agent_skill", limit=RECORDS_LIMIT_MAX)
        if len(skill_rows) >= RECORDS_LIMIT_MAX:
            logging.getLogger(__name__).warning(
                "Skill lookup reached its %d-product bound; older skills are not candidates", RECORDS_LIMIT_MAX
            )
        for row in skill_rows:
            skill = row["data"]
            bound = skill.get("applicability", {})
            sources = set(skill["source_case_ids"])
            if bound.get("domain") == "protein_design":
                # Inject by query scope (target/protocol/conditions), not by the
                # source case being re-ranked into the biology top_k this recall.
                # originals are already filtered to the query scope.
                eligible = sources & set(originals) if has_biology else set()
            else:
                eligible = sources & cases
            if not eligible:
                continue
            text = skill_card(row)
            added.append(
                dict(
                    case_id=row["logical_id"],
                    content=text,
                    score=0.0,
                    record=row,
                    memory_type="agent_skill",
                    match_type="source_case_binding",
                    matches=[],
                )
            )
            texts.append(
                " ".join(
                    skill.get(k, "") for k in ("name", "description", "content") if isinstance(skill.get(k), str)
                ).strip()
                or text
            )
        if query_embedding is not None and added:
            # One batched call: per-skill inference would add seconds to every recall.
            try:
                vectors = self.memory.embedder.embed_documents(texts)
            except Exception:
                vectors = []
            if len(vectors) == len(added):
                for item, vector in zip(added, vectors, strict=True):
                    if len(vector) == len(query_embedding):
                        item["score"] = sum(a * b for a, b in zip(query_embedding, vector))
        added.sort(key=lambda h: h["score"], reverse=True)
        return hits + added[:top_k]


def _compact_applicability(app):
    """Project scope identifiers without dumping hundreds of sequence/structure hashes into prompt cards."""
    if not isinstance(app, dict):
        return app
    summary = {k: app[k] for k in ("domain", "target", "protocol") if k in app and app[k] is not None}
    if isinstance(app.get("source_case_ids"), list):
        summary["source_cases"] = len(app["source_case_ids"])
    return summary or app


def skill_card(row):
    """Keep the advice and evidence handoff bounded without cutting a claim mid-sentence."""
    skill = row["data"]
    footer = f"Similarity is a retrieval cue; transfer unvalidated. Full skill and source evidence: memory_get({row['logical_id']})"
    title = "Advisory skill: " + skill["name"]
    if len(title.encode()) > 512:
        title = "Advisory skill"
    full = (
        title
        + "\n"
        + skill["content"]
        + "\nApplicability: "
        + canonical(_compact_applicability(skill["applicability"]))
        + "\n"
        + footer
    )
    if len(full.encode()) <= MAX_SKILL_RENDER_BYTES:
        return full
    parts = [title, "Summary; consult the full skill for conditions and limitations."]
    remaining = MAX_SKILL_RENDER_BYTES - len(("\n".join(parts) + "\n" + footer).encode())
    for line in [skill.get("description", ""), *skill["content"].splitlines()]:
        line = line.strip()
        size = len(line.encode()) + 1
        if line and size <= remaining and line not in parts:
            parts.append(line)
            remaining -= size
    return "\n".join([*parts, footer])
