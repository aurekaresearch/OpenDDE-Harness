"""EverAlgo semantic grouping inside one verified interface family.

Membership uses recorded action semantics, never scores or generated narratives.
Subcluster representatives reuse member references; they are not new memory IDs.
"""

import numpy as np

from ..memory.text_embeddings import vector_norm
from .clustering import Cluster, cluster_by_geometry


def action_semantics(protein):
    phrases = set()
    for event in protein.get("events", []):
        for key in ("declared_design_scope", "declared_learned_skills"):
            phrases.update(value.strip() for value in event.get(key, []) if value.strip())
    return "\n".join(sorted(phrases)) if phrases else None


def semantic_subclusters(member_refs, proteins, embedder):
    """Recompute one family deterministically using EverAlgo's cosine assignment.

    All timestamps are zero deliberately: a saved evidence snapshot has no recency
    eviction. A member with no action semantics stays explicitly unassigned.
    """
    refs = sorted(set(member_refs))
    texts = {ref: action_semantics(proteins[ref]) for ref in refs}
    usable = [ref for ref in refs if texts[ref]]
    result = dict(
        status="unavailable",
        method="everalgo-cluster-by-geometry",
        threshold=0.85,
        representation="recorded-action-semantics-v1",
        recency_filter=False,
        embedding_model=embedder.model_name,
        unassigned=[ref for ref in refs if not texts[ref]],
        groups=[],
        transfer_validated=False,
    )
    if not usable:
        return dict(result, reason="no_recorded_action_semantics")
    vectors = embedder.embed_documents([texts[ref] for ref in usable])
    if len(vectors) != len(usable):
        raise ValueError("Semantic embedding count differs from family members")
    clusters = []
    for ref, vector in zip(usable, vectors):
        values = list(vector)
        if len(values) != embedder.dimension:
            raise ValueError("Semantic embedding dimension mismatch")
        norm = vector_norm(values)
        incoming = Cluster(id=ref, centroid=np.asarray(values) / norm, last_ts=0, members=[ref])
        merged = cluster_by_geometry(incoming, clusters, threshold=result["threshold"])
        if merged is None:
            clusters.append(incoming)
        else:
            index = next(i for i, cluster in enumerate(clusters) if cluster.id == merged.id)
            clusters[index] = merged
    result.update(
        status="completed" if not result["unassigned"] else "partial",
        groups=[dict(representative_ref=c.id, member_refs=c.members) for c in clusters],
    )
    return result
