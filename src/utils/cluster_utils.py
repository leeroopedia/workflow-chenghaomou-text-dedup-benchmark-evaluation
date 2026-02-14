"""
Cluster-to-prediction conversion utilities.

Converts raw cluster mappings produced by MinHash and SimHash deduplication
algorithms into pairwise prediction dictionaries suitable for evaluation.
"""

from collections import defaultdict


def clusters_to_predictions_minhash(
    cluster_mapping: dict[int, int], id_to_core_id: dict[int, str]
) -> dict[str, set[str]]:
    """Convert MinHash cluster mapping to pairwise predictions.

    MinHash produces {document_id: cluster_group_id} where cluster_group_id
    is an arbitrary identifier (not a document ID). This function groups
    documents by cluster and constructs pairwise duplicate predictions.

    Parameters
    ----------
    cluster_mapping : dict[int, int]
        Mapping from document index to cluster group ID.
    id_to_core_id : dict[int, str]
        Mapping from internal integer index to core_id string.

    Returns
    -------
    dict[str, set[str]]
        Mapping from core_id to set of predicted duplicate core_ids.
    """
    cluster_to_docs: dict[int, set[str]] = defaultdict(set)
    for doc_idx, cluster_id in cluster_mapping.items():
        core_id = id_to_core_id.get(doc_idx)
        if core_id:
            cluster_to_docs[cluster_id].add(core_id)

    predictions: dict[str, set[str]] = {}
    for doc_idx, cluster_id in cluster_mapping.items():
        core_id = id_to_core_id.get(doc_idx)
        if core_id:
            cluster_docs = cluster_to_docs[cluster_id]
            predictions[core_id] = cluster_docs - {core_id}

    return predictions


def clusters_to_predictions_simhash(
    cluster_mapping: dict[int, int], id_to_core_id: dict[int, str]
) -> dict[str, set[str]]:
    """Convert SimHash cluster mapping to pairwise predictions.

    SimHash (union-find) produces {child_idx: parent_idx} where parent_idx
    is a document ID (the cluster representative). Only non-trivial entries
    (child != parent) appear in the mapping.

    Parameters
    ----------
    cluster_mapping : dict[int, int]
        Mapping from child document index to parent document index.
    id_to_core_id : dict[int, str]
        Mapping from internal integer index to core_id string.

    Returns
    -------
    dict[str, set[str]]
        Mapping from core_id to set of predicted duplicate core_ids.
    """
    cluster_to_docs: dict[str, set[str]] = defaultdict(set)

    for child_idx, parent_idx in cluster_mapping.items():
        child_core_id = id_to_core_id.get(child_idx)
        parent_core_id = id_to_core_id.get(parent_idx)

        if child_core_id and parent_core_id:
            cluster_to_docs[parent_core_id].add(child_core_id)
            cluster_to_docs[parent_core_id].add(parent_core_id)

    predictions: dict[str, set[str]] = {}
    for _, members in cluster_to_docs.items():
        for doc_id in members:
            predictions[doc_id] = members - {doc_id}

    return predictions
