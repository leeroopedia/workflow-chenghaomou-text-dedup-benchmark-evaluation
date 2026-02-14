"""
Evaluation metrics for deduplication benchmarks.

Provides precision, recall, F1, and classification functions for evaluating
pairwise duplicate detection (CORE) and clustering quality (NEWS-COPY).
"""

import logging

import pandas as pd
from sklearn.metrics import adjusted_rand_score

logger = logging.getLogger(__name__)


def precision(duplicates: set, predictions: set) -> float:
    """Calculate precision for duplicate detection.

    Parameters
    ----------
    duplicates : set
        Ground truth duplicates.
    predictions : set
        Predicted duplicates.

    Returns
    -------
    float
        Precision score.
    """
    if len(predictions) == 0:
        return 0.0
    return len(duplicates & predictions) / len(predictions)


def recall(duplicates: set, predictions: set) -> float:
    """Calculate recall for duplicate detection.

    Parameters
    ----------
    duplicates : set
        Ground truth duplicates.
    predictions : set
        Predicted duplicates.

    Returns
    -------
    float
        Recall score.
    """
    if len(duplicates) == 0:
        return 1.0
    return len(duplicates & predictions) / len(duplicates)


def f1_score(precision_val: float, recall_val: float) -> float:
    """Calculate F1 score from precision and recall.

    Parameters
    ----------
    precision_val : float
        Precision value.
    recall_val : float
        Recall value.

    Returns
    -------
    float
        F1 score.
    """
    if precision_val + recall_val == 0:
        return 0.0
    return 2 * precision_val * recall_val / (precision_val + recall_val)


def classify_prediction(duplicates: set, predictions: set) -> str:
    """Classify a single prediction as TP, FP, TN, or FN.

    A prediction is classified based on whether ground truth duplicates
    exist and whether the predicted set is non-empty and covers them.

    Parameters
    ----------
    duplicates : set
        Ground truth duplicates.
    predictions : set
        Predicted duplicates.

    Returns
    -------
    str
        Classification label: "TP", "FP", "TN", or "FN".
    """
    if len(predictions) == 0:
        return "TN" if len(duplicates) == 0 else "FN"

    if len(duplicates) > 0 and duplicates.issubset(predictions):
        return "TP"
    return "FP"


def evaluate_predictions(
    labels: dict[str, set[str]], predictions: dict[str, set[str]]
) -> dict:
    """Evaluate pairwise duplicate predictions against ground truth.

    Computes precision, recall, macro F1, and accuracy for both the
    duplicate and non-duplicate classes following the CORE benchmark
    evaluation methodology.

    Parameters
    ----------
    labels : dict[str, set[str]]
        Ground truth: mapping from document ID to set of duplicate IDs.
    predictions : dict[str, set[str]]
        Predictions: mapping from document ID to set of predicted duplicate IDs.

    Returns
    -------
    dict
        Dictionary containing:
        - precision_duplicates: precision for the duplicate class
        - recall_duplicates: recall for the duplicate class
        - precision_non_duplicates: precision for the non-duplicate class
        - recall_non_duplicates: recall for the non-duplicate class
        - macro_f1: macro-averaged precision across both classes
        - accuracy: exact match accuracy
        - class_distribution: counts of TP, TN, FP, FN
    """
    results: list[dict] = []
    for doc_id in labels:
        gt_dups = labels.get(doc_id, set())
        pred_dups = predictions.get(doc_id, set())

        results.append({
            "id": doc_id,
            "duplicates": gt_dups,
            "predictions": pred_dups,
            "classification": classify_prediction(gt_dups, pred_dups),
            "exact_match": gt_dups == pred_dups,
        })

    df = pd.DataFrame(results)
    accuracy = df["exact_match"].mean()

    class_counts = df["classification"].value_counts().to_dict()
    tp = class_counts.get("TP", 0)
    tn = class_counts.get("TN", 0)
    fp = class_counts.get("FP", 0)
    fn = class_counts.get("FN", 0)

    dup_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    dup_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    non_dup_precision = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    non_dup_recall = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    macro_precision = (dup_precision + non_dup_precision) / 2

    logger.info(
        "CORE evaluation: TP=%d, TN=%d, FP=%d, FN=%d, accuracy=%.4f",
        tp, tn, fp, fn, accuracy,
    )

    return {
        "precision_duplicates": dup_precision,
        "recall_duplicates": dup_recall,
        "precision_non_duplicates": non_dup_precision,
        "recall_non_duplicates": non_dup_recall,
        "macro_f1": macro_precision,
        "accuracy": accuracy,
        "class_distribution": class_counts,
    }


def evaluate_clustering(ground_truth: list[int], predictions: dict[int, int]) -> float:
    """Evaluate clustering quality using Adjusted Rand Index.

    Converts the prediction dictionary to a label array aligned with
    ground truth and computes ARI. Documents not in the prediction
    mapping are assumed to be singleton clusters.

    Parameters
    ----------
    ground_truth : list[int]
        True cluster labels, one per document.
    predictions : dict[int, int]
        Predicted cluster assignments (document index -> cluster ID).

    Returns
    -------
    float
        Adjusted Rand Index score.
    """
    pred_labels = [predictions.get(i, i) for i in range(len(ground_truth))]
    ari = adjusted_rand_score(ground_truth, pred_labels)
    logger.info("NEWS-COPY ARI: %.4f", ari)
    return ari
