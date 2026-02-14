"""
Dataset loading and ground truth preparation for benchmarks.

Handles loading the CORE and NEWS-COPY benchmark datasets from HuggingFace Hub
and extracting ground truth labels for evaluation.
"""

import logging
from typing import Any

from datasets import Dataset, disable_progress_bars, enable_progress_bars
from datasets import load_dataset as hf_load_dataset

from src.data.preprocessing import news_copy_preprocessing

logger = logging.getLogger(__name__)


def load_core_dataset() -> Dataset:
    """Load and preprocess the CORE benchmark dataset.

    Downloads the pinecone/core-2020-05-10-deduplication dataset from
    HuggingFace Hub and concatenates the processed title and abstract
    into a single lowercase text field.

    Returns
    -------
    Dataset
        Preprocessed dataset with a 'text' column.
    """
    logger.info("Loading CORE dataset from HuggingFace Hub...")
    disable_progress_bars()
    dataset: Dataset = hf_load_dataset(
        "pinecone/core-2020-05-10-deduplication", split="train"
    )  # type: ignore[assignment]
    dataset = dataset.map(
        lambda x: {"text": " ".join((x["processed_title"], x["processed_abstract"])).lower()}
    )
    enable_progress_bars()
    logger.info("CORE dataset loaded: %d records", len(dataset))
    return dataset


def load_news_dataset() -> Dataset:
    """Load and preprocess the NEWS-COPY benchmark dataset.

    Downloads the chenghao/NEWS-COPY-eval dataset from HuggingFace Hub
    and applies news-specific text preprocessing.

    Returns
    -------
    Dataset
        Preprocessed dataset with a 'text' column.
    """
    logger.info("Loading NEWS-COPY dataset from HuggingFace Hub...")
    disable_progress_bars()
    dataset: Dataset = hf_load_dataset(
        "chenghao/NEWS-COPY-eval", split="test"
    )  # type: ignore[assignment]
    dataset = dataset.map(
        lambda x: {"text": news_copy_preprocessing(x["article"])}
    )  # type: ignore[assignment]
    enable_progress_bars()
    logger.info("NEWS-COPY dataset loaded: %d records", len(dataset))
    return dataset


def prepare_core_ground_truth(
    dataset: Dataset,
) -> tuple[dict[int, str], dict[str, set[str]]]:
    """Prepare ground truth labels from the CORE dataset.

    Extracts document IDs and labeled duplicate pairs to build a ground
    truth mapping for pairwise duplicate evaluation.

    Parameters
    ----------
    dataset : Dataset
        HuggingFace dataset with 'core_id' and 'labelled_duplicates' fields.

    Returns
    -------
    tuple[dict[int, str], dict[str, set[str]]]
        - id_to_core_id: mapping from integer index to core_id string
        - labels: mapping from core_id to set of duplicate core_ids
    """
    id_to_core_id: dict[int, str] = {}
    labels: dict[str, set[str]] = {}

    for idx, record in enumerate(dataset):
        record: dict[str, Any]
        core_id = str(record["core_id"])
        id_to_core_id[idx] = core_id
        duplicates = set(record["labelled_duplicates"]) if record["labelled_duplicates"] else set()
        labels[core_id] = duplicates

    logger.info("CORE ground truth: %d documents, %d with duplicates",
                len(labels), sum(1 for v in labels.values() if v))
    return id_to_core_id, labels


def prepare_news_ground_truth(dataset: Dataset) -> list[int]:
    """Prepare ground truth cluster labels from the NEWS-COPY dataset.

    Extracts cluster assignments for each document to use as reference
    labels for Adjusted Rand Index computation.

    Parameters
    ----------
    dataset : Dataset
        HuggingFace dataset with 'cluster' field.

    Returns
    -------
    list[int]
        List of cluster labels, one per document.
    """
    ground_truth = [record["cluster"] for record in dataset]
    logger.info("NEWS-COPY ground truth: %d documents, %d clusters",
                len(ground_truth), len(set(ground_truth)))
    return ground_truth
