"""
CORE dataset benchmark runner.

Evaluates MinHash and SimHash deduplication algorithms on the
pinecone/core-2020-05-10-deduplication dataset using pairwise
precision, recall, F1, and accuracy metrics.
"""

import logging
import pickle
import shutil
from pathlib import Path

from datasets import Dataset, disable_progress_bars, enable_progress_bars

from src.evaluation.metrics import evaluate_predictions
from src.utils.cluster_utils import (
    clusters_to_predictions_minhash,
    clusters_to_predictions_simhash,
)
from src.utils.timer import Timer

logger = logging.getLogger(__name__)


def run_minhash_benchmark(
    config: "Config",
    labels: dict[str, set[str]],
    id_to_core_id: dict[int, str],
    dataset: Dataset | None = None,
) -> tuple[dict, float]:
    """Run MinHash benchmark on the CORE dataset.

    Executes the MinHash deduplication pipeline, loads the resulting cluster
    assignments, converts them to pairwise predictions, and evaluates against
    ground truth labels.

    Parameters
    ----------
    config : Config
        MinHash algorithm configuration loaded from TOML.
    labels : dict[str, set[str]]
        Ground truth: mapping from core_id to set of duplicate core_ids.
    id_to_core_id : dict[int, str]
        Mapping from internal integer index to core_id string.
    dataset : Dataset, optional
        Preprocessed dataset. If provided, saves it to a temp location
        for the algorithm to load.

    Returns
    -------
    tuple[dict, float]
        (evaluation_metrics, elapsed_time_seconds)
    """
    from text_dedup.minhash import main as minhash_main

    timer = Timer()
    with timer("MinHash", enable_spin=False):
        if dataset is not None:
            disable_progress_bars()
            temp_path = Path(config.output.output_dir) / "temp_dataset"
            temp_path.mkdir(parents=True, exist_ok=True)
            dataset.save_to_disk(str(temp_path))

            original_read_args = config.input.read_arguments.copy()
            config.input.read_arguments = {"dataset_path": str(temp_path)}
            enable_progress_bars()
            minhash_main(config)

            shutil.rmtree(temp_path, ignore_errors=True)
            config.input.read_arguments = original_read_args
        else:
            minhash_main(config)

    output_dir = Path(config.output.output_dir)
    if config.output.save_clusters:
        with open(output_dir / "clusters.pickle", "rb") as f:
            cluster_mapping = pickle.load(f)  # noqa: S301
        predictions = clusters_to_predictions_minhash(cluster_mapping, id_to_core_id)
    else:
        predictions = {core_id: set() for core_id in labels}

    metrics = evaluate_predictions(labels, predictions)
    elapsed = timer.elapsed_times["MinHash"]
    logger.info("MinHash CORE benchmark completed in %.2fs", elapsed)
    return metrics, elapsed


def run_simhash_benchmark(
    config: "Config",
    labels: dict[str, set[str]],
    id_to_core_id: dict[int, str],
    dataset: Dataset | None = None,
) -> tuple[dict, float]:
    """Run SimHash benchmark on the CORE dataset.

    Executes the SimHash deduplication pipeline, loads the resulting cluster
    assignments, converts them to pairwise predictions, and evaluates against
    ground truth labels.

    Parameters
    ----------
    config : Config
        SimHash algorithm configuration loaded from TOML.
    labels : dict[str, set[str]]
        Ground truth: mapping from core_id to set of duplicate core_ids.
    id_to_core_id : dict[int, str]
        Mapping from internal integer index to core_id string.
    dataset : Dataset, optional
        Preprocessed dataset. If provided, saves it to a temp location
        for the algorithm to load.

    Returns
    -------
    tuple[dict, float]
        (evaluation_metrics, elapsed_time_seconds)
    """
    from text_dedup.simhash import main as simhash_main

    timer = Timer()
    with timer("SimHash", enable_spin=False):
        if dataset is not None:
            disable_progress_bars()
            temp_path = Path(config.output.output_dir) / "temp_dataset"
            temp_path.mkdir(parents=True, exist_ok=True)
            dataset.save_to_disk(str(temp_path))

            original_read_args = config.input.read_arguments.copy()
            config.input.read_arguments = {"dataset_path": str(temp_path)}
            enable_progress_bars()
            simhash_main(config)

            shutil.rmtree(temp_path, ignore_errors=True)
            config.input.read_arguments = original_read_args
        else:
            simhash_main(config)

    output_dir = Path(config.output.output_dir)
    if config.output.save_clusters:
        with open(output_dir / "clusters.pickle", "rb") as f:
            cluster_mapping = pickle.load(f)  # noqa: S301
        predictions = clusters_to_predictions_simhash(cluster_mapping, id_to_core_id)
    else:
        predictions = {core_id: set() for core_id in labels}

    metrics = evaluate_predictions(labels, predictions)
    elapsed = timer.elapsed_times["SimHash"]
    logger.info("SimHash CORE benchmark completed in %.2fs", elapsed)
    return metrics, elapsed
