"""
NEWS-COPY dataset benchmark runner.

Evaluates MinHash and SimHash deduplication algorithms on the
chenghao/NEWS-COPY-eval dataset using Adjusted Rand Index (ARI)
to measure clustering quality.
"""

import logging
import pickle
import shutil
from pathlib import Path

from datasets import Dataset, disable_progress_bars
from huggingface_hub.utils.tqdm import enable_progress_bars

from src.evaluation.metrics import evaluate_clustering
from src.utils.timer import Timer

logger = logging.getLogger(__name__)


def run_minhash_benchmark(
    config: "Config",
    ground_truth: list[int],
    dataset: Dataset | None = None,
) -> tuple[float, float]:
    """Run MinHash benchmark on the NEWS-COPY dataset.

    Executes the MinHash deduplication pipeline and evaluates the
    resulting clusters against ground truth using ARI.

    Parameters
    ----------
    config : Config
        MinHash algorithm configuration loaded from TOML.
    ground_truth : list[int]
        Ground truth cluster labels, one per document.
    dataset : Dataset, optional
        Preprocessed dataset. If provided, saves it to a temp location
        for the algorithm to load.

    Returns
    -------
    tuple[float, float]
        (ARI_score, elapsed_time_seconds)
    """
    from text_dedup.minhash import main as minhash_main

    timer = Timer()
    with timer("MinHash"):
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
    else:
        cluster_mapping = {i: i for i in range(len(ground_truth))}

    ari = evaluate_clustering(ground_truth, cluster_mapping)
    elapsed = timer.elapsed_times["MinHash"]
    logger.info("MinHash NEWS-COPY benchmark: ARI=%.4f, time=%.2fs", ari, elapsed)
    return ari, elapsed


def run_simhash_benchmark(
    config: "Config",
    ground_truth: list[int],
    dataset: Dataset | None = None,
) -> tuple[float, float]:
    """Run SimHash benchmark on the NEWS-COPY dataset.

    Executes the SimHash deduplication pipeline and evaluates the
    resulting clusters against ground truth using ARI.

    Parameters
    ----------
    config : Config
        SimHash algorithm configuration loaded from TOML.
    ground_truth : list[int]
        Ground truth cluster labels, one per document.
    dataset : Dataset, optional
        Preprocessed dataset. If provided, saves it to a temp location
        for the algorithm to load.

    Returns
    -------
    tuple[float, float]
        (ARI_score, elapsed_time_seconds)
    """
    from text_dedup.simhash import main as simhash_main

    timer = Timer()
    with timer("SimHash"):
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
    else:
        cluster_mapping = {i: i for i in range(len(ground_truth))}

    ari = evaluate_clustering(ground_truth, cluster_mapping)
    elapsed = timer.elapsed_times["SimHash"]
    logger.info("SimHash NEWS-COPY benchmark: ARI=%.4f, time=%.2fs", ari, elapsed)
    return ari, elapsed
