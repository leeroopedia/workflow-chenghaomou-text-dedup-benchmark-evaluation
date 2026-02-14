#!/usr/bin/env python3
"""
Unified benchmark runner for text deduplication evaluation.

Evaluates MinHash and SimHash deduplication algorithms on the CORE and
NEWS-COPY benchmark datasets with standard quality metrics.

Usage:
    python scripts/run_benchmark.py --help
    python scripts/run_benchmark.py --dataset all --algorithms all
    python scripts/run_benchmark.py --dataset core --algorithms minhash
    python scripts/run_benchmark.py --dataset news --algorithms simhash
    python scripts/run_benchmark.py --dataset all --algorithms minhash,simhash
"""

import logging
import sys
from pathlib import Path

import typer

# Add project root to path so src/ is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loading import (
    load_core_dataset,
    load_news_dataset,
    prepare_core_ground_truth,
    prepare_news_ground_truth,
)
from src.evaluation.core_benchmark import (
    run_minhash_benchmark as run_core_minhash,
    run_simhash_benchmark as run_core_simhash,
)
from src.evaluation.news_benchmark import (
    run_minhash_benchmark as run_news_minhash,
    run_simhash_benchmark as run_news_simhash,
)
from src.utils.display import print_core_results, print_news_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(toml_path: Path) -> "Config":
    """Load a benchmark configuration from a TOML file.

    Parameters
    ----------
    toml_path : Path
        Path to the TOML configuration file.

    Returns
    -------
    Config
        Parsed configuration object.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    """
    if not toml_path.exists():
        raise FileNotFoundError(f"Config file not found: {toml_path}")

    from text_dedup.config.base import load_config_from_toml

    return load_config_from_toml(toml_path)


def run_core_benchmarks(
    algorithms: list[str], config_dir: Path
) -> dict[str, tuple[dict, float]]:
    """Run benchmarks on the CORE dataset.

    Parameters
    ----------
    algorithms : list[str]
        List of algorithms to evaluate ("minhash", "simhash").
    config_dir : Path
        Directory containing benchmark TOML config files.

    Returns
    -------
    dict[str, tuple[dict, float]]
        Results mapping algorithm name to (metrics, elapsed_time).
    """
    dataset = load_core_dataset()
    id_to_core_id, labels = prepare_core_ground_truth(dataset)

    results = {}

    if "minhash" in algorithms:
        config = load_config(config_dir / "core_minhash.toml")
        metrics, elapsed = run_core_minhash(config, labels, id_to_core_id, dataset=dataset)
        results["MinHash"] = (metrics, elapsed)

    if "simhash" in algorithms:
        config = load_config(config_dir / "core_simhash.toml")
        metrics, elapsed = run_core_simhash(config, labels, id_to_core_id, dataset=dataset)
        results["SimHash"] = (metrics, elapsed)

    return results


def run_news_benchmarks(
    algorithms: list[str], config_dir: Path
) -> dict[str, tuple[float, float]]:
    """Run benchmarks on the NEWS-COPY dataset.

    Parameters
    ----------
    algorithms : list[str]
        List of algorithms to evaluate ("minhash", "simhash").
    config_dir : Path
        Directory containing benchmark TOML config files.

    Returns
    -------
    dict[str, tuple[float, float]]
        Results mapping algorithm name to (ARI, elapsed_time).
    """
    dataset = load_news_dataset()
    ground_truth = prepare_news_ground_truth(dataset)

    results = {}

    if "minhash" in algorithms:
        config = load_config(config_dir / "news_minhash.toml")
        ari, elapsed = run_news_minhash(config, ground_truth, dataset=dataset)
        results["MinHash"] = (ari, elapsed)

    if "simhash" in algorithms:
        config = load_config(config_dir / "news_simhash.toml")
        ari, elapsed = run_news_simhash(config, ground_truth, dataset=dataset)
        results["SimHash"] = (ari, elapsed)

    return results


VALID_DATASETS = {"core", "news", "all"}
VALID_ALGORITHMS = {"minhash", "simhash"}


def main(
    dataset: str = typer.Option("all", help="Which dataset to benchmark: core, news, or all"),
    algorithms: str = typer.Option("all", help="Which algorithms to run: minhash, simhash, or all (comma-separated)"),
    config_dir: str = typer.Option(
        str(PROJECT_ROOT / "configs"),
        help="Path to directory containing benchmark TOML config files",
    ),
) -> None:
    """Run deduplication benchmark evaluation.

    Evaluates MinHash and/or SimHash on the CORE and/or NEWS-COPY benchmark
    datasets and prints formatted results tables to the console.
    """
    if dataset not in VALID_DATASETS:
        raise typer.BadParameter(f"Invalid dataset: {dataset}. Choose from: {VALID_DATASETS}")

    datasets = ["core", "news"] if dataset == "all" else [dataset]
    algo_list = sorted(VALID_ALGORITHMS) if algorithms == "all" else algorithms.split(",")

    for algo in algo_list:
        if algo not in VALID_ALGORITHMS:
            raise typer.BadParameter(f"Invalid algorithm: {algo}. Choose from: {VALID_ALGORITHMS}")

    config_path = Path(config_dir)
    logger.info("Starting benchmark evaluation")
    logger.info("Datasets: %s", datasets)
    logger.info("Algorithms: %s", algo_list)
    logger.info("Config directory: %s", config_path)

    if "core" in datasets:
        logger.info("Running CORE benchmarks...")
        core_results = run_core_benchmarks(algo_list, config_path)
        print_core_results(core_results)

    if "news" in datasets:
        logger.info("Running NEWS-COPY benchmarks...")
        news_results = run_news_benchmarks(algo_list, config_path)
        print_news_results(news_results)

    logger.info("Benchmark evaluation complete.")


if __name__ == "__main__":
    typer.run(main)
