"""
Results display utilities.

Formats and prints benchmark results using Rich tables for clear,
readable console output.
"""

from rich.console import Console
from rich.table import Table


def print_core_results(results: dict[str, tuple[dict, float]]) -> None:
    """Print CORE benchmark results in a formatted table.

    Displays precision, recall for both duplicate and non-duplicate classes,
    macro F1 score, accuracy, and execution time for each algorithm.

    Parameters
    ----------
    results : dict[str, tuple[dict, float]]
        Mapping from algorithm name to (metrics_dict, elapsed_time).
    """
    console = Console()

    table = Table(title="Benchmark Results on pinecone/core-2020-05-10-deduplication")
    table.add_column("Algorithm", style="cyan", no_wrap=True)
    table.add_column("Precision (Dup)", justify="right")
    table.add_column("Recall (Dup)", justify="right")
    table.add_column("Precision (Non-Dup)", justify="right")
    table.add_column("Recall (Non-Dup)", justify="right")
    table.add_column("Macro F1 Score", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("Time", justify="right")

    for algo_name, (metrics, elapsed) in results.items():
        table.add_row(
            algo_name,
            f"{metrics['precision_duplicates']:.4f}",
            f"{metrics['recall_duplicates']:.4f}",
            f"{metrics['precision_non_duplicates']:.4f}",
            f"{metrics['recall_non_duplicates']:.4f}",
            f"{metrics['macro_f1']:.4f}",
            f"{metrics['accuracy']:.4f}",
            f"{elapsed:.2f}s",
        )

    console.print()
    console.print(table)


def print_news_results(results: dict[str, tuple[float, float]]) -> None:
    """Print NEWS-COPY benchmark results in a formatted table.

    Displays ARI score and execution time for each algorithm.

    Parameters
    ----------
    results : dict[str, tuple[float, float]]
        Mapping from algorithm name to (ARI_score, elapsed_time).
    """
    console = Console()

    table = Table(title="Benchmark Results on NEWS-COPY Dataset")
    table.add_column("Algorithm", style="cyan", no_wrap=True)
    table.add_column("ARI Score", justify="right")
    table.add_column("Time", justify="right")

    for algo_name, (ari, elapsed) in results.items():
        table.add_row(
            algo_name,
            f"{ari:.4f}",
            f"{elapsed:.2f}s",
        )

    console.print()
    console.print(table)
