"""
Timer utility for measuring benchmark execution time.

Provides a context-manager based timer with optional Rich spinner display
for tracking and reporting algorithm execution durations.
"""

import time
from types import TracebackType
from typing import Any

from rich.progress import Progress, TaskID


class TimerContext:
    """Context manager that measures elapsed time for a named operation.

    Parameters
    ----------
    timer : Timer
        Parent Timer instance to record elapsed time.
    name : str
        Name of the operation being timed.
    enable_spin : bool
        Whether to show a Rich spinner during execution.
    """

    def __init__(self, timer: "Timer", name: str, enable_spin: bool = True):
        self.timer = timer
        self.name = name
        self.start_time: float | None = None
        self.enable_spin = enable_spin
        self.spinner = Progress(transient=True)
        self.task: TaskID | None = None

    def __enter__(self) -> None:
        self.start_time = time.perf_counter()
        if self.enable_spin:
            self.spinner.start()
            self.task = self.spinner.add_task(self.name, total=None)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_value is not None:
            raise exc_value
        if self.start_time is None:
            raise RuntimeError("Timer was not started")
        self.timer.elapsed_times[self.name] = time.perf_counter() - self.start_time
        if self.enable_spin:
            self.spinner.stop()


class Timer:
    """Accumulates elapsed times for multiple named operations.

    Usage
    -----
    >>> timer = Timer()
    >>> with timer("my_operation"):
    ...     do_work()
    >>> print(timer.elapsed_times["my_operation"])
    """

    def __init__(self) -> None:
        self.elapsed_times: dict[str, float] = {}

    def __call__(self, name: str, enable_spin: bool = True) -> TimerContext:
        return TimerContext(self, name, enable_spin=enable_spin)

    def report(self, additional_info: dict[str, Any] | None = None) -> str:
        """Generate a formatted timing report.

        Parameters
        ----------
        additional_info : dict, optional
            Extra key-value pairs to include in the report.

        Returns
        -------
        str
            Formatted report string.
        """
        lines = []
        total = sum(self.elapsed_times.values())
        for name, elapsed in self.elapsed_times.items():
            pct = elapsed / total * 100 if total > 0 else 0
            lines.append(f"  {name}: {elapsed:.2f}s ({pct:.1f}%)")

        if additional_info:
            for key, value in additional_info.items():
                lines.append(f"  {key}: {value}")

        return "\n".join(lines)
