"""
Number of batch items processed at the same time (parallel batch mode).

Nodes that size their work by the free memory (e.g. PyTorch's automatic tile
size) divide their budget by this, since every worker needs its share.
"""

from __future__ import annotations

_workers = 1


def set_parallel_workers(n: int) -> None:
    global _workers  # noqa: PLW0603
    _workers = max(1, int(n))


def get_parallel_workers() -> int:
    return _workers


__all__ = ["get_parallel_workers", "set_parallel_workers"]
