"""Sequential reads that decode each stored chunk once.

Zarr decodes a whole chunk to return any part of it. A loop that reads a long
array in fixed batches shorter than its chunks therefore decodes each chunk
once per batch, and the total cost grows with the square of the chunk length.
The helpers here align reads to chunk boundaries instead.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Protocol


class _ChunkedVector(Protocol):
    """One-dimensional array that supports contiguous slicing."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Array shape."""
        ...

    @property
    def chunks(self) -> tuple[int, ...]:
        """Stored chunk shape."""
        ...

    def __getitem__(self, selection: slice) -> Any:
        """Read a contiguous span.

        Args:
            selection: Slice or index requested from the array.

        Returns:
            Array values in the selected span.
        """
        ...


def chunk_spans(
    start: int, stop: int, chunk_length: int, minimum: int
) -> Iterator[tuple[int, int]]:
    """Split an interval into spans whose interior bounds are chunk-aligned.

    Every stored chunk that intersects the interval lies within exactly one
    span, so reading the spans in turn decodes each chunk once. Each span is at
    most the larger of one chunk and `minimum` rounded up to a whole number of
    chunks.

    Args:
        start: Inclusive start of the interval.
        stop: Exclusive end of the interval.
        chunk_length: Stored chunk length along the interval's axis.
        minimum: Preferred span length when chunks are shorter than it.

    Yields:
        Consecutive half-open spans that cover the interval.
    """
    chunk = max(chunk_length, 1)
    step = -(-max(minimum, 1) // chunk) * chunk
    position = start
    while position < stop:
        # Round down so that every later span starts on a chunk boundary.
        end = min(position // chunk * chunk + step, stop)
        yield position, end
        position = end


__all__ = ["chunk_spans"]
