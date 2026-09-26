"""Bounded signal reduction with NumPy, independent of storage and GUIs."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import numpy.typing as npt


def summarize_peaks(
    blocks: Iterable[npt.NDArray[Any]], count: int, *, bins: int = 1024
) -> npt.NDArray[np.float64]:
    """Reduce consecutive sample blocks to a bounded magnitude envelope.

    Every finite sample contributes to its bin. Empty or nonfinite bins have
    zero magnitude. No spectral analysis or metadata is required.

    Args:
        blocks: Consecutive numeric vectors of at most 65536 samples.
        count: Exact positive source sample count.
        bins: Maximum number of bins, from 1 through 4096.

    Returns:
        Peak magnitudes in uniformly spaced integer sample bins.

    Raises:
        ValueError: If settings or blocks are invalid or counts disagree.
    """
    if type(count) is not int or not 1 <= count <= np.iinfo(np.int64).max:
        raise ValueError("Count must be a positive int64 sample count")
    if type(bins) is not int or not 1 <= bins <= 4096:
        raise ValueError("Bins must be between 1 and 4096")
    bins = min(bins, count)
    # Plan edges in source coordinates so read-block boundaries do not change
    # bin membership. Python integer arithmetic avoids overflow in i * count.
    edges = np.array([i * count // bins for i in range(bins + 1)])
    peaks = np.zeros(bins, dtype=np.float64)
    offset = 0
    for block in blocks:
        block = np.asarray(block)
        if (
            block.ndim != 1
            or not 1 <= len(block) <= 65536
            or block.dtype.kind not in "iufc"
            or offset + len(block) > count
        ):
            raise ValueError("Invalid sample block")
        values = np.abs(
            block.astype(
                np.complex128 if np.iscomplexobj(block) else np.float64
            )
        )
        values[~np.isfinite(values)] = 0
        # Each block may cover only part of its first and last bins. Merge
        # those partial maxima with earlier blocks instead of replacing them.
        first = int(np.searchsorted(edges, offset, side="right") - 1)
        last = int(
            np.searchsorted(edges, offset + len(block) - 1, side="right")
        )
        for index in range(first, last):
            lo = max(0, int(edges[index]) - offset)
            hi = min(len(block), int(edges[index + 1]) - offset)
            peaks[index] = max(peaks[index], float(values[lo:hi].max()))
        offset += len(block)
    if offset != count:
        raise ValueError("Sample blocks do not match the declared count")
    peaks.setflags(write=False)
    return peaks
