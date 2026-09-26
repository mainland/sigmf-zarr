"""Bounded signal reduction with NumPy, independent of storage and GUIs."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from sigmf_zarr._dtype import _complex_from_iq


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


@dataclass(frozen=True)
class SignalOverview:
    """Reduced representation of a complete, contiguous signal interval."""

    count: int
    """Number of source samples represented."""

    edges: npt.NDArray[np.int64]
    """Time-bin edges relative to the beginning of the interval."""

    minimum: npt.NDArray[Any]
    """Per-bin component minima, with I and Q reduced independently."""

    maximum: npt.NDArray[Any]
    """Per-bin component maxima, with I and Q reduced independently."""

    peak: npt.NDArray[np.float64]
    """Per-bin peak magnitudes for timeline drawing."""

    iq: npt.NDArray[Any]
    """Uniformly selected original samples for an explicitly sampled I/Q
    view.
    """

    mean_power: float
    """Mean squared magnitude over all source samples."""

    peak_magnitude: float
    """Maximum magnitude over all source samples."""


def _validate_settings(count: int, bins: int, iq_points: int) -> None:
    """Validate bounded reduction settings.

    Args:
        count: Source sample count.
        bins: Number of time bins.
        iq_points: Retained sample count.

    Raises:
        ValueError: If any setting is invalid.
    """
    for name, value, lower, upper in (
        ("count", count, 2, np.iinfo(np.int64).max),
        ("bins", bins, 1, 1024),
        ("iq_points", iq_points, 1, 65536),
    ):
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"Invalid {name}")


def summarize_signal(
    blocks: Iterable[npt.NDArray[Any]],
    count: int,
    *,
    bins: int = 512,
    iq_points: int = 4096,
) -> SignalOverview:
    """Reduce consecutive blocks without loading the entire signal at once.

    Each source sample contributes to its time bin and the mean power.

    Args:
        blocks: Consecutive nonempty numeric vectors, at most 65536 samples
            each. All blocks must consistently be real or complex.
        count: Exact total sample count, at least two.
        bins: Maximum number of time bins, from 1 through 1024.
        iq_points: Maximum number of I/Q points, from 1 through 65536.

    Returns:
        Read-only reduced arrays and scalar metrics for the complete interval.

    Raises:
        ValueError: If settings, blocks, or the total sample count are invalid.
    """
    _validate_settings(count, bins, iq_points)
    bins = min(bins, count)
    # All coordinates are relative to the supplied interval. Integer division
    # keeps sample-bin boundaries exact even for very large sample counts.
    edges = np.array(
        [i * count // bins for i in range(bins + 1)], dtype=np.int64
    )
    # Plan I/Q decimation globally so changing read-block sizes cannot change
    # the displayed points. Include both endpoints when retaining two or more.
    positions = np.array(
        [
            i * (count - 1) // max(1, min(iq_points, count) - 1)
            for i in range(min(iq_points, count))
        ]
    )
    minimum = np.full((bins, 2), np.inf)
    maximum = np.full((bins, 2), -np.inf)
    peak = np.zeros(bins)
    iq: npt.NDArray[Any] = np.empty(len(positions), dtype=np.complex128)
    offset = 0
    total_power = 0.0
    is_complex: bool | None = None
    for block in blocks:
        block = np.asarray(block)
        if (
            block.ndim != 1
            or block.dtype.kind not in "iufc"
            or not len(block)
            or len(block) > 65536
            or offset + len(block) > count
        ):
            raise ValueError("Invalid signal block")
        complex_block = np.iscomplexobj(block)
        if is_complex is not None and complex_block != is_complex:
            raise ValueError(
                "Signal blocks must use consistent real/complex data"
            )
        is_complex = complex_block
        # Promote before magnitude and squaring to avoid integer overflow.
        block = block.astype(np.complex128 if is_complex else np.float64)
        magnitude = np.abs(block)
        with np.errstate(over="ignore", invalid="ignore"):
            total_power += float(np.sum(magnitude**2))
        # A block can partially cover several bins. Merge every overlapping
        # slice so extrema do not depend on storage or read-block boundaries.
        first = int(np.searchsorted(edges, offset, side="right") - 1)
        last = int(
            np.searchsorted(edges, offset + len(block) - 1, side="right")
        )
        for index in range(first, last):
            lo = max(0, int(edges[index]) - offset)
            hi = min(len(block), int(edges[index + 1]) - offset)
            part = block[lo:hi]
            minimum[index] = np.minimum(
                minimum[index], [part.real.min(), part.imag.min()]
            )
            maximum[index] = np.maximum(
                maximum[index], [part.real.max(), part.imag.max()]
            )
            peak[index] = np.maximum(peak[index], magnitude[lo:hi].max())
        lo, hi = np.searchsorted(positions, [offset, offset + len(block)])
        iq[lo:hi] = block[positions[lo:hi] - offset]
        offset += len(block)
    if offset != count:
        raise ValueError(
            "Signal blocks do not match the declared sample count"
        )
    if is_complex:
        lower = _complex_from_iq(minimum[:, 0], minimum[:, 1])
        upper = _complex_from_iq(maximum[:, 0], maximum[:, 1])
    else:
        lower = minimum[:, 0]
        upper = maximum[:, 0]
        iq = iq.real.copy()
    # Caches and GUI consumers share these arrays. Prevent rendering code from
    # mutating a summary that another view may reuse later.
    for array in (edges, lower, upper, peak, iq):
        array.setflags(write=False)
    return SignalOverview(
        count,
        edges,
        lower,
        upper,
        peak,
        iq,
        total_power / count,
        float(peak.max()),
    )
