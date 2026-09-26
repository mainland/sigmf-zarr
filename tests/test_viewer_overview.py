"""Streaming reductions must preserve extrema, statistics, and FFT frames."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from sigmf_zarr.viewer.overview import summarize_peaks


def test_peak_envelope_preserves_bursts_across_blocks() -> None:
    """Peak scans must retain short bursts without integer overflow."""
    samples = np.zeros(131075, dtype=np.int16)
    samples[65535:65538] = [-32768, 42, 31000]
    edges = np.array([i * len(samples) // 1024 for i in range(1025)])
    expected = np.array(
        [
            np.abs(samples[lo:hi].astype(float)).max()
            for lo, hi in pairwise(edges)
        ]
    )
    actual = summarize_peaks(np.split(samples, [65536, 131072]), len(samples))
    np.testing.assert_array_equal(actual, expected)
    assert actual.max() == 32768
    np.testing.assert_array_equal(
        summarize_peaks([np.array([3 + 4j])], 1), [5]
    )
    np.testing.assert_array_equal(
        summarize_peaks([np.array([np.nan, np.inf])], 2), [0, 0]
    )
    for blocks, count, bins, message in (
        ([], 1, 1, "Sample blocks do not match"),
        ([np.ones(3)], 2, 1, "Invalid sample block"),
        ([], 0, 1, "Count must be a positive"),
        ([], 1, 4097, "Bins must be between 1 and 4096"),
    ):
        with pytest.raises(ValueError, match=message):
            summarize_peaks(blocks, count, bins=bins)
