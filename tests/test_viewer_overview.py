"""Streaming reductions must preserve extrema, statistics, and FFT frames."""

from __future__ import annotations

from concurrent.futures import CancelledError
from itertools import pairwise
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pytest
from zarr.core.array import Array

from sigmf_zarr.store import SigMFZarrStore
from sigmf_zarr.viewer import DatasetSource
from sigmf_zarr.viewer.overview import summarize_peaks, summarize_signal
from sigmf_zarr.viewer.windows import WindowFunction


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


@pytest.mark.parametrize("complex_signal", [False, True])
@pytest.mark.parametrize(
    "window_function",
    ["hann", "hamming", "blackman", "blackmanharris", "rectangular"],
)
def test_streaming_reduction_matches_full_signal(
    complex_signal: bool, window_function: WindowFunction
) -> None:
    """Arbitrary block boundaries must preserve all frames and source extrema.

    Args:
        complex_signal: Whether to include independent quadrature samples.
        window_function: Periodic window used by every complete FFT frame.
    """
    rng = np.random.default_rng(12)
    samples = rng.normal(size=2003)
    if complex_signal:
        samples = samples + 1j * rng.normal(size=2003)
    samples[1777] = 123
    summary = summarize_signal(
        np.split(samples, [17, 266, 1266]),
        len(samples),
        bins=13,
        fft_size=64,
        overlap=0.75,
        iq_points=57,
        window_function=window_function,
    )
    for index, (start, stop) in enumerate(
        zip(summary.edges[:-1], summary.edges[1:], strict=True)
    ):
        part = samples[start:stop]
        assert summary.minimum[index].real == part.real.min()
        assert summary.maximum[index].real == part.real.max()
        assert summary.minimum[index].imag == part.imag.min()
        assert summary.maximum[index].imag == part.imag.max()
        assert summary.peak[index] == np.abs(part).max()
    assert summary.mean_power == pytest.approx(np.mean(np.abs(samples) ** 2))
    assert summary.peak_magnitude == 123
    np.testing.assert_array_equal(
        summary.iq, samples[np.array([i * 2002 // 56 for i in range(57)])]
    )
    taper = {
        "hann": np.hanning(65)[:-1],
        "hamming": np.hamming(65)[:-1],
        "blackman": np.blackman(65)[:-1],
        # Expand cos(2*x) and cos(3*x) into a polynomial in cos(x), giving an
        # equivalent reference without calling the production window helper.
        "blackmanharris": np.polynomial.polynomial.polyval(
            np.cos(2 * np.pi * np.arange(64) / 64),
            [0.21747, -0.45325, 0.28256, -0.04672],
        ),
        "rectangular": np.ones(64),
    }[window_function]
    assert summary.window_function == window_function
    frames = np.lib.stride_tricks.sliding_window_view(samples, 64)[::16]
    power = (
        np.abs(
            np.fft.fftshift(np.fft.fft(frames * taper, axis=1), axes=1)
            / taper.sum()
        )
        ** 2
    )
    np.testing.assert_allclose(summary.spectrum, power.mean(axis=0))
    rows = (
        np.searchsorted(
            summary.frame_edges, np.arange(len(frames)) * 16 + 32, side="right"
        )
        - 1
    )
    for row in range(13):
        np.testing.assert_allclose(
            summary.power[row], power[rows == row].mean(axis=0)
        )
    for array in (
        summary.minimum,
        summary.maximum,
        summary.peak,
        summary.edges,
        summary.power,
        summary.spectrum,
        summary.iq,
    ):
        assert not array.flags.writeable


class SignalSettings(TypedDict, total=False):
    """Optional reduction settings passed to `summarize_signal`."""

    bins: int
    """Number of time bins in the overview."""
    fft_size: int
    """Number of samples in each Fourier transform."""
    overlap: float
    """Fraction of each frame shared with the next."""
    iq_points: int
    """Maximum number of I/Q points in the overview."""


def test_reduction_handles_invalid_frames_and_input() -> None:
    """Invalid frames must not poison valid spectral averages."""
    samples = np.ones(128)
    samples[1] = np.nan
    result = summarize_signal([samples], 128, bins=2, fft_size=64, overlap=0)
    assert np.isnan(result.power[0]).all()
    assert np.isfinite(result.power[1]).all()
    np.testing.assert_allclose(result.spectrum, result.power[1])
    assert np.isnan(result.mean_power)
    for blocks, count, message in (
        ([samples], 129, "Signal blocks do not match"),
        ([samples], 127, "Invalid signal block"),
        ([np.ones(65537)], 65537, "Invalid signal block"),
        ([np.ones((2, 3))], 6, "Invalid signal block"),
        ([np.ones(4), np.ones(4, dtype=complex)], 8, "must use consistent"),
    ):
        with pytest.raises(ValueError, match=message):
            summarize_signal(blocks, count)
    for settings, message in (
        (SignalSettings(bins=0), "Invalid bins"),
        (SignalSettings(fft_size=1), "Invalid fft_size"),
        (SignalSettings(fft_size=8193), "Invalid fft_size"),
        (SignalSettings(overlap=1), "Overlap must be between zero"),
        (SignalSettings(iq_points=0), "Invalid iq_points"),
    ):
        with pytest.raises(ValueError, match=message):
            summarize_signal([samples], 128, **settings)


def test_overview_reads_bounded_blocks_and_cancels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Long source reads must cover all samples in bounded, cancellable blocks.

    Args:
        tmp_path: Temporary store directory.
        monkeypatch: Array-read observer.
    """
    path = tmp_path / "long.zarr"
    store = SigMFZarrStore.create(path)
    recording = store.recordings.create(
        "long",
        batched=False,
        sample_dtype="complex64",
        sample_shape=(150000,),
        sample_axes=("time",),
    )
    recording.set_samples(np.full(150000, 3 + 4j, dtype=np.complex64))
    # Reads follow stored chunks, so each chunk is decoded once.
    chunk = int(recording.samples.chunks[0])
    assert 65536 < chunk < 140007
    source = DatasetSource(path)
    original = Array.__getitem__
    reads: list[slice] = []

    def observe(
        array: Array[Any], selection: Any, *args: Any, **kwargs: Any
    ) -> Any:
        """Record sample-array slices before delegating to Zarr.

        Args:
            array: Zarr array being accessed.
            selection: Slice or index requested from the array.
            *args: Positional arguments supplied by the caller.
            **kwargs: Keyword arguments supplied by the caller.

        Returns:
            Result of the requested array read.
        """
        if array.path.endswith("samples"):
            reads.append(selection[0])
        return original(array, selection, *args, **kwargs)

    monkeypatch.setattr(Array, "__getitem__", observe)
    result = source.read_overview("long", start=7, count=140000)
    assert reads == [
        slice(7, 8),
        slice(7, chunk),
        slice(chunk, 140007),
    ]
    assert result.context.start == 7
    assert result.context.samples.size == 0
    assert result.signal.count == 140000
    assert result.signal.mean_power == 25
    assert result.signal.peak_magnitude == 5
    assert result.signal.power.shape == (512, 256)
    reads.clear()
    with pytest.raises(CancelledError):
        source.read_overview(
            "long", count=140000, cancelled=lambda: len(reads) >= 2
        )
    assert reads == [slice(0, 1), slice(0, chunk)]
    with pytest.raises(IndexError):
        source.read_overview("long", start=100000, count=100000)
    reads.clear()
    peaks = source.read_peaks("long", start=7, count=140000)
    assert reads == [slice(7, chunk), slice(chunk, 140007)]
    np.testing.assert_array_equal(peaks, np.full(1024, 5))
    reads.clear()
    with pytest.raises(CancelledError):
        source.read_peaks("long", count=140000, cancelled=lambda: bool(reads))
    assert reads == [slice(0, chunk)]
    with pytest.raises(IndexError):
        source.read_peaks("long", start=100000, count=100000)
    with pytest.raises(ValueError, match="Peak count must be a positive"):
        source.read_peaks("long", count=0)


def test_capture_boundaries_exclude_fft_transients() -> None:
    """A phase jump between captures must not appear inside an FFT frame."""
    samples = np.repeat(np.array([1.0, -1.0]), 100)
    signal = summarize_signal(
        np.split(samples, [73, 129]), 200, fft_size=64, boundaries=(100,)
    )
    taper = np.hanning(65)[:-1]
    expected = np.abs(np.fft.fftshift(np.fft.fft(taper)) / taper.sum()) ** 2
    np.testing.assert_allclose(signal.spectrum, expected, atol=1e-20)
    assert signal.mean_power == 1
