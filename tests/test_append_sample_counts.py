"""Unbatched length changes keep an explicit last-capture count current."""

from pathlib import Path

import numpy as np
import pytest

from sigmf_zarr.store import SigMFRecording, SigMFZarrStore


def _create(store: SigMFZarrStore) -> SigMFRecording:
    """Create an unbatched recording whose capture has an explicit count.

    Args:
        store: Store that receives the recording.

    Returns:
        Recording with eight samples and one counted capture.
    """
    recording = store.recordings.create(
        "rec",
        sample_shape=(8,),
        sample_axes=("time",),
        captures=[{"core:sample_start": 0, "core:sample_count": 8}],
    )
    recording.set_samples(np.arange(8, dtype=np.float32))
    return recording


def test_append_without_capture_rejects_counted_capture(
    tmp_path: Path,
) -> None:
    """Reject an append that would stale the last capture count.

    Args:
        tmp_path: Temporary directory fixture.
    """
    with SigMFZarrStore.create(tmp_path / "store.zarr") as store:
        recording = _create(store)
        captures = recording.captures
        with pytest.raises(ValueError, match=r"Pass capture="):
            recording.append_samples(np.ones(4, dtype=np.float32))
        assert recording.sample_count == 8
        assert recording.captures == captures
        assert recording.samples[:].tolist() == list(range(8))


def test_append_with_capture_extends_counted_recording(
    tmp_path: Path,
) -> None:
    """Accept an append that passes a capture for the new segment.

    Args:
        tmp_path: Temporary directory fixture.
    """
    with SigMFZarrStore.create(tmp_path / "store.zarr") as store:
        recording = _create(store)
        recording.append_samples(
            np.ones(4, dtype=np.float32), capture={"core:frequency": 1.0}
        )
        assert recording.sample_count == 12
        assert recording.captures[-1]["core:sample_start"] == 8


def test_append_without_count_needs_no_capture(tmp_path: Path) -> None:
    """Allow a plain append when the last capture has no count.

    Args:
        tmp_path: Temporary directory fixture.
    """
    with SigMFZarrStore.create(tmp_path / "store.zarr") as store:
        recording = store.recordings.create(
            "rec",
            sample_shape=(8,),
            sample_axes=("time",),
            captures=[{"core:sample_start": 0}],
        )
        recording.append_samples(np.ones(4, dtype=np.float32))
        assert recording.sample_count == 12


def test_set_samples_length_change_rejects_counted_capture(
    tmp_path: Path,
) -> None:
    """Reject a time length change but allow a same-length rewrite.

    Args:
        tmp_path: Temporary directory fixture.
    """
    with SigMFZarrStore.create(tmp_path / "store.zarr") as store:
        recording = _create(store)
        with pytest.raises(ValueError, match="core:sample_count"):
            recording.set_samples(np.zeros(12, dtype=np.float32))
        assert recording.sample_count == 8
        recording.set_samples(np.zeros(8, dtype=np.float32))
        assert recording.samples[:].tolist() == [0.0] * 8
