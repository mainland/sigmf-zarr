"""Tests for SigMF-Zarr-native logical integrity hashes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sigmf_zarr.store import SigMFZarrStore, ZarrFormat


def _create_hashed_store(
    tmp_path: Path, *, zarr_format: ZarrFormat
) -> SigMFZarrStore:
    """Create one small store with all internal hashes populated.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.

    Returns:
        Created and hashed store.
    """
    store = SigMFZarrStore.create(
        tmp_path / f"store-v{zarr_format}.zarr",
        overwrite=True,
        zarr_format=zarr_format,
    )
    recording = store.recordings.create(
        "rec",
        batched=False,
        sample_shape=(2, 4),
        sample_axes=("iq", "time"),
        global_metadata={"core:datatype": "cf32_le"},
    )
    recording.set_samples(np.arange(8, dtype=np.float32).reshape(2, 4))
    recording.add_index(
        "quality",
        np.arange(4, dtype=np.int16),
        axis="time",
        field="test:quality",
    )
    store.collections.create(
        "all",
        metadata={"core:description": "all recordings"},
        recording_ids=("rec",),
    )
    store.update_integrity()
    return store


def test_internal_hashes_are_independent_of_zarr_format(
    tmp_path: Path,
) -> None:
    """Logical hashes should match across Zarr formats 2 and 3.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    zarr_formats: tuple[ZarrFormat, ZarrFormat] = (2, 3)
    stores = [
        _create_hashed_store(tmp_path, zarr_format=zarr_format)
        for zarr_format in zarr_formats
    ]
    recordings = [store.recordings.open("rec") for store in stores]
    collections = [store.collections.open("all") for store in stores]

    assert recordings[0].sample_sha512 == recordings[1].sample_sha512
    assert recordings[0].metadata_sha512 == recordings[1].metadata_sha512
    assert collections[0].metadata_sha512 == collections[1].metadata_sha512
    assert stores[0].metadata_sha512 == stores[1].metadata_sha512
    assert all(store.verify_integrity() for store in stores)
