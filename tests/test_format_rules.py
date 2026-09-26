"""Tests for format rules that creation, opening, and validation enforce."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import zarr
from zarr.errors import ZarrUserWarning

from sigmf_zarr.store import SigMFZarrStore
from sigmf_zarr.store._common import ZarrFormat
from sigmf_zarr.validation import ValidationReport, validate_store

FORMATS = pytest.mark.parametrize("zarr_format", [2, 3])
"""Run a test once for each physical Zarr format."""


def _consolidate(store_path: Path, *, path: str = "") -> None:
    """Write consolidated metadata as another Zarr tool would.

    Args:
        store_path: Store root.
        path: Group whose descendants to consolidate, relative to the root.
    """
    with warnings.catch_warnings():
        # Zarr warns that Zarr format 3 does not specify consolidation.
        warnings.simplefilter("ignore", ZarrUserWarning)
        zarr.consolidate_metadata(store_path, path=path)


def _issues(report: ValidationReport) -> list[tuple[str, str]]:
    """Return the paths and messages of a report.

    Args:
        report: Validation report.

    Returns:
        Issue paths paired with messages.
    """
    return [(issue.path, issue.message) for issue in report.issues]


def _metadata_document(store_path: Path, path: str, zarr_format: int) -> Path:
    """Return the file that holds a group's attributes.

    Args:
        store_path: Store root.
        path: Group path relative to the root.
        zarr_format: Physical Zarr format.

    Returns:
        Path of `zarr.json` or `.zattrs`.
    """
    return store_path / path / ("zarr.json" if zarr_format == 3 else ".zattrs")


def _edit_sample_rate(store_path: Path, zarr_format: int, rate: float) -> None:
    """Change `core:sample_rate` in a recording's own metadata document.

    Args:
        store_path: Store root.
        zarr_format: Physical Zarr format.
        rate: New sample rate.
    """
    document = _metadata_document(store_path, "recordings/rec", zarr_format)
    content = json.loads(document.read_text())
    attrs = content["attributes"] if zarr_format == 3 else content
    attrs["global"]["core:sample_rate"] = rate
    document.write_text(json.dumps(content))


def _hashed_store(store_path: Path, zarr_format: ZarrFormat) -> None:
    """Create a store with one batched recording and current hashes.

    Args:
        store_path: Store root.
        zarr_format: Physical Zarr format.
    """
    store = SigMFZarrStore.create(store_path, zarr_format=zarr_format)
    recording = store.recordings.create(
        "rec",
        sample_shape=(2, 4),
        batched=True,
        global_metadata={"core:sample_rate": 1.0},
    )
    recording.append_samples(np.ones((3, 2, 4), dtype=np.float32))
    store.update_integrity()


_CONSOLIDATED = (
    "group has consolidated metadata, which a SigMF-Zarr store must not "
    "contain"
)


@FORMATS
def test_consolidated_metadata_does_not_hide_tampering(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Reads use the node documents, and validation reports the copy.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store_path = tmp_path / "store.zarr"
    _hashed_store(store_path, zarr_format)
    _consolidate(store_path)
    _edit_sample_rate(store_path, zarr_format, 999.0)

    store = SigMFZarrStore.open(store_path, mode="r")

    assert store.recordings["rec"].global_metadata["core:sample_rate"] == 999.0
    assert store.verify_integrity() is False
    assert _issues(validate_store(store_path)) == [
        ("/", _CONSOLIDATED),
        ("recordings/rec", "integrity hashes do not match current content"),
    ]


@FORMATS
def test_consolidated_metadata_does_not_discard_writes(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Writes through a store with consolidated metadata stay visible.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store_path = tmp_path / "store.zarr"
    _hashed_store(store_path, zarr_format)
    _consolidate(store_path)

    store = SigMFZarrStore.open(store_path, mode="r+")
    recording = store.recordings["rec"]
    recording.append_samples(np.zeros((2, 2, 4), dtype=np.float32))
    recording.set_global_field("x:note", "written")
    store.update_integrity()

    assert len(recording) == 5
    reopened = SigMFZarrStore.open(store_path, mode="r").recordings["rec"]
    assert len(reopened) == 5
    assert reopened.global_metadata["x:note"] == "written"
    assert reopened.verify_integrity() is True


def test_nested_consolidated_metadata_is_ignored(tmp_path: Path) -> None:
    """A child group's consolidated copy does not hide its descendants.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store_path = tmp_path / "store.zarr"
    _hashed_store(store_path, 3)
    _consolidate(store_path, path="recordings")
    _edit_sample_rate(store_path, 3, 999.0)

    store = SigMFZarrStore.open(store_path, mode="r")

    assert store.recordings["rec"].global_metadata["core:sample_rate"] == 999.0
    assert store.verify_integrity() is False
    assert _issues(validate_store(store_path)) == [
        ("recordings", _CONSOLIDATED),
        ("recordings/rec", "integrity hashes do not match current content"),
    ]
