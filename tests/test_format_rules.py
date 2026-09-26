"""Tests for format rules that creation, opening, and validation enforce."""

from __future__ import annotations

from pathlib import Path

import pytest

from sigmf_zarr.store import SigMFZarrStore
from sigmf_zarr.store._common import ZarrFormat
from sigmf_zarr.validation import ValidationReport, validate_store

FORMATS = pytest.mark.parametrize("zarr_format", [2, 3])
"""Run a test once for each physical Zarr format."""


def _issues(report: ValidationReport) -> list[tuple[str, str]]:
    """Return the paths and messages of a report.

    Args:
        report: Validation report.

    Returns:
        Issue paths paired with messages.
    """
    return [(issue.path, issue.message) for issue in report.issues]


def _remove_node_document(
    store_path: Path, path: str, zarr_format: int
) -> None:
    """Delete a node's metadata document but keep its other keys.

    Args:
        store_path: Store root.
        path: Node path relative to the root.
        zarr_format: Physical Zarr format.
    """
    document = "zarr.json" if zarr_format == 3 else ".zgroup"
    (store_path / path / document).unlink()
    (store_path / path / ".zattrs").unlink(missing_ok=True)


@FORMATS
@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
def test_validation_reports_orphan_prefixes(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Keys under a resource name without node metadata are reported.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, zarr_format=zarr_format)
    store.recordings.create("rec", sample_shape=(4,))
    store.recordings.create("gone", sample_shape=(4,))
    store.collections.create("col", recording_ids=["rec"])
    _remove_node_document(store_path, "recordings/gone", zarr_format)
    _remove_node_document(store_path, "collections/col", zarr_format)

    assert _issues(validate_store(store_path)) == [
        (
            "collections/col",
            "keys exist under this name, but it has no Zarr node metadata",
        ),
        (
            "recordings/gone",
            "keys exist under this name, but it has no Zarr node metadata",
        ),
    ]
