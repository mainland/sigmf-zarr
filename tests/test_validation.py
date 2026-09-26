"""Tests for complete-store validation and integrity CLI commands."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sigmf_zarr.store import SigMFZarrStore
from sigmf_zarr.validation import (
    ValidationIssue,
    ValidationReport,
    validate_store,
)


def test_validation_walk_uses_zarr_file_url_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Walk the directory behind a local URL before validating the store.

    Args:
        tmp_path: Temporary working directory.
        monkeypatch: Select the base directory for authority-bearing URLs.
    """
    import sigmf_zarr.validation as validation

    monkeypatch.chdir(tmp_path)
    path = Path("data%20set")
    with SigMFZarrStore.create(path):
        pass
    url = "file://host/data%20set?query#fragment"
    visited = []
    walk = validation._local_file_issues

    def record_walk(
        root: Path,
    ) -> list[validation.ValidationIssue]:
        """Record each directory the public validator inspects.

        Args:
            root: Directory passed to the validator.

        Returns:
            Validation issues returned by the directory walk.
        """
        visited.append(root.resolve())
        return walk(root)

    monkeypatch.setattr(validation, "_local_file_issues", record_walk)
    assert validate_store(url).valid
    with SigMFZarrStore.open(url) as store:
        assert validate_store(store).valid
    assert visited == [path.resolve(), path.resolve()]


def _validation_store(tmp_path: Path) -> tuple[object, SigMFZarrStore]:
    """Create a small conforming store for validation tests.

    Args:
        tmp_path: Pytest temporary path fixture.

    Returns:
        Store path and opened writable store.
    """
    store_path = tmp_path / "validation.zarr"
    store = SigMFZarrStore.create(store_path, overwrite=True)
    # One chunk holds the whole sample array, so tests of the read limit see
    # only the logical array size.
    recording = store.recordings.create(
        "rec",
        sample_shape=(4,),
        sample_axes=("time",),
        global_metadata={"core:datatype": "rf32_le"},
        sample_chunks=(4,),
    )
    recording.set_samples(np.arange(4, dtype=np.float32))
    recording.add_index(
        "quality",
        np.arange(4, dtype=np.int8),
        axis="time",
        field="test:quality",
    )
    store.update_integrity()
    return store_path, store


def test_report_format_escapes_control_characters() -> None:
    """Formatted issue paths and messages contain no control characters."""
    report = ValidationReport(
        issues=(ValidationIssue("recordings/a\x1b[2K", "bad\r\x07\u202e"),),
        recordings_checked=1,
        collections_checked=0,
        indexes_checked=0,
    )
    lines = report.format().split("\n")
    assert lines[1] == "recordings/a\\x1b[2K: bad\\r\\x07\\u202e"


# Zarr format 3 cannot represent a null string fill value.


def test_validation_reports_symbolic_links(tmp_path: Path) -> None:
    """Links planted below a local store root are reported, not followed.

    A writable open would write chunks through the linked directory.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    _validation_store(tmp_path)
    store_path = tmp_path / "validation.zarr"
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "notes.txt").write_text("keep")
    chunks = store_path / "recordings" / "rec" / "samples" / "c"
    chunks.rename(victim / "c")
    chunks.symlink_to(victim / "c", target_is_directory=True)
    document = store_path / "indexes" / "zarr.json"
    document.rename(victim / "zarr.json")
    document.symlink_to(victim / "zarr.json")

    report = validate_store(store_path)

    assert [(issue.path, issue.message) for issue in report.issues] == [
        ("indexes/zarr.json", "symbolic link below the store root"),
        ("recordings/rec/samples/c", "symbolic link below the store root"),
    ]
