"""Tests for complete-store validation and integrity CLI commands."""

from __future__ import annotations

from sigmf_zarr.validation import (
    ValidationIssue,
    ValidationReport,
)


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
