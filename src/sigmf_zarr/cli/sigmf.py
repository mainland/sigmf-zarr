"""Import and export SigMF files and archives."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

ImportFormat = Literal["auto", "sigmf", "sigmf-archive"]
"""Supported import format selectors."""


def detect_import_format(
    source: Path,
    requested_format: ImportFormat,
    *,
    archive: bool,
) -> ImportFormat:
    """Resolve the import format from flags and the input path.

    Args:
        source: Source input path.
        requested_format: User-requested import format.
        archive: Whether the archive flag was provided.

    Returns:
        Resolved import format.

    Raises:
        ValueError: If the format cannot be inferred from the path.
    """
    if requested_format != "auto":
        return "sigmf-archive" if archive else requested_format
    if archive or source.suffix == ".sigmf":
        return "sigmf-archive"
    if source.suffix == ".sigmf-meta":
        return "sigmf"
    raise ValueError(
        "Could not infer import format from source path. "
        "Pass --format explicitly for SigMF input. See "
        "'sigmf-zarr import --help' for other importers."
    )
