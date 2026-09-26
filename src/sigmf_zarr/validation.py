"""Conformance validation for complete SigMF-Zarr stores."""

from __future__ import annotations

import os
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

from sigmf_zarr._text import escape_text
from sigmf_zarr.store import SigMFZarrStore
from sigmf_zarr.store._backend import backend_store
from sigmf_zarr.store._common import (
    store_location,
)
from sigmf_zarr.store._local import backend_local_root


@dataclass(frozen=True)
class ValidationIssue:
    """One validation failure at a logical store path."""

    path: str
    """Logical Zarr path associated with the failure."""

    message: str
    """Human-readable failure description."""

    def as_dict(self) -> dict[str, str]:
        """Return a JSON-compatible representation.

        Returns:
            Dictionary containing the issue path and message.
        """
        return {"path": self.path, "message": self.message}


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating one complete store."""

    issues: tuple[ValidationIssue, ...]
    """Validation failures in deterministic path order."""

    recordings_checked: int
    """Number of recording groups inspected."""

    collections_checked: int
    """Number of collection groups inspected."""

    indexes_checked: int
    """Number of recording and store indexes inspected."""

    @property
    def valid(self) -> bool:
        """Return whether no validation failures were found.

        Returns:
            True when the store conforms to all requested checks.
        """
        return not self.issues

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-compatible report.

        Returns:
            Stable validation summary and issue list.
        """
        return {
            "valid": self.valid,
            "recordings_checked": self.recordings_checked,
            "collections_checked": self.collections_checked,
            "indexes_checked": self.indexes_checked,
            "issues": [issue.as_dict() for issue in self.issues],
        }

    def format(self) -> str:
        """Return a human-readable validation report.

        Returns:
            Multiline validation summary.
        """
        summary = (
            f"valid={self.valid!r}, recordings={self.recordings_checked}, "
            f"collections={self.collections_checked}, "
            f"indexes={self.indexes_checked}"
        )
        if self.valid:
            return summary
        # Paths and messages can quote untrusted names and metadata.
        details = [
            escape_text(f"{issue.path}: {issue.message}")
            for issue in self.issues
        ]
        return "\n".join((summary, *details))


def _local_file_issues(root: Path) -> list[ValidationIssue]:
    """Report entries below a local store root that are unsafe to read.

    The walk uses `lstat` information only and never follows a link or opens a
    file. Zarr follows symbolic links, so a writable open could modify or
    delete files outside the store, and reading a FIFO or device can block or
    never end. Zarr also resolves keys inside a directory that cannot be
    listed, so a link hidden there would go unreported.

    Args:
        root: Local store root. A root that the caller names through a symbolic
            link is followed.

    Returns:
        One issue for each symbolic link, each entry that is neither a regular
        file nor a directory, and each directory that cannot be listed. None
        when `root` is not a directory.
    """
    if not root.is_dir():
        return []
    issues = []
    pending = [""]
    while pending:
        relative = pending.pop()
        try:
            with os.scandir(root / relative) as listing:
                entries = sorted(listing, key=lambda entry: entry.name)
        except OSError as exc:
            issues.append(
                ValidationIssue(
                    relative or "/",
                    f"directory cannot be listed: {exc.strerror or exc}",
                )
            )
            continue
        for entry in entries:
            path = f"{relative}/{entry.name}" if relative else entry.name
            try:
                if entry.is_symlink():
                    message = "symbolic link below the store root"
                elif entry.is_dir(follow_symlinks=False):
                    pending.append(path)
                    continue
                elif entry.is_file(follow_symlinks=False):
                    continue
                else:
                    message = (
                        "neither a regular file nor a directory below the "
                        "store root"
                    )
            except OSError as exc:
                message = f"cannot be inspected: {exc.strerror or exc}"
            issues.append(ValidationIssue(path, message))
    return issues


def validate_store(
    store_or_path: SigMFZarrStore | str | PathLike[str],
) -> ValidationReport:
    """Inspect a store and report problems in deterministic path order.

    Before reading a local store, validation walks it without following links
    and reports every symbolic link, every entry that is neither a regular file
    nor a directory, such as a FIFO or device, and every directory that cannot
    be listed. If it finds any, it reads no content and reports only those
    entries. A store opened through an fsspec local file system, as in
    `local:///data/a.zarr`, is a local store.

    This operation raises `ValueError` if the root is not a SigMF-Zarr store.

    This operation raises `OSError` if the root store cannot be read.

    Args:
        store_or_path: An open store, a local path, or a store URL.

    Returns:
        Issues found while checking the store.
    """
    backend = (
        store_or_path._group.store_path
        if isinstance(store_or_path, SigMFZarrStore)
        else backend_store(
            store_location(store_or_path), read_only=True, storage_options=None
        )
    )
    local_root = backend_local_root(backend)
    if local_root is not None:
        file_issues = _local_file_issues(local_root)
        if file_issues:
            # Reading content could block, exhaust memory, or follow a link out
            # of the store.
            return ValidationReport(
                issues=tuple(
                    sorted(
                        file_issues,
                        key=lambda issue: (issue.path, issue.message),
                    )
                ),
                recordings_checked=0,
                collections_checked=0,
                indexes_checked=0,
            )
    if not isinstance(store_or_path, SigMFZarrStore):
        with SigMFZarrStore.open(backend, mode="r"):
            pass
    return ValidationReport((), 0, 0, 0)


__all__ = ["ValidationIssue", "ValidationReport", "validate_store"]
