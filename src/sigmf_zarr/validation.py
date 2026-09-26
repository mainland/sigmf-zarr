"""Conformance validation for complete SigMF-Zarr stores."""

from __future__ import annotations

from dataclasses import dataclass

from sigmf_zarr._text import escape_text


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


__all__ = ["ValidationIssue", "ValidationReport"]
