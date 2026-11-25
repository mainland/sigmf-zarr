"""Remove only a path that still names an object this operation created."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path


def remove_if_same(
    path: Path,
    identity: os.stat_result,
    exc: BaseException,
    *,
    remove: Callable[[Path], None],
    kind: str,
) -> None:
    """Remove a created object without deleting a replacement at its path.

    A private directory in the target's parent holds the candidate while its
    identity is checked. A different object stays there, and its recovery path
    is added to the original exception.

    Args:
        path: Public path of the created object.
        identity: Its `lstat` result when created or published.
        exc: Original failure, which receives cleanup notes.
        remove: Removal operation for a file or directory.
        kind: Name of the object in cleanup messages.
    """
    try:
        current = path.lstat()
    except FileNotFoundError:
        return
    except OSError as cleanup_exc:
        exc.add_note(f"Could not inspect {kind} {str(path)!r}: {cleanup_exc}")
        return
    if not os.path.samestat(current, identity):
        return
    try:
        staging = Path(
            tempfile.mkdtemp(prefix=".sigmf-zarr-cleanup-", dir=path.parent)
        )
    except OSError as cleanup_exc:
        exc.add_note(
            f"Could not prepare cleanup of {kind} {str(path)!r}: {cleanup_exc}"
        )
        return
    held = staging / "target"
    try:
        try:
            path.rename(held)
        except FileNotFoundError:
            return
        except OSError as cleanup_exc:
            exc.add_note(
                f"Could not move {kind} {str(path)!r} for cleanup: "
                f"{cleanup_exc}"
            )
            return
        try:
            # The public path is free before the ownership check. Another
            # writer can create a target without cleanup touching it.
            if not os.path.samestat(held.lstat(), identity):
                exc.add_note(f"Retained a replacement {kind} at {str(held)!r}")
                return
            remove(held)
        except OSError as cleanup_exc:
            exc.add_note(
                f"Could not remove {kind} at {str(held)!r}: {cleanup_exc}"
            )
    finally:
        # A retained object keeps its private parent for recovery.
        with suppress(OSError):
            staging.rmdir()
