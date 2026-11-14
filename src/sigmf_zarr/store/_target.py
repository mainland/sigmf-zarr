"""Classify what a store target holds before a store replaces it."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import zarr
from zarr.abc.store import Store
from zarr.core.sync import sync
from zarr.storage import FsspecStore, LocalStore, StoreLike, StorePath

from sigmf_zarr.store._common import SCHEMA_NAME
from sigmf_zarr.store._local import backend_local_root

type TargetKind = Literal["empty", "sigmf-zarr", "other"]
"""What a target holds.

`"empty"` is an absent or empty target. `"sigmf-zarr"` is a root group with
the SigMF-Zarr schema name, of any schema version. `"other"` is any other
content, including a Zarr hierarchy of another tool.
"""


def classify_target(
    target: StoreLike | str | Path | None,
    storage_options: dict[str, Any] | None = None,
) -> TargetKind:
    """Classify the content at the root of a store target.

    A regular file at a local store root counts as other content. For directory
    stores and other backends, the Zarr store interface reads the target.

    Args:
        target: Zarr store backend, local path, or store URL. `None` names a
            new in-memory store.
        storage_options: Optional backend-specific storage options for a URL.

    Returns:
        The kind of content that the target holds.
    """
    if target is None:
        return "empty"
    local = backend_local_root(target)
    if local is not None:
        if local.exists() and not local.is_dir():
            return "other"
        if isinstance(target, str):
            target = local
    if isinstance(target, str) and urlparse(target).scheme == "memory":
        return _classify_memory_url(target)
    if _is_empty(target, storage_options):
        return "empty"
    if _has_schema_name(target, storage_options):
        return "sigmf-zarr"
    return "other"


def _classify_memory_url(url: str) -> TargetKind:
    """Classify a `memory://` URL through the store that Zarr opens for it.

    Zarr opens a memory URL as a managed memory store in some releases and
    through fsspec in others, and the choice is not public. Opening the root
    group lets Zarr choose. A store without a root group counts as empty, even
    when it holds other keys.

    Args:
        url: Memory store URL.

    Returns:
        The kind of content that the URL names.
    """
    try:
        group = zarr.open_group(url, mode="r", use_consolidated=False)
    except FileNotFoundError:
        return "empty"
    if group.attrs.get("schema_name") == SCHEMA_NAME:
        return "sigmf-zarr"
    return "other"


def _is_empty(
    target: StoreLike | str | Path, storage_options: dict[str, Any] | None
) -> bool:
    """Return whether a target holds no entries.

    Args:
        target: Zarr store backend, local path, or store URL.
        storage_options: Optional backend-specific storage options.

    Returns:
        Whether the target is absent or empty.
    """
    if isinstance(target, Path):
        return sync(LocalStore(target, read_only=True).is_empty(""))
    if isinstance(target, str):
        url_store = FsspecStore.from_url(
            target, storage_options=storage_options, read_only=True
        )
        return sync(url_store.is_empty(""))
    if isinstance(target, Store):
        return sync(target.is_empty(""))
    if isinstance(target, StorePath):
        return sync(target.store.is_empty(target.path))
    return not target


def _has_schema_name(
    target: StoreLike | str | Path, storage_options: dict[str, Any] | None
) -> bool:
    """Return whether the root group carries the SigMF-Zarr schema name.

    Args:
        target: Zarr store backend, local path, or store URL.
        storage_options: Optional backend-specific storage options.

    Returns:
        Whether the root group is marked as SigMF-Zarr. A missing, unreadable,
        or malformed root group is not.
    """
    try:
        group = zarr.open_group(
            target,
            mode="r",
            storage_options=storage_options,
            use_consolidated=False,
        )
        return group.attrs.get("schema_name") == SCHEMA_NAME
    except (OSError, ValueError, TypeError, KeyError):
        return False
