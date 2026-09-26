"""Identify the local directory addressed by a Zarr store URL."""

from pathlib import Path

from zarr.storage import (
    FsspecStore,
    LocalStore,
    StoreLike,
    StorePath,
    WrapperStore,
)
from zarr.storage._utils import parse_store_url

LOCAL_PROTOCOLS = frozenset({"file", "local"})
"""Fsspec protocols of the local file system."""

CACHING_PROTOCOLS = frozenset(
    {"blockcache", "cached", "filecache", "simplecache"}
)
"""Fsspec protocols that cache another file system without changing paths."""


def _protocols(fs: object) -> frozenset[str]:
    """Return the protocol names of an fsspec file system.

    Args:
        fs: Fsspec file system.

    Returns:
        Protocol names, which fsspec gives as a string or a tuple.
    """
    protocol = getattr(fs, "protocol", ())
    if isinstance(protocol, str):
        return frozenset({protocol})
    return frozenset(name for name in protocol if isinstance(name, str))


def backend_local_root(backend: StoreLike | None) -> Path | None:
    """Identify the directory holding a resolved backend's store keys.

    Args:
        backend: Backend descriptor or a path within an open store.

    Returns:
        The local data directory, or `None` for other storage.
    """
    if isinstance(backend, Path):
        return backend
    if isinstance(backend, str):
        parsed = parse_store_url(backend)
        return Path(parsed.path) if parsed.scheme in ("", "file") else None
    if isinstance(backend, StorePath):
        root = backend_local_root(backend.store)
        return root / backend.path if root is not None else None
    while isinstance(backend, WrapperStore):
        backend = backend._store
    if isinstance(backend, LocalStore):
        return Path(backend.root)
    if isinstance(backend, FsspecStore) and _has_local_data(backend):
        return Path(backend.path)
    return None


def _has_local_data(backend: FsspecStore) -> bool:
    """Check the filesystem holding the data behind a cache or async adapter.

    Args:
        backend: Resolved fsspec store.

    Returns:
        Whether the underlying filesystem uses the local file protocol.
    """
    fs: object = backend.fs
    # Zarr wraps a synchronous file system for asynchronous use, and a caching
    # file system wraps the file system that holds the data.
    while True:
        wrapped = getattr(fs, "sync_fs", None)
        if wrapped is None and _protocols(fs) & CACHING_PROTOCOLS:
            wrapped = getattr(fs, "fs", None)
        if wrapped is None:
            break
        fs = wrapped
    return bool(_protocols(fs) & LOCAL_PROTOCOLS)
