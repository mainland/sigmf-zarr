"""Store backends whose remote failures surface as `OSError`."""

from __future__ import annotations

import re
from collections.abc import AsyncGenerator, AsyncIterator, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from zarr.storage import FsspecStore, WrapperStore

if TYPE_CHECKING:
    from collections.abc import Iterator

    from zarr.abc.buffer import Buffer
    from zarr.abc.store import ByteRequest
    from zarr.core.buffer import BufferPrototype

_PASS_THROUGH: tuple[type[Exception], ...] = (
    OSError,
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
    NameError,
    ArithmeticError,
    RuntimeError,
    MemoryError,
    AssertionError,
)
"""Built-in error classes that cross the backend boundary unchanged.

`OSError` is the boundary's own result. The other classes indicate a
programming error or a condition that callers already handle, such as a
`ValueError` for an invalid request. `RuntimeError` includes
`NotImplementedError` and `RecursionError`. Every other `Exception` is a
library-specific failure, such as an `aiohttp` response error or a missing
credential, and becomes `OSError`.
"""

_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
"""First protocol of a store URL, as in `s3` or `simplecache`."""


@contextmanager
def _translated() -> Iterator[None]:
    """Re-raise a remote library failure as `OSError`.

    An exception of a class in `_PASS_THROUGH` propagates unchanged. Any other
    `Exception` becomes an `OSError` that chains it. Exceptions that do not
    derive from `Exception`, such as `KeyboardInterrupt` and
    `asyncio.CancelledError`, are not caught.

    Yields:
        Nothing.

    Raises:
        OSError: If the body raises a remote library failure.
    """  # pydoclint noqa: DOC503
    try:
        yield
    except _PASS_THROUGH:
        raise
    except Exception as exc:
        raise OSError(f"{type(exc).__name__}: {exc}") from exc


def _require_protocols(location: str) -> None:
    """Check that the backend package of every chained protocol imports.

    Args:
        location: Store URL, possibly a chain such as
            `simplecache::s3://bucket/store.zarr`.

    Raises:
        OSError: If fsspec cannot import the package for a protocol.
    """
    try:
        import fsspec
    except ImportError:
        # Zarr reports the missing package when it opens the backend.
        return

    for segment in location.split("::"):
        protocol = segment.split("://", 1)[0].strip()
        if not protocol:
            continue
        try:
            fsspec.get_filesystem_class(protocol)
        except ImportError as exc:
            raise OSError(
                f"store backend for {protocol!r} is unavailable: {exc}"
            ) from exc
        except ValueError:
            # An unknown protocol is the caller's input error. Zarr and fsspec
            # report it with their own message.
            return


async def _translated_keys(keys: AsyncIterator[str]) -> AsyncIterator[str]:
    """Yield listed keys, translating remote library failures.

    Args:
        keys: Keys listed by the wrapped store.

    Yields:
        Each listed key.
    """
    with _translated():
        async for key in keys:
            yield key


class OSErrorStore(WrapperStore[FsspecStore]):
    """Fsspec store whose remote library failures raise `OSError`.

    Callers then handle a failed remote read like a failed local read, without
    depending on the libraries behind each fsspec protocol.
    """

    async def get(
        self,
        key: str,
        prototype: BufferPrototype,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        """Read one value.

        Args:
            key: Store key.
            prototype: Buffer prototype for the result.
            byte_range: Optional byte range to read.

        Returns:
            Value, or ``None`` when the key is absent.
        """
        with _translated():
            return await self._store.get(key, prototype, byte_range)

    async def get_partial_values(
        self,
        prototype: BufferPrototype,
        key_ranges: Iterable[tuple[str, ByteRequest | None]],
    ) -> list[Buffer | None]:
        """Read several byte ranges.

        Args:
            prototype: Buffer prototype for the results.
            key_ranges: Keys and optional byte ranges.

        Returns:
            Values in request order, ``None`` for absent keys.
        """
        with _translated():
            return await self._store.get_partial_values(prototype, key_ranges)

    async def _get_many(
        self,
        requests: Iterable[tuple[str, BufferPrototype, ByteRequest | None]],
    ) -> AsyncGenerator[tuple[str, Buffer | None], None]:
        """Read several values.

        Args:
            requests: Keys, buffer prototypes, and optional byte ranges.

        Yields:
            Each key with its value, or ``None`` when absent.
        """
        with _translated():
            async for result in self._store._get_many(requests):
                yield result

    async def exists(self, key: str) -> bool:
        """Return whether a key exists.

        Args:
            key: Store key.

        Returns:
            True when the key exists.
        """
        with _translated():
            return await self._store.exists(key)

    async def getsize(self, key: str) -> int:
        """Return the stored size of one value.

        Args:
            key: Store key.

        Returns:
            Size in bytes.
        """
        with _translated():
            return await self._store.getsize(key)

    async def getsize_prefix(self, prefix: str) -> int:
        """Return the total stored size of the values below a prefix.

        Args:
            prefix: Key prefix.

        Returns:
            Size in bytes.
        """
        with _translated():
            return await self._store.getsize_prefix(prefix)

    async def is_empty(self, prefix: str) -> bool:
        """Return whether no key starts with a prefix.

        Args:
            prefix: Key prefix.

        Returns:
            True when no key starts with `prefix`.
        """
        with _translated():
            return await self._store.is_empty(prefix)

    async def set(self, key: str, value: Buffer) -> None:
        """Write one value.

        Args:
            key: Store key.
            value: Value to write.
        """
        with _translated():
            await self._store.set(key, value)

    async def set_if_not_exists(self, key: str, value: Buffer) -> None:
        """Write one value unless the key exists.

        Args:
            key: Store key.
            value: Value to write.
        """
        with _translated():
            await self._store.set_if_not_exists(key, value)

    async def _set_many(self, values: Iterable[tuple[str, Buffer]]) -> None:
        """Write several values.

        Args:
            values: Keys and values to write.
        """
        with _translated():
            await self._store._set_many(values)

    async def delete(self, key: str) -> None:
        """Delete one key.

        Args:
            key: Store key.
        """
        with _translated():
            await self._store.delete(key)

    async def delete_dir(self, prefix: str) -> None:
        """Delete every key below a prefix.

        Args:
            prefix: Key prefix.
        """
        with _translated():
            await self._store.delete_dir(prefix)

    async def clear(self) -> None:
        """Delete every key."""
        with _translated():
            await self._store.clear()

    def list(self) -> AsyncIterator[str]:
        """List every key.

        Returns:
            Asynchronous key iterator.
        """
        return _translated_keys(self._store.list())

    def list_prefix(self, prefix: str) -> AsyncIterator[str]:
        """List the keys that start with a prefix.

        Args:
            prefix: Key prefix.

        Returns:
            Asynchronous key iterator.
        """
        return _translated_keys(self._store.list_prefix(prefix))

    def list_dir(self, prefix: str) -> AsyncIterator[str]:
        """List the immediate children of a prefix.

        Args:
            prefix: Key prefix.

        Returns:
            Asynchronous key iterator.
        """
        return _translated_keys(self._store.list_dir(prefix))


def backend_store(
    location: str | Path,
    *,
    read_only: bool,
    storage_options: dict[str, Any] | None,
) -> str | Path | OSErrorStore:
    """Open the fsspec backend for a store URL with translated failures.

    Zarr opens a local path or `file` URL as a `LocalStore`, whose failures are
    already `OSError`, and a `memory` URL in memory. Every other URL uses an
    fsspec backend, which is wrapped so that remote library failures raise
    `OSError`. Opening the backend is wrapped the same way, and a backend
    package that is not installed raises `OSError`.

    This operation raises `OSError` if the backend package is unavailable or
    opening the backend fails with a remote library failure.

    Args:
        location: Local path or store URL.
        read_only: Whether the store permits reads only.
        storage_options: Optional backend-specific storage options.

    Returns:
        `location` for a local path or a `file` or `memory` URL, otherwise a
        wrapped fsspec store.
    """
    if isinstance(location, Path):
        return location
    scheme = _SCHEME.match(location)
    if scheme is None or scheme.group().lower() in {"file", "memory"}:
        return location
    _require_protocols(location)
    with _translated():
        store = FsspecStore.from_url(
            location, storage_options=storage_options, read_only=read_only
        )
    return OSErrorStore(store)
