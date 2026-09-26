"""Read-only, bounded dataset access independent of any GUI framework."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from sigmf_zarr.filtering import IndexFilter, filter_items
from sigmf_zarr.json import JSONObject, json_object
from sigmf_zarr.query import IndexQuery
from sigmf_zarr.readonly import ReadOnlyArray
from sigmf_zarr.store import SigMFRecording, SigMFZarrStore
from sigmf_zarr.store._common import store_location


@dataclass(frozen=True)
class DatasetCatalog:
    """Dataset hierarchy without recording payloads or item metadata."""

    recordings: tuple[str, ...]
    """All recording names in sorted order."""

    collections: dict[str, tuple[str, ...]]
    """Collection names mapped to recording references in collection order."""


@dataclass(frozen=True)
class RecordingInfo:
    """Recording descriptors without reading samples or item JSON."""

    name: str
    """Recording name."""

    shape: tuple[int, ...]
    """Full sample shape, including the item axis when batched."""

    axes: tuple[str, ...]
    """Runtime axis names corresponding to shape."""

    batched: bool
    """Whether records correspond to an explicit item axis."""

    indexes: dict[str, JSONObject]
    """Descriptors for item indexes, including invalid indexes."""

    metadata: JSONObject = field(default_factory=dict)
    """Stored recording attributes, without item overrides."""

    @property
    def item_count(self) -> int:
        """Number of browsable records.

        Returns:
            Item count, or one for an unbatched recording.
        """
        return self.shape[0] if self.batched else 1


class DatasetSource:
    """Read-only access with an independent store handle for each operation.

    Each call owns and closes its handle, so workers do not share a backend
    handle with the GUI thread. Callers should keep datasets unchanged while
    browsing. These methods do not create a transactional snapshot.
    """

    path: str | Path
    """Store URL, or the local directory as a `Path`."""

    storage_options: dict[str, Any] | None
    """Backend-specific options supplied by the embedding application."""

    def __init__(
        self,
        store: str | PathLike[str],
        *,
        storage_options: dict[str, Any] | None = None,
    ) -> None:
        """Remember a dataset location without opening it.

        Args:
            store: Store path or URL. A string is a URL only when it starts
                with an explicit scheme, such as `s3://` or `file://`. Any
                other string or path-like object names a local directory.
            storage_options: Optional backend configuration.
        """
        self.path = store_location(store)
        self.storage_options = storage_options

    @contextmanager
    def _store(self) -> Generator[SigMFZarrStore, None, None]:
        """Own one read-only store handle for the duration of an operation.

        Yields:
            Opened read-only store.
        """
        store = SigMFZarrStore.open(
            self.path, mode="r", storage_options=self.storage_options
        )
        try:
            yield store
        finally:
            store.close()

    @contextmanager
    def _recording(self, name: str) -> Generator[SigMFRecording, None, None]:
        """Open a recording without scanning all item metadata.

        Args:
            name: Recording name.

        Yields:
            Structurally validated recording.
        """
        with self._store() as store:
            yield store.recordings.open(name, validation="structural")

    def recordings(self) -> tuple[str, ...]:
        """List recording names without opening their contents.

        Returns:
            Sorted recording names.
        """
        with self._store() as store:
            return tuple(sorted(store.list_recordings()))

    def catalog(self) -> DatasetCatalog:
        """Read the recording names and collection membership for a tree.

        Returns:
            Hierarchy preserving shared, duplicate, and missing recording
            references. No recording is opened and no array values are read.
        """
        with self._store() as store:
            names = tuple(sorted(store.list_recordings()))
            return DatasetCatalog(
                names,
                {
                    name: store.collections.open(name).recording_ids
                    for name in sorted(store.list_collections())
                },
            )

    def collection_metadata(self, collection_name: str) -> JSONObject:
        """Read collection metadata and its recording references.

        Args:
            collection_name: Collection name.

        Returns:
            Independent collection metadata and ordered recording references.
        """
        with self._store() as store:
            collection = store.collections.open(collection_name)
            return json_object(
                {
                    "metadata": collection.metadata,
                    "recording_ids": list(collection.recording_ids),
                },
                name="collection metadata",
            )

    def describe(self, recording_name: str) -> RecordingInfo:
        """Read recording and item index descriptors.

        Args:
            recording_name: Recording name.

        Returns:
            Shape, axes, and item index attributes without payload reads.
        """
        with self._recording(recording_name) as recording:
            indexes = {
                key: json_object(dict(member.attrs), name="index attributes")
                for key, member in recording.indexes.members(max_depth=None)
                if isinstance(member, ReadOnlyArray)
                and member.attrs.get("axis") == "item"
            }
            return RecordingInfo(
                recording_name,
                recording.samples.shape,
                recording.runtime_axes,
                recording.batched,
                indexes,
                json_object(recording.metadata(), name="recording metadata"),
            )

    def filter(
        self,
        recording_name: str,
        filters: Sequence[IndexFilter] = (),
        *,
        index_query: str | IndexQuery | None = None,
        metadata_query: str | None = None,
        cancelled: Callable[[], bool] | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> npt.NDArray[np.int64]:
        """Find matching original item positions in a worker-owned handle.

        Args:
            recording_name: Recording name.
            filters: Explicit index predicates combined with AND.
            index_query: Optional core index query, combined with filters.
            metadata_query: Optional JMESPath Boolean predicate.
            cancelled: Cooperative cancellation callback.
            progress: Callback receiving examined and total item counts.

        Returns:
            Ascending original item positions.
        """
        with self._recording(recording_name) as recording:
            return filter_items(
                recording,
                filters,
                index_query=index_query,
                metadata_query=metadata_query,
                cancelled=cancelled,
                progress=progress,
            )
