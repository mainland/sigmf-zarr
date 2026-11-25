"""A recording or collection with undecodable metadata is damaged."""

from pathlib import Path
from typing import cast

import pytest
from zarr.core.buffer import Buffer, default_buffer_prototype
from zarr.core.sync import sync
from zarr.storage import MemoryStore

from sigmf_zarr.store import SigMFZarrStore, ZarrFormat
from sigmf_zarr.validation import validate_store

_DOCUMENTS = [
    ("local", 2, ".zgroup"),
    ("local", 2, ".zattrs"),
    ("local", 3, "zarr.json"),
    ("memory", 2, ".zgroup"),
    ("memory", 2, ".zattrs"),
    ("memory", 3, "zarr.json"),
]


@pytest.fixture(params=_DOCUMENTS, ids=lambda p: "-".join(map(str, p)))
def damaged(
    tmp_path: Path, request: pytest.FixtureRequest
) -> tuple[SigMFZarrStore, str]:
    """Create a store with sound `ok` and `bad` recordings and collections.

    Args:
        tmp_path: Temporary directory.
        request: Backend, Zarr format, and the damaged metadata document.

    Returns:
        Store and the metadata document that a test damages.
    """
    backend, version, document = request.param
    store = SigMFZarrStore.create(
        tmp_path / "data.zarr" if backend == "local" else MemoryStore(),
        zarr_format=cast(ZarrFormat, version),
    )
    for name in ("ok", "bad"):
        store.recordings.create(name, sample_shape=(4,))
        store.collections.create(name, recording_ids=["ok"])
    return store, document


def _damage(store: SigMFZarrStore, kind: str, document: str) -> None:
    """Replace a metadata document of the `bad` child with invalid JSON.

    Args:
        store: Store containing the child.
        kind: Container name, `recordings` or `collections`.
        document: Metadata document to damage.
    """
    sync(
        store._group.store.set(f"{kind}/bad/{document}", _buffer(b"{not json"))
    )


def _buffer(data: bytes) -> Buffer:
    """Wrap bytes in a Zarr buffer.

    Args:
        data: Content.

    Returns:
        Zarr buffer.
    """
    return default_buffer_prototype().buffer.from_bytes(data)


@pytest.fixture(params=["recordings", "collections"])
def kind(request: pytest.FixtureRequest) -> str:
    """Select the container view to damage.

    Args:
        request: Container name parameter.

    Returns:
        `recordings` or `collections`.
    """
    return str(request.param)


def test_damaged_child_is_listed_and_counted(
    damaged: tuple[SigMFZarrStore, str], kind: str
) -> None:
    """Membership, names, and length must include the damaged child.

    Args:
        damaged: Store and the document to damage.
        kind: Container view to damage and inspect.
    """
    store, document = damaged
    _damage(store, kind, document)
    container = getattr(store, kind)
    assert "bad" in container
    assert "ok" in container
    assert "missing" not in container
    assert container.names() == ("bad", "ok")
    assert len(container) == 2


def test_damaged_child_refuses_open_and_iteration(
    damaged: tuple[SigMFZarrStore, str], kind: str
) -> None:
    """Opening or iterating the damaged child must raise `ValueError`.

    Args:
        damaged: Store and the document to damage.
        kind: Container view to damage and inspect.
    """
    store, document = damaged
    _damage(store, kind, document)
    container = getattr(store, kind)
    label = kind[:-1].capitalize()
    with pytest.raises(ValueError, match=f"{label} 'bad'.*damaged"):
        container.open("bad")
    with pytest.raises(ValueError, match=f"{label} 'bad'.*damaged"):
        container["bad"]
    with pytest.raises(ValueError, match=f"{label} 'bad'.*damaged"):
        list(container)
    assert container.open("ok").name == "ok"


def test_damaged_child_is_reported_by_validation(
    damaged: tuple[SigMFZarrStore, str], kind: str
) -> None:
    """Validation must keep reporting the damaged child at its own path.

    Args:
        damaged: Store and the document to damage.
        kind: Container view to damage and inspect.
    """
    store, document = damaged
    _damage(store, kind, document)
    report = validate_store(store)
    assert not report.valid
    assert [issue.path for issue in report.issues] == [f"{kind}/bad"]


def test_damaged_recording_create_requires_overwrite(
    damaged: tuple[SigMFZarrStore, str],
) -> None:
    """Creation must refuse a damaged recording unless overwriting.

    Args:
        damaged: Store and the document to damage.
    """
    store, document = damaged
    _damage(store, "recordings", document)
    with pytest.raises(ValueError, match="already exists"):
        store.recordings.create("bad", sample_shape=(2,))
    recording = store.recordings.create(
        "bad", sample_shape=(2,), overwrite=True
    )
    assert recording.sample_shape == (2,)
    assert store.recordings.names() == ("bad", "ok")
    assert validate_store(store).valid


def test_damaged_collection_create_requires_overwrite(
    damaged: tuple[SigMFZarrStore, str],
) -> None:
    """Creation must refuse a damaged collection unless overwriting.

    Args:
        damaged: Store and the document to damage.
    """
    store, document = damaged
    _damage(store, "collections", document)
    with pytest.raises(ValueError, match="already exists"):
        store.collections.create("bad")
    collection = store.collections.create(
        "bad", overwrite=True, recording_ids=["ok"]
    )
    assert collection.recording_ids == ("ok",)
    assert store.collections.names() == ("bad", "ok")
    assert validate_store(store).valid


def test_damaged_recording_can_be_removed(
    damaged: tuple[SigMFZarrStore, str],
) -> None:
    """Removal must delete the damaged recording and keep the others.

    Args:
        damaged: Store and the document to damage.
    """
    store, document = damaged
    _damage(store, "recordings", document)
    store.recordings.remove("bad")
    assert "bad" not in store.recordings
    assert store.recordings.names() == ("ok",)
    assert validate_store(store).valid
    with pytest.raises(KeyError):
        store.recordings.remove("bad")


def test_damaged_collection_blocks_recording_removal(
    damaged: tuple[SigMFZarrStore, str],
) -> None:
    """Unreadable collection references must stop a recording removal.

    Args:
        damaged: Store and the document to damage.
    """
    store, document = damaged
    _damage(store, "collections", document)
    with pytest.raises(ValueError, match=r"Collection 'bad'.*damaged"):
        store.recordings.remove("ok")
    assert "ok" in store.recordings


def test_damaged_collection_can_be_removed(
    damaged: tuple[SigMFZarrStore, str],
) -> None:
    """Removal must delete the damaged collection and keep the others.

    Args:
        damaged: Store and the document to damage.
    """
    store, document = damaged
    _damage(store, "collections", document)
    store.collections.remove("bad")
    assert "bad" not in store.collections
    assert store.collections.names() == ("ok",)
    assert validate_store(store).valid
    with pytest.raises(KeyError):
        store.collections.remove("bad")
