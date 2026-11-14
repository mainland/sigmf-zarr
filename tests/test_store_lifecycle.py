"""Tests for opening, creating, and closing stores and collections."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

import pytest
import zarr
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync
from zarr.storage import LocalStore, MemoryStore, StorePath

from sigmf_zarr.cli.context import StoreContext
from sigmf_zarr.store import SigMFCollection, SigMFZarrStore, ZarrFormat
from sigmf_zarr.store._common import is_store_url, store_location
from sigmf_zarr.store._target import classify_target
from sigmf_zarr.validation import validate_store


def test_create_refuses_existing_store(tmp_path: Path) -> None:
    """Creation must not adopt or replace an existing store implicitly.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    path = tmp_path / "store.zarr"
    SigMFZarrStore.create(path).collections.create("kept")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        SigMFZarrStore.create(path)
    assert SigMFZarrStore.open(path).list_collections() == ("kept",)
    assert SigMFZarrStore.create(path, overwrite=True).list_collections() == ()


def test_create_refuses_non_empty_directory_without_hierarchy(
    tmp_path: Path,
) -> None:
    """A directory of unrelated files is neither replaced nor adopted.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    precious = tmp_path / "precious.txt"
    precious.write_text("unrelated data")
    with pytest.raises(
        FileExistsError, match="not a SigMF-Zarr store"
    ) as plain:
        SigMFZarrStore.create(tmp_path)
    assert "overwrite=True" not in str(plain.value)
    with pytest.raises(FileExistsError, match="nothing was changed"):
        SigMFZarrStore.create(tmp_path, overwrite=True)
    assert precious.read_text() == "unrelated data"
    assert [child.name for child in tmp_path.iterdir()] == ["precious.txt"]


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_create_refuses_plain_zarr_hierarchy(
    tmp_path: Path, zarr_format: int
) -> None:
    """A Zarr hierarchy without the SigMF-Zarr schema name is not replaced.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical format of the other tool's hierarchy.
    """
    path = tmp_path / "other.zarr"
    root = zarr.open_group(
        path, mode="w", zarr_format=cast(ZarrFormat, zarr_format)
    )
    root.create_array("data", shape=(4,), dtype="int8")
    before = sorted(str(entry.relative_to(path)) for entry in path.rglob("*"))
    for overwrite in (False, True):
        with pytest.raises(FileExistsError, match="not a SigMF-Zarr store"):
            SigMFZarrStore.create(path, overwrite=overwrite)
    after = sorted(str(entry.relative_to(path)) for entry in path.rglob("*"))
    assert after == before


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("requested", [2, 3])
def test_create_replaces_sigmf_zarr_store_of_either_format(
    tmp_path: Path, zarr_format: int, requested: int
) -> None:
    """An existing SigMF-Zarr store is replaced only with `overwrite=True`.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical format of the existing store.
        requested: Physical format requested for the replacement.
    """
    path = tmp_path / "store.zarr"
    SigMFZarrStore.create(
        path, zarr_format=cast(ZarrFormat, zarr_format)
    ).collections.create("old")
    with pytest.raises(
        FileExistsError, match="already contains a SigMF-Zarr store"
    ):
        SigMFZarrStore.create(path, zarr_format=cast(ZarrFormat, requested))
    replaced = SigMFZarrStore.create(
        path, overwrite=True, zarr_format=cast(ZarrFormat, requested)
    )
    assert replaced.zarr_format == requested
    assert replaced.list_collections() == ()


def test_create_accepts_absent_directory(tmp_path: Path) -> None:
    """An absent target is created with or without `overwrite`.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    assert SigMFZarrStore.create(tmp_path / "a.zarr").zarr_format == 3
    created = SigMFZarrStore.create(tmp_path / "b.zarr", overwrite=True)
    assert created.zarr_format == 3


def test_create_guards_caller_supplied_backend() -> None:
    """A backend object is classified like a local directory.

    The other entry is a key that is not Zarr root metadata.
    """
    backend = MemoryStore()
    SigMFZarrStore.create(backend)
    assert (
        SigMFZarrStore.create(backend, overwrite=True).list_recordings() == ()
    )

    other = MemoryStore()
    sync(
        other.set(
            "precious.txt", default_buffer_prototype().buffer.from_bytes(b"x")
        )
    )
    with pytest.raises(FileExistsError, match="not a SigMF-Zarr store"):
        SigMFZarrStore.create(other, overwrite=True)
    assert sync(other.exists("precious.txt"))

    plain = MemoryStore()
    zarr.open_group(plain, mode="w")
    with pytest.raises(FileExistsError, match="not a SigMF-Zarr store"):
        SigMFZarrStore.create(plain, overwrite=True)
    assert sync(plain.exists("zarr.json"))


def test_create_guards_url_target(tmp_path: Path) -> None:
    """A `file://` URL is classified like the directory it names.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    url = tmp_path.as_uri()
    (tmp_path / "precious.txt").write_text("unrelated data")
    with pytest.raises(FileExistsError, match="not a SigMF-Zarr store"):
        SigMFZarrStore.create(url, overwrite=True)
    assert (tmp_path / "precious.txt").exists()
    target = tmp_path / "store.zarr"
    SigMFZarrStore.create(target.as_uri()).collections.create("old")
    assert (
        SigMFZarrStore.create(
            target.as_uri(), overwrite=True
        ).list_collections()
        == ()
    )


def test_classify_regular_file_through_local_descriptors(
    tmp_path: Path,
) -> None:
    """Recognize a regular file before probing a directory store's keys.

    Args:
        tmp_path: Temporary directory for a non-store file.
    """
    path = tmp_path / "samples"
    path.write_bytes(b"ordinary file")
    parent = LocalStore(tmp_path, read_only=True)
    assert classify_target(path) == "other"
    assert classify_target(LocalStore(path, read_only=True)) == "other"
    assert classify_target(StorePath(parent, path.name)) == "other"


def test_classify_file_url_uses_zarr_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Classify the same directory Zarr opens for an authority-bearing URL.

    Args:
        tmp_path: Temporary working directory.
        monkeypatch: Select the directory for relative store paths.
    """
    monkeypatch.chdir(tmp_path)
    path = Path("samples%20store")
    with SigMFZarrStore.create(path):
        pass
    url = "file://host/samples%20store?query#fragment"
    with SigMFZarrStore.open(url) as store:
        assert store.list_recordings() == ()
    assert classify_target(url) == "sigmf-zarr"


def test_create_guards_file_url_without_fsspec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `file://` URL reaches a local store without fsspec.

    Args:
        tmp_path: Pytest temporary path fixture.
        monkeypatch: Module-table fixture.
    """
    monkeypatch.setitem(sys.modules, "fsspec", None)
    url = tmp_path.as_uri()
    (tmp_path / "precious.txt").write_text("unrelated data")
    with pytest.raises(FileExistsError, match="not a SigMF-Zarr store"):
        SigMFZarrStore.create(url)
    with pytest.raises(FileExistsError, match="not a SigMF-Zarr store"):
        SigMFZarrStore.create(url, overwrite=True)
    assert (tmp_path / "precious.txt").exists()


def test_create_accepts_empty_directory(tmp_path: Path) -> None:
    """An existing empty directory has no hierarchy to protect.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path)
    assert store.zarr_format == 3
    assert store.list_recordings() == ()


def test_open_never_creates_a_store(tmp_path: Path) -> None:
    """Opening a missing target must fail without writing anything.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    path = tmp_path / "missing.zarr"
    for mode in ("r", "r+"):
        with pytest.raises(FileNotFoundError):
            SigMFZarrStore.open(path, mode=cast(Any, mode))
    assert not path.exists()


@pytest.mark.parametrize("mode", ["a", "w", "w-"])
def test_open_rejects_creating_modes(tmp_path: Path, mode: str) -> None:
    """Open accepts only modes that require an existing store.

    Args:
        tmp_path: Pytest temporary path fixture.
        mode: Rejected Zarr access mode.
    """
    path = tmp_path / "store.zarr"
    with pytest.raises(ValueError, match="mode"):
        SigMFZarrStore.open(path, mode=cast(Any, mode))
    assert not path.exists()


def test_open_r_plus_writes_existing_store(tmp_path: Path) -> None:
    """Mode `r+` opens an existing store for managed writes.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    path = tmp_path / "store.zarr"
    SigMFZarrStore.create(path)
    SigMFZarrStore.open(path, mode="r+").collections.create("new")
    assert SigMFZarrStore.open(path).list_collections() == ("new",)


@pytest.mark.parametrize(("existing", "requested"), [(3, 2), (2, 3)])
def test_requested_format_must_match_existing_store(
    tmp_path: Path, existing: int, requested: int
) -> None:
    """A format request must not add a second hierarchy to a store.

    Args:
        tmp_path: Pytest temporary path fixture.
        existing: Format of the existing store.
        requested: Conflicting requested format.
    """
    path = tmp_path / "store.zarr"
    SigMFZarrStore.create(path, zarr_format=cast(ZarrFormat, existing))
    before = sorted(entry.name for entry in path.iterdir())
    for mode in ("a", "r", "r+"):
        with pytest.raises(ValueError, match="Zarr format"):
            SigMFZarrStore(
                path,
                mode=cast(Any, mode),
                zarr_format=cast(ZarrFormat, requested),
            )
    assert sorted(entry.name for entry in path.iterdir()) == before
    reopened = SigMFZarrStore(path, zarr_format=cast(ZarrFormat, existing))
    assert reopened.zarr_format == existing


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_path_location_is_never_parsed_as_url(
    tmp_path: Path, zarr_format: int
) -> None:
    """A path-like location names its directory, including `#` and `?`.

    Zarr parses a string as a URL and drops the fragment and query, which would
    select and replace the sibling directory `run`.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format.
    """
    sibling = tmp_path / "run"
    sibling.mkdir()
    (sibling / "precious.txt").write_text("unrelated data")
    path = tmp_path / "run#2.zarr?x=1"

    SigMFZarrStore.create(
        path, overwrite=True, zarr_format=cast(ZarrFormat, zarr_format)
    ).collections.create("kept")

    assert sorted(child.name for child in sibling.iterdir()) == [
        "precious.txt"
    ]
    assert (path / "collections").is_dir()
    with SigMFZarrStore.open(path) as store:
        assert store.zarr_format == zarr_format
        assert store.list_collections() == ("kept",)
    assert validate_store(path).issues == ()
    assert StoreContext().open(path).list_collections() == ("kept",)
    assert sorted(child.name for child in sibling.iterdir()) == [
        "precious.txt"
    ]


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    ("location", "sibling", "overwrite"),
    [("run#2.zarr", "run", True), ("a?b.zarr", "a", False)],
)
def test_string_location_without_scheme_is_local_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    zarr_format: int,
    location: str,
    sibling: str,
    overwrite: bool,
) -> None:
    """A string without a URL scheme names its directory literally.

    Args:
        tmp_path: Pytest temporary path fixture.
        monkeypatch: Working-directory fixture.
        zarr_format: Physical Zarr format.
        location: Relative store path with a URL delimiter.
        sibling: Directory that URL parsing would select instead.
        overwrite: Whether creation may replace existing content.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / sibling).mkdir()
    (tmp_path / sibling / "precious.txt").write_text("unrelated data")

    SigMFZarrStore.create(
        location,
        overwrite=overwrite,
        zarr_format=cast(ZarrFormat, zarr_format),
    ).collections.create("kept")

    assert sorted(child.name for child in tmp_path.iterdir()) == sorted(
        [location, sibling]
    )
    assert [child.name for child in (tmp_path / sibling).iterdir()] == [
        "precious.txt"
    ]
    assert (tmp_path / location / "collections" / "kept").is_dir()
    with SigMFZarrStore.open(location) as store:
        assert store.zarr_format == zarr_format
        assert store.list_collections() == ("kept",)
    assert validate_store(location).issues == ()
    assert StoreContext().open(location).list_collections() == ("kept",)


@pytest.mark.parametrize(
    ("location", "url"),
    [
        ("s3://bucket/store.zarr", True),
        ("file:///data/store.zarr", True),
        ("memory://store", True),
        ("simplecache::s3://bucket/store.zarr", True),
        ("run#2.zarr", False),
        ("a?b.zarr", False),
        ("/data/run#2.zarr", False),
        ("memory:store", False),
        ("C://data/store.zarr", False),
        ("data/s3://store.zarr", False),
    ],
)
def test_only_explicit_schemes_make_store_urls(
    location: str, url: bool
) -> None:
    """A string is a store URL only when it starts with a scheme.

    Args:
        location: Store location string.
        url: Whether Zarr should parse the location as a URL.
    """
    assert is_store_url(location) is url
    assert isinstance(store_location(location), str) is url


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_url_locations_reach_zarr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, zarr_format: ZarrFormat
) -> None:
    """File and memory URLs keep their URL meaning.

    Args:
        tmp_path: Pytest temporary path fixture.
        monkeypatch: Working-directory fixture.
        zarr_format: Physical Zarr format.
    """
    monkeypatch.chdir(tmp_path)
    file_url = (tmp_path / "file.zarr").as_uri()
    SigMFZarrStore.create(
        file_url, zarr_format=zarr_format
    ).collections.create("kept")
    assert (tmp_path / "file.zarr" / "collections" / "kept").is_dir()
    with SigMFZarrStore.open(file_url) as store:
        assert store.zarr_format == zarr_format
        assert store.list_collections() == ("kept",)

    # zarr 3.2.0 gives each opening of a memory URL a new empty store, so use
    # one handle. Later releases route the URL through fsspec. Either way, the
    # URL must not become a local directory.
    memory_url = f"memory://{tmp_path.name}-{zarr_format}"
    with SigMFZarrStore.create(memory_url, zarr_format=zarr_format) as store:
        store.collections.create("kept")
        assert not isinstance(store._group.store, LocalStore)
        assert store.list_collections() == ("kept",)
        assert validate_store(store).issues == ()
    assert [child.name for child in tmp_path.iterdir()] == ["file.zarr"]


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_http_url_location_reaches_zarr(
    tmp_path: Path, zarr_format: int
) -> None:
    """An HTTP URL string opens the served store read-only.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format.
    """
    pytest.importorskip("aiohttp")
    from tests.http_store import serve_directory

    SigMFZarrStore.create(
        tmp_path / "data.zarr", zarr_format=cast(ZarrFormat, zarr_format)
    ).collections.create("kept")
    with serve_directory(tmp_path) as url:
        location = f"{url}/data.zarr"
        with SigMFZarrStore.open(location) as store:
            assert store.zarr_format == zarr_format
            assert store.list_collections() == ("kept",)
        assert validate_store(location).issues == ()
        assert StoreContext().open(location).list_collections() == ("kept",)


def test_append_mode_initializes_empty_target_as_format_3(
    tmp_path: Path,
) -> None:
    """The constructor's default mode creates a format-3 store when absent.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    path = tmp_path / "store.zarr"
    assert SigMFZarrStore(path).zarr_format == 3
    assert SigMFZarrStore(path).zarr_format == 3


def test_context_manager_closes_backend(tmp_path: Path) -> None:
    """Leaving a store context must close its backend.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    backend = LocalStore(tmp_path / "store.zarr")
    with SigMFZarrStore.create(backend) as store:
        assert backend._is_open
        store.collections.create("kept")
    assert not backend._is_open


def test_collections_open_and_create_are_strict(tmp_path: Path) -> None:
    """Collections must be opened only when present and created explicitly.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    with pytest.raises(KeyError):
        store.collections.open("missing")
    with pytest.raises(KeyError):
        store.collections["missing"]
    assert store.list_collections() == ()

    store.collections.create("group", metadata={"author": "first"})
    with pytest.raises(ValueError, match="already exists"):
        store.collections.create("group")
    assert store.collections["group"].metadata == {"author": "first"}

    replaced = store.collections.create(
        "group", metadata={"author": "second"}, overwrite=True
    )
    assert replaced.metadata == {"author": "second"}
    with pytest.raises(ValueError, match="requires create=True"):
        SigMFCollection(store, "group", overwrite=True)
