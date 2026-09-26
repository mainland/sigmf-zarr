"""SigMF import rejects input that it cannot store and export again."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import sigmf_zarr.cli.sigmf as sigmf_cli
from sigmf_zarr import SigMFZarrStore, import_sigmf_archive
from sigmf_zarr.sigmf import _check_archive_members, _read_archive_members

SAMPLES = np.arange(8, dtype="<f4")
"""Samples of every test recording."""


def _metadata(**global_fields: Any) -> dict[str, Any]:
    """Return metadata for an eight-sample `rf32_le` recording.

    Args:
        **global_fields: Extra global fields.

    Returns:
        Standard SigMF metadata.
    """
    return {
        "global": {
            "core:datatype": "rf32_le",
            "core:version": "1.2.0",
            **global_fields,
        },
        "captures": [{"core:sample_start": 0}],
        "annotations": [],
    }


def _write_pair(directory: Path, metadata: dict[str, Any]) -> Path:
    """Write a recording pair named `rec`.

    Args:
        directory: Existing directory.
        metadata: Standard SigMF metadata.

    Returns:
        Metadata file path.
    """
    meta = directory / "rec.sigmf-meta"
    meta.write_text(json.dumps(metadata))
    (directory / "rec.sigmf-data").write_bytes(SAMPLES.tobytes())
    return meta


def _member(
    output: tarfile.TarFile,
    name: str,
    data: bytes = b"",
    *,
    directory: bool = False,
) -> None:
    """Add one regular file or directory member.

    Args:
        output: Archive being written.
        name: Member name, written as given.
        data: File contents.
        directory: Whether to add a directory member.
    """
    member = tarfile.TarInfo(name)
    if directory:
        member.type = tarfile.DIRTYPE
        member.mode = 0o755
        output.addfile(member)
        return
    member.size = len(data)
    output.addfile(member, io.BytesIO(data))


def _recording_archive(
    path: Path,
    *,
    collection: object = None,
    extra: tuple[tuple[str, bytes | None], ...] = (),
) -> Path:
    """Write an archive with recording `a/rec` and optional extra members.

    Args:
        path: Archive path.
        collection: Optional `.sigmf-collection` document or raw text.
        extra: Additional members as names and contents. `None` contents add a
            directory member.

    Returns:
        Archive path.
    """
    meta = json.dumps(_metadata()).encode()
    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as output:
        _member(output, "a", directory=True)
        _member(output, "a/rec.sigmf-meta", meta)
        _member(output, "a/rec.sigmf-data", SAMPLES.tobytes())
        if collection is not None:
            text = (
                collection
                if isinstance(collection, str)
                else json.dumps(collection)
            )
            _member(output, "a/c.sigmf-collection", text.encode())
        for name, data in extra:
            _member(output, name, data or b"", directory=data is None)
    return path


def _collection(**fields: Any) -> dict[str, Any]:
    """Return a collection document that references recording `rec`.

    Args:
        **fields: Collection fields that replace the defaults.

    Returns:
        Collection document.
    """
    digest = hashlib.sha512(json.dumps(_metadata()).encode()).hexdigest()
    collection = {
        "core:version": "1.2.0",
        "core:streams": [{"name": "rec", "hash": digest}],
        **fields,
    }
    return {"collection": collection}


class _LoopingArchive:
    """Archive reader whose headers stop advancing, as in CVE-2025-8194."""

    def __init__(self, offsets: Iterator[int]) -> None:
        """Initialize the reader.

        Args:
            offsets: Header offsets to report.
        """
        self._offsets = offsets

    def next(self) -> tarfile.TarInfo | None:
        """Return the next member header.

        Returns:
            Member at the next reported offset, or `None` at the end.
        """
        offset = next(self._offsets, None)
        if offset is None:
            return None
        member = tarfile.TarInfo("loop")
        member.offset = offset
        return member


def test_archive_headers_must_advance() -> None:
    """A header that points back at itself must stop parsing."""

    def offsets() -> Iterator[int]:
        """Yield one header offset and then repeat it without end.

        Yields:
            Header offsets.
        """
        yield 0
        while True:
            yield 512

    archive = _LoopingArchive(offsets())
    with pytest.raises(ValueError, match="does not follow"):
        _read_archive_members(archive, 10240)  # type: ignore[arg-type]


def test_archive_member_count_is_bounded_by_its_size() -> None:
    """An archive cannot hold more headers than 512-byte blocks."""
    archive = _LoopingArchive(iter(range(0, 10**9, 512)))
    with pytest.raises(ValueError, match="more members"):
        _read_archive_members(archive, 4096)  # type: ignore[arg-type]


def test_implied_directories_count_against_the_archive_size() -> None:
    """Parents that extraction creates count as extracted entries."""
    member = tarfile.TarInfo("/".join(["d"] * 50) + "/x")
    with pytest.raises(ValueError, match="more files and directories"):
        _check_archive_members([member], 4096)
    _check_archive_members([member], 51 * 512)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ((("", b"x"),), "archive root as a file"),
        (((".", b"x"),), "archive root as a file"),
        ((("./a/rec.sigmf-data", b"0000"),), "more than one member"),
        ((("a/q.sigmf-meta", None),), "SigMF file suffixes"),
        ((("a/rec.sigmf-data", None),), "both files and directories"),
        ((("a/rec.sigmf-data/x", b"x"),), "both files and directories"),
        (((("d" * 300) + "/x", b"x"),), "File name too long"),
    ],
)
def test_archive_member_names_raise_value_error(
    tmp_path: Path, extra: tuple[tuple[str, bytes | None], ...], message: str
) -> None:
    """Unusable member names are invalid input, not file-system errors.

    Args:
        tmp_path: Pytest temporary path fixture.
        extra: Additional archive members.
        message: Expected error text.
    """
    archive = _recording_archive(tmp_path / "in.sigmf", extra=extra)
    with pytest.raises(ValueError, match=message) as error:
        import_sigmf_archive(tmp_path / "out.zarr", archive)
    assert not isinstance(error.value, OSError)
    assert not (tmp_path / "out.zarr").exists()


@pytest.mark.parametrize(
    ("collection", "message"),
    [
        ({"collection": []}, "to be a JSON object"),
        (_collection(**{"core:version": 7}), "collection schema"),
        (
            {
                "collection": {
                    "core:streams": _collection()["collection"]["core:streams"]
                }
            },
            "'core:version' is a required property",
        ),
        (
            _collection(
                **{
                    "core:streams": 2
                    * _collection()["collection"]["core:streams"]
                }
            ),
            "more than once",
        ),
        (
            '{"collection": {"core:version": "1.2.0", "x:deep": '
            + "[" * 100000
            + "]" * 100000
            + "}}",
            "nests too deeply",
        ),
    ],
)
def test_archive_collection_is_checked(
    tmp_path: Path, collection: object, message: str
) -> None:
    """The collection must satisfy the schema and name each recording once.

    Args:
        tmp_path: Pytest temporary path fixture.
        collection: Collection document or raw text.
        message: Expected error text.
    """
    archive = _recording_archive(tmp_path / "in.sigmf", collection=collection)
    with pytest.raises(ValueError, match=message):
        import_sigmf_archive(tmp_path / "out.zarr", archive)
    assert not (tmp_path / "out.zarr").exists()


def test_archive_import_keeps_an_existing_collection(tmp_path: Path) -> None:
    """Replacing a collection requires overwrite_collection.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    archive = _recording_archive(
        tmp_path / "in.sigmf", collection=_collection()
    )
    store_path = tmp_path / "out.zarr"
    store = SigMFZarrStore.create(store_path)
    store.recordings.create("old", sample_shape=(2,))
    store.collections.create(
        "c", recording_ids=("old",), metadata={"x:note": "curated by hand"}
    )
    with pytest.raises(ValueError, match="overwrite_collection"):
        import_sigmf_archive(store_path, archive)
    reopened = SigMFZarrStore.open(store_path)
    assert reopened.list_recordings() == ("old",)
    kept = reopened.collections.open("c")
    assert kept.recording_ids == ("old",)
    assert kept.metadata == {"x:note": "curated by hand"}

    replaced = import_sigmf_archive(
        store_path, archive, overwrite_collection=True
    )
    assert replaced.collections.open("c").recording_ids == ("rec",)


def test_cli_passes_overwrite_collection(tmp_path: Path) -> None:
    """The command line exposes collection replacement for archives.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    archive = _recording_archive(
        tmp_path / "in.sigmf", collection=_collection()
    )
    store_path = tmp_path / "out.zarr"
    store = SigMFZarrStore.create(store_path)
    store.collections.create("c", metadata={"x:note": "old"})
    arguments = ["import", "sigmf", str(archive), str(store_path)]
    with pytest.raises(SystemExit) as exit_info:
        sigmf_cli.SigMFCommand().run(arguments)
    assert exit_info.value.code == 2
    assert SigMFZarrStore.open(store_path).list_recordings() == ()
    command = sigmf_cli.SigMFCommand()
    assert command.run([*arguments, "--overwrite-collection"]) == 0
    assert SigMFZarrStore.open(store_path).collections.open(
        "c"
    ).recording_ids == ("rec",)


def test_cli_rejects_overwrite_collection_for_one_recording(
    tmp_path: Path,
) -> None:
    """Collection replacement does not apply to a single recording.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    meta = _write_pair(tmp_path, _metadata())
    with pytest.raises(SystemExit) as exit_info:
        sigmf_cli.SigMFCommand().run(
            [
                "import",
                "sigmf",
                str(meta),
                str(tmp_path / "out.zarr"),
                "--overwrite-collection",
            ]
        )
    assert exit_info.value.code == 2
    assert not (tmp_path / "out.zarr").exists()
