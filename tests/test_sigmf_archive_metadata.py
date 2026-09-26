"""Archive conversion preserves metadata and rejects omitted members."""

import hashlib
import json
import os
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sigmf_zarr.sigmf import export_sigmf_archive, import_sigmf_archive


def _archive(tmp_path: Path, *, extra: str | None = None) -> Path:
    """Build a recording and collection without dependency normalization.

    Args:
        tmp_path: Temporary directory fixture.
        extra: Optional unsupported archive content.

    Returns:
        Source archive path.
    """
    root = tmp_path / "source"
    root.mkdir()
    meta = root / "rec.sigmf-meta"
    meta.write_text(
        json.dumps(
            {
                "global": {
                    "core:datatype": "rf32_le",
                    "core:version": "1.0.0",
                },
                "captures": [{"core:sample_start": 0}],
                "annotations": [],
            }
        )
    )
    meta.with_suffix(".sigmf-data").write_bytes(
        np.arange(4, dtype="<f4").tobytes()
    )
    stream = {
        "name": "rec",
        "hash": hashlib.sha512(meta.read_bytes()).hexdigest(),
    }
    if extra == "stream":
        stream["test:role"] = "reference"
    if extra == "stream-path":
        stream["name"] = "../../elsewhere/rec"
    document: dict[str, object] = {
        "collection": {
            "core:version": "1.0.0",
            "core:streams": [stream],
            "test:nested": {"receivers": [1, 2]},
        }
    }
    if extra == "top-level":
        document["x:extra"] = {"receivers": [1, 2]}
    collection = root / "paired.sigmf-collection"
    collection.write_text(json.dumps(document))
    if extra == "attachment":
        (root / "calibration.txt").write_text("calibration data")
    if extra == "collection":
        (root / "second.sigmf-collection").write_bytes(collection.read_bytes())
    archive = tmp_path / "source.sigmf"
    with tarfile.open(archive, "w") as output:
        output.add(root, arcname="source")
    return archive


def test_collection_preserves_version_and_extension_metadata(
    tmp_path: Path,
) -> None:
    """Retain collection provenance while regenerating metadata-file hashes.

    Args:
        tmp_path: Temporary directory fixture.
    """
    archive = _archive(tmp_path)
    store = import_sigmf_archive(tmp_path / "store.zarr", archive)
    collection = store.collections.open("paired")
    before = dict(collection.metadata)
    assert before["core:version"] == "1.0.0"
    output = export_sigmf_archive(
        store, tmp_path / "output.sigmf", collection_name="paired"
    )
    with tarfile.open(output) as result:
        collection_file = result.extractfile("output/paired.sigmf-collection")
        assert collection_file is not None
        document = json.load(collection_file)
        metadata_file = result.extractfile("output/rec.sigmf-meta")
        assert metadata_file is not None
        metadata = metadata_file.read()
    info = document["collection"]
    assert info["core:version"] == "1.0.0"
    assert info["test:nested"] == {"receivers": [1, 2]}
    assert info["core:streams"] == [
        {"name": "rec", "hash": hashlib.sha512(metadata).hexdigest()}
    ]
    assert collection.metadata == before


@pytest.mark.parametrize("extra", ["attachment", "collection", "stream"])
def test_archive_rejects_unrepresented_content(
    tmp_path: Path, extra: str
) -> None:
    """Reject content loss before creating the destination store.

    Args:
        tmp_path: Temporary directory fixture.
        extra: Unsupported archive content.
    """
    archive = _archive(tmp_path, extra=extra)
    destination = tmp_path / "store.zarr"
    with pytest.raises(ValueError, match=r"auxiliary|Multiple|core:streams"):
        import_sigmf_archive(destination, archive)
    assert not destination.exists()


def test_archive_export_is_reproducible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exports at different times and by different accounts are identical.

    Args:
        tmp_path: Temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    store = import_sigmf_archive(tmp_path / "store.zarr", _archive(tmp_path))
    first = export_sigmf_archive(
        store, tmp_path / "first" / "paired", collection_name="paired"
    )
    gettarinfo = tarfile.TarFile.gettarinfo

    def later_and_elsewhere(
        self: tarfile.TarFile, *args: Any, **kwargs: Any
    ) -> tarfile.TarInfo:
        """Describe a file as written a day later by another account.

        Args:
            self: Archive being written.
            *args: Positional `gettarinfo` arguments.
            **kwargs: Keyword `gettarinfo` arguments.

        Returns:
            Member header with a later time and a different owner.
        """
        member = gettarinfo(self, *args, **kwargs)
        member.mtime += 86400
        member.uid += 1000
        member.gid += 1000
        member.uname = "someone"
        member.gname = "else"
        return member

    monkeypatch.setattr(tarfile.TarFile, "gettarinfo", later_and_elsewhere)
    # A different umask changes the modes of the files that export writes.
    previous = os.umask(0o077)
    try:
        second = export_sigmf_archive(
            store, tmp_path / "second" / "paired", collection_name="paired"
        )
    finally:
        os.umask(previous)
    assert second.read_bytes() == first.read_bytes()
    with tarfile.open(first) as archive:
        members = archive.getmembers()
    assert [(member.name, member.mode) for member in members] == [
        ("paired", 0o755),
        ("paired/paired.sigmf-collection", 0o644),
        ("paired/rec.sigmf-data", 0o644),
        ("paired/rec.sigmf-meta", 0o644),
    ]
    for member in members:
        assert (member.uid, member.gid, member.mtime) == (0, 0, 0)
        assert (member.uname, member.gname) == ("", "")
