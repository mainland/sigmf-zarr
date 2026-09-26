"""Tests for complete-store validation and integrity CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import zarr

from sigmf_zarr.integrity import INTEGRITY_ATTR
from sigmf_zarr.json import JSONObject, json_object
from sigmf_zarr.store import SigMFZarrStore
from sigmf_zarr.store._common import ZarrFormat
from sigmf_zarr.validation import (
    ValidationIssue,
    ValidationReport,
    validate_store,
)


def test_validation_walk_uses_zarr_file_url_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Walk the directory behind a local URL before validating the store.

    Args:
        tmp_path: Temporary working directory.
        monkeypatch: Select the base directory for authority-bearing URLs.
    """
    import sigmf_zarr.validation as validation

    monkeypatch.chdir(tmp_path)
    path = Path("data%20set")
    with SigMFZarrStore.create(path):
        pass
    url = "file://host/data%20set?query#fragment"
    visited = []
    walk = validation._local_file_issues

    def record_walk(
        root: Path,
    ) -> list[validation.ValidationIssue]:
        """Record each directory the public validator inspects.

        Args:
            root: Directory passed to the validator.

        Returns:
            Validation issues returned by the directory walk.
        """
        visited.append(root.resolve())
        return walk(root)

    monkeypatch.setattr(validation, "_local_file_issues", record_walk)
    assert validate_store(url).valid
    with SigMFZarrStore.open(url) as store:
        assert validate_store(store).valid
    assert visited == [path.resolve(), path.resolve()]


def _validation_store(tmp_path: Path) -> tuple[object, SigMFZarrStore]:
    """Create a small conforming store for validation tests.

    Args:
        tmp_path: Pytest temporary path fixture.

    Returns:
        Store path and opened writable store.
    """
    store_path = tmp_path / "validation.zarr"
    store = SigMFZarrStore.create(store_path, overwrite=True)
    # One chunk holds the whole sample array, so tests of the read limit see
    # only the logical array size.
    recording = store.recordings.create(
        "rec",
        sample_shape=(4,),
        sample_axes=("time",),
        global_metadata={"core:datatype": "rf32_le"},
        sample_chunks=(4,),
    )
    recording.set_samples(np.arange(4, dtype=np.float32))
    recording.add_index(
        "quality",
        np.arange(4, dtype=np.int8),
        axis="time",
        field="test:quality",
    )
    store.update_integrity()
    return store_path, store


def test_validate_store_reports_dtype_and_index_corruption(
    tmp_path: Path,
) -> None:
    """Validation should aggregate resource paths for malformed content.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    _, store = _validation_store(tmp_path)
    recording = store.recordings.open("rec")
    metadata = dict(recording.global_metadata)
    metadata["sigmf-zarr:dtype"] = "<f8"
    recording._raw_group.attrs["global"] = metadata
    recording._indexes_group["quality"].attrs["axis"] = "missing"

    report = validate_store(store)

    assert report.valid is False
    assert any(issue.path == "recordings/rec" for issue in report.issues)
    assert "dtype" in report.format()


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_validation_rejects_sha512_with_trailing_text(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Structural validation must enforce the managed SHA-512 length rule.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical storage format.
    """
    path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(path, zarr_format=zarr_format)
    recording = store.recordings.create("rec", sample_shape=(2,))
    metadata = dict(recording.global_metadata)
    metadata["core:sha512"] = "0" * 128 + "junk"
    recording._raw_group.attrs["global"] = metadata
    report = validate_store(path)
    assert any("core:sha512" in issue.message for issue in report.issues)


@pytest.mark.parametrize("section", ["captures", "annotations"])
def test_reserved_signal_fields_rejected_by_validation(
    tmp_path: Path, section: str
) -> None:
    """The extension namespace is reserved in both signal metadata sections.

    Args:
        tmp_path: Pytest temporary path fixture.
        section: SigMF signal metadata section.
    """
    path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(path)
    value: JSONObject = {"core:sample_start": 0, "sigmf-zarr:unknown": "bad"}
    recording = store.recordings.create("rec", sample_shape=(2,))
    recording.set_samples(np.arange(2, dtype=np.float32))
    recording._raw_group.attrs[section] = [value]
    report = validate_store(path)
    assert any("reserved" in issue.message for issue in report.issues)


@pytest.mark.parametrize("section", ["captures", "annotations"])
def test_reserved_per_item_signal_fields_rejected(
    tmp_path: Path, section: str
) -> None:
    """The managed per-item setter rejects fields reserved by the extension.

    Args:
        tmp_path: Pytest temporary path fixture.
        section: SigMF signal metadata section.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    recording = store.recordings.create(
        "rec", batched=True, sample_shape=(2,), sample_axes=("time",)
    )
    recording.append_samples(np.zeros((1, 2), dtype=np.float32))
    value: JSONObject = {"core:sample_start": 0, "sigmf-zarr:unknown": "bad"}
    with pytest.raises(ValueError, match="reserved"):
        recording.set_item_metadata_entry(0, {section: [value]})


@pytest.mark.parametrize("field", ["metadata", "recording_ids"])
def test_collection_requires_declared_attributes(
    tmp_path: Path, field: str
) -> None:
    """Report absent collection fields instead of substituting defaults.

    Args:
        tmp_path: Pytest temporary directory.
        field: Required collection attribute to remove.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    collection = store.collections.create("all")
    # A failed managed mutation restores the field, so remove it the way an
    # external writer would.
    del collection._raw_group.attrs[field]
    report = validate_store(store)
    assert not report.valid
    assert report.collections_checked == 1
    assert report.issues[0].path == "collections/all"
    assert field in report.issues[0].message


def _damage_metadata_document(group_path: Path, damage: str) -> None:
    """Make one group's attribute document unreadable.

    Args:
        group_path: Local Zarr group directory.
        damage: Kind of damage to apply.
    """
    v3_document = group_path / "zarr.json"
    document = v3_document if v3_document.exists() else group_path / ".zattrs"
    text = document.read_text()
    if damage == "truncated":
        document.write_text(text[: len(text) // 2])
        return
    value = "9" * 5000 if damage == "long-integer" else "[" * 100_000
    if damage == "deep":
        value += "]" * 100_000
    decoded = json.loads(text)
    decoded.pop("attributes" if document is v3_document else "x:bad", None)
    encoded = json.dumps(decoded)
    document.write_text(encoded[:-1] + f', "x:bad": {value}}}')


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("damage", ["truncated", "long-integer", "deep"])
@pytest.mark.parametrize("kind", ["recordings", "collections"])
def test_validation_reports_unreadable_child_documents(
    tmp_path: Path, zarr_format: int, damage: str, kind: str
) -> None:
    """One unreadable child document must not hide the other resources.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        damage: Kind of damage to apply.
        kind: Resource container holding the damaged child.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(
        store_path, zarr_format=cast(ZarrFormat, zarr_format)
    )
    for name in ("bad", "good"):
        store.recordings.create(name, sample_shape=(4,))
    for name in ("bad", "good"):
        store.collections.create(name, recording_ids=["good"])
    _damage_metadata_document(store_path / kind / "bad", damage)

    report = validate_store(store_path)

    assert [issue.path for issue in report.issues] == [f"{kind}/bad"]
    assert report.recordings_checked == 2
    assert report.collections_checked == 2


@pytest.mark.parametrize(
    ("zarr_format", "name"),
    [
        (2, ".zarray"),
        (2, ".zmetadata"),
        (2, "zarr.json"),
        (3, ".zarray"),
        (3, ".zattrs"),
        (3, ".zgroup"),
        (3, ".zmetadata"),
    ],
)
@pytest.mark.parametrize("kind", ["recordings", "collections"])
def test_validation_reports_reserved_child_names(
    tmp_path: Path, zarr_format: int, name: str, kind: str
) -> None:
    """A child named like a Zarr metadata document is reported.

    The API rejects these names, so another tool must write such a child. Zarr
    format 2 omits it from group listings.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        name: Reserved name that the format can hold as a child group.
        kind: Resource container holding the child.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(
        store_path, zarr_format=cast(ZarrFormat, zarr_format)
    )
    for recording_name in ("other", "good"):
        store.recordings.create(recording_name, sample_shape=(4,))
    for collection_name in ("other", "good"):
        store.collections.create(collection_name, recording_ids=["good"])
    (store_path / kind / "other").rename(store_path / kind / name)

    report = validate_store(store_path)

    assert [(issue.path, issue.message) for issue in report.issues] == [
        (f"{kind}/{name}", "name is reserved for Zarr metadata documents")
    ]
    assert report.recordings_checked == 2
    assert report.collections_checked == 2


def test_report_format_escapes_control_characters() -> None:
    """Formatted issue paths and messages contain no control characters."""
    report = ValidationReport(
        issues=(ValidationIssue("recordings/a\x1b[2K", "bad\r\x07\u202e"),),
        recordings_checked=1,
        collections_checked=0,
        indexes_checked=0,
    )
    lines = report.format().split("\n")
    assert lines[1] == "recordings/a\\x1b[2K: bad\\r\\x07\\u202e"


def test_validation_reports_symbolic_links(tmp_path: Path) -> None:
    """Links planted below a local store root are reported, not followed.

    A writable open would write chunks through the linked directory.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    _validation_store(tmp_path)
    store_path = tmp_path / "validation.zarr"
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "notes.txt").write_text("keep")
    chunks = store_path / "recordings" / "rec" / "samples" / "c"
    chunks.rename(victim / "c")
    chunks.symlink_to(victim / "c", target_is_directory=True)
    document = store_path / "indexes" / "zarr.json"
    document.rename(victim / "zarr.json")
    document.symlink_to(victim / "zarr.json")

    report = validate_store(store_path)

    assert [(issue.path, issue.message) for issue in report.issues] == [
        ("indexes/zarr.json", "symbolic link below the store root"),
        ("recordings/rec/samples/c", "symbolic link below the store root"),
    ]


def _set_attribute(
    group: zarr.Group, key: str, field: str | None, value: object
) -> None:
    """Replace one attribute, or one field of a global metadata attribute.

    Args:
        group: Group to edit.
        key: Attribute name.
        field: Field of a `global` attribute to replace, or None to replace the
            whole attribute.
        value: New value.
    """
    if field is None:
        group.attrs[key] = cast(Any, value)
        return
    metadata = json_object(group.attrs[key], name=key)
    metadata[field] = cast(Any, value)
    group.attrs[key] = metadata


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    ("key", "field", "value", "message"),
    [
        (
            "global",
            "core:sample_rate",
            "1e6",
            "$.global['core:sample_rate']: '1e6' is not of type 'number'",
        ),
        ("global", "core:datatype", "cf33_le", "$.global['core:datatype']"),
        ("global", "core:version", "1.2", "$.global['core:version']"),
        (
            "global",
            "core:sha512",
            12345,
            "$.global['core:sha512']: 12345 is not of type 'string'",
        ),
        (
            "captures",
            None,
            [{"core:sample_start": "0"}],
            "$.captures[0]['core:sample_start']",
        ),
        (
            "annotations",
            None,
            [{"core:sample_start": 0, "core:sample_count": "2"}],
            "$.annotations[0]['core:sample_count']",
        ),
        (
            "captures",
            None,
            [{"core:sample_start": 2}, {"core:sample_start": 0}],
            "captures has incorrect sample start ordering",
        ),
    ],
)
def test_validation_applies_sigmf_core_schema(
    tmp_path: Path,
    zarr_format: ZarrFormat,
    key: str,
    field: str | None,
    value: object,
    message: str,
) -> None:
    """Core metadata that export would reject is reported.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        key: Recording attribute to edit.
        field: Global metadata field to edit, or None.
        value: Value written by another tool.
        message: Expected part of the issue message.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, zarr_format=zarr_format)
    store.recordings.create(
        "rec",
        sample_shape=(4,),
        global_metadata={"core:datatype": "rf32_le", "core:version": "1.2.0"},
    )
    assert validate_store(store_path).valid
    group = zarr.open_group(store_path, path="recordings/rec", mode="r+")
    _set_attribute(group, key, field, value)

    report = validate_store(store_path)

    assert [issue.path for issue in report.issues] == ["recordings/rec"]
    assert report.issues[0].message.startswith(
        "metadata does not satisfy the SigMF schema: "
    )
    assert message in report.issues[0].message


def test_validation_schema_permits_absent_datatype_and_namespaces(
    tmp_path: Path,
) -> None:
    """Fields that SigMF-Zarr leaves optional are not schema issues.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path)
    store.recordings.create(
        "rec",
        sample_shape=(4,),
        global_metadata={"undeclared:field": 1},
        captures=[{"core:sample_start": 0}, {"core:sample_start": 0}],
    )

    assert validate_store(store_path).issues == ()


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    "damage",
    [
        "checksum",
        "extensions",
        "indexes",
        "integrity",
        "unit",
        "checksum-list",
        "checksum-object",
    ],
)
def test_validation_reports_documented_requirements(
    tmp_path: Path, zarr_format: ZarrFormat, damage: str
) -> None:
    """States that the format calls invalid are reported.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        damage: Requirement that another tool violates.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, zarr_format=zarr_format)
    recording = store.recordings.create(
        "rec", sample_shape=(4,), sample_checksum=None
    )
    recording.add_index("snr", np.zeros(4), axis="time", field="x:snr")
    group = zarr.open_group(store_path, path="recordings/rec", mode="r+")
    path = "recordings/rec"
    if damage == "checksum":
        metadata = json_object(group.attrs["global"], name="global")
        del metadata["sigmf-zarr:checksum"]
        group.attrs["global"] = metadata
        expected = "global metadata requires 'sigmf-zarr:checksum'"
    elif damage in {"extensions", "indexes"}:
        del group[damage]
        expected = f"recording requires the {damage!r} group"
    elif damage == "integrity":
        group.attrs[INTEGRITY_ATTR] = ["sha512"]
        expected = "'integrity' attribute must be a JSON object"
    elif damage == "unit":
        cast(zarr.Array[Any], group["indexes/snr"]).attrs["unit"] = 5
        path = "recordings/rec/indexes/snr"
        expected = "index 'unit' attribute must be a string"
    else:
        value = ["crc32c"] if damage == "checksum-list" else {"a": 1}
        _set_attribute(group, "global", "sigmf-zarr:checksum", value)
        expected = (
            "Recording 'rec' has unsupported 'sigmf-zarr:checksum' "
            f"metadata: {value!r}"
        )

    report = validate_store(store_path)

    assert [(issue.path, issue.message) for issue in report.issues] == [
        (path, expected)
    ]


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("kind", ["recordings", "collections"])
def test_validation_reports_arrays_among_resources(
    tmp_path: Path, zarr_format: ZarrFormat, kind: str
) -> None:
    """Recording and collection containers hold only groups.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        kind: Resource container holding the array.
    """
    store_path = tmp_path / "store.zarr"
    SigMFZarrStore.create(store_path, zarr_format=zarr_format)
    group = zarr.open_group(store_path, path=kind, mode="r+")
    group.create_array("junk", shape=(3,), dtype="i4")

    report = validate_store(store_path)

    assert [(issue.path, issue.message) for issue in report.issues] == [
        (f"{kind}/junk", f"{kind} must contain only groups")
    ]


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_validation_reports_non_object_store_integrity(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Root and collection `integrity` attributes must be objects.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, zarr_format=zarr_format)
    store.recordings.create("rec", sample_shape=(4,))
    store.collections.create("col", recording_ids=["rec"])
    zarr.open_group(store_path, mode="r+").attrs[INTEGRITY_ATTR] = "sha512"
    zarr.open_group(store_path, path="collections/col", mode="r+").attrs[
        INTEGRITY_ATTR
    ] = 1

    report = validate_store(store_path)

    assert [(issue.path, issue.message) for issue in report.issues] == [
        ("/", "'integrity' attribute must be a JSON object"),
        ("collections/col", "'integrity' attribute must be a JSON object"),
    ]
