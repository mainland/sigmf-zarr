"""Tests for format rules that creation, opening, and validation enforce."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import zarr

from sigmf_zarr.json import json_object
from sigmf_zarr.store import SigMFZarrStore
from sigmf_zarr.store._common import ZarrFormat
from sigmf_zarr.validation import ValidationReport, validate_store

FORMATS = pytest.mark.parametrize("zarr_format", [2, 3])
"""Run a test once for each physical Zarr format."""


def _issues(report: ValidationReport) -> list[tuple[str, str]]:
    """Return the paths and messages of a report.

    Args:
        report: Validation report.

    Returns:
        Issue paths paired with messages.
    """
    return [(issue.path, issue.message) for issue in report.issues]


def _raw_group(store_path: Path, path: str) -> zarr.Group:
    """Open a group for editing as another Zarr tool would.

    Args:
        store_path: Store root.
        path: Group path relative to the root.

    Returns:
        Writable group.
    """
    return zarr.open_group(store_path, path=path, mode="r+")


def _set_global_field(group: zarr.Group, field: str, value: object) -> None:
    """Replace one field of a recording's `global` attribute.

    Args:
        group: Recording group.
        field: Global metadata field.
        value: New value.
    """
    metadata = json_object(group.attrs["global"], name="global")
    metadata[field] = cast(Any, value)
    group.attrs["global"] = metadata


_STRUCTURED = np.array(
    [(10, -20), (11, -21)], dtype=[("lat", "<i4"), ("lon", "<i4")]
)
"""Structured values that array hashes cannot describe."""


@FORMATS
@pytest.mark.parametrize("values", [_STRUCTURED, np.zeros(2, dtype="V4")])
@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
def test_structured_and_void_arrays_are_rejected(
    tmp_path: Path, zarr_format: ZarrFormat, values: np.ndarray[Any, Any]
) -> None:
    """Writers reject, and validation reports, structured array dtypes.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        values: Structured or void values.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, zarr_format=zarr_format)
    recording = store.recordings.create("rec", sample_shape=(2,))
    store.update_integrity()

    with pytest.raises(ValueError, match="Structured and void dtypes"):
        recording.add_extension_array("x/position", values)
    with pytest.raises(ValueError, match="Structured and void dtypes"):
        recording.add_index("pos", values, axis="time", field="x:pos")
    with pytest.raises(ValueError, match="Structured and void dtypes"):
        store.add_index("pos", values)
    assert store.verify_integrity() is True

    _raw_group(store_path, "recordings/rec/extensions").create_array(
        "position", data=values
    )
    assert _issues(validate_store(store_path, verify_integrity=False)) == [
        (
            "recordings/rec/extensions/position",
            "structured and void array dtypes are not permitted",
        )
    ]


def _single_recording(store_path: Path, zarr_format: ZarrFormat) -> None:
    """Create a store with one small unbatched recording.

    Args:
        store_path: Store root.
        zarr_format: Physical Zarr format.
    """
    SigMFZarrStore.create(
        store_path, zarr_format=zarr_format
    ).recordings.create("rec", sample_shape=(4,), sample_dtype=np.int8)


@FORMATS
def test_schema_version_must_be_integer(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """The floating-point value `1.0` is not the schema version `1`.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store_path = tmp_path / "store.zarr"
    _single_recording(store_path, zarr_format)
    _raw_group(store_path, "").attrs["schema_version"] = 1.0

    with pytest.raises(ValueError, match="schema version"):
        validate_store(store_path)


@FORMATS
@pytest.mark.parametrize(
    "spelling", ["int8", "i1", "=i1", ">i1", "<i1", "b", "byte"]
)
def test_sample_dtype_must_be_canonical(
    tmp_path: Path, zarr_format: ZarrFormat, spelling: str
) -> None:
    """Only the NumPy `.str` form of the sample dtype is accepted.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        spelling: Non-canonical spelling of `|i1`.
    """
    store_path = tmp_path / "store.zarr"
    _single_recording(store_path, zarr_format)
    group = _raw_group(store_path, "recordings/rec")
    _set_global_field(group, "sigmf-zarr:dtype", spelling)

    assert _issues(validate_store(store_path)) == [
        (
            "recordings/rec",
            f"Recording 'rec' 'sigmf-zarr:dtype' value {spelling!r} is not "
            "the canonical dtype string '|i1'",
        )
    ]


@FORMATS
def test_complex_dtype_with_iq_axis_is_rejected(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """A complex element already holds I and Q, so `iq` is contradictory.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, zarr_format=zarr_format)
    message = "must not contain an 'iq' axis"
    with pytest.raises(ValueError, match=message):
        store.recordings.create(
            "bad",
            sample_shape=(2, 8),
            sample_axes=("iq", "time"),
            sample_dtype=np.complex64,
        )
    assert "bad" not in store.recordings
    store.recordings.create(
        "rec",
        sample_shape=(2, 8),
        sample_axes=("channel", "time"),
        sample_dtype=np.complex64,
    )
    group = _raw_group(store_path, "recordings/rec")
    _set_global_field(group, "sigmf-zarr:sample-axes", ["iq", "time"])
    _set_global_field(group, "sigmf-zarr:num-channels", 1)
    channels = group["channels"]
    assert isinstance(channels, zarr.Group)
    for name in channels.group_keys():
        del group[f"channels/{name}"]

    with pytest.raises(ValueError, match=message):
        SigMFZarrStore.open(store_path, mode="r").recordings.open("rec")
    report = validate_store(store_path)
    assert [issue.path for issue in report.issues] == ["recordings/rec"]
    assert message in report.issues[0].message


_BAD_NAMES = ["line\nfeed", "escape\x1b[2J", "bell\x07", "surrogate\udc80"]
"""Names with control characters or a lone surrogate."""


@pytest.mark.parametrize("name", _BAD_NAMES)
def test_writers_reject_names_with_control_characters(
    tmp_path: Path, name: str
) -> None:
    """Resource and array names must be printable Unicode text.

    Args:
        tmp_path: Pytest temporary path fixture.
        name: Invalid name.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    recording = store.recordings.create("rec", sample_shape=(4,))
    message = "must not contain control characters or lone surrogates"

    with pytest.raises(ValueError, match=message):
        store.recordings.create(name, sample_shape=(4,))
    with pytest.raises(ValueError, match=message):
        store.collections.create(name, recording_ids=["rec"])
    with pytest.raises(ValueError, match=message):
        recording.add_index(f"q/{name}", np.zeros(4), axis="time", field="x")
    with pytest.raises(ValueError, match=message):
        recording.add_extension_array(name, np.zeros(2))
    with pytest.raises(ValueError, match=message):
        store.add_index(name, np.zeros(2))
    assert store.list_recordings() == ("rec",)


def _remove_node_document(
    store_path: Path, path: str, zarr_format: int
) -> None:
    """Delete a node's metadata document but keep its other keys.

    Args:
        store_path: Store root.
        path: Node path relative to the root.
        zarr_format: Physical Zarr format.
    """
    document = "zarr.json" if zarr_format == 3 else ".zgroup"
    (store_path / path / document).unlink()
    (store_path / path / ".zattrs").unlink(missing_ok=True)


@FORMATS
@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
def test_validation_reports_orphan_prefixes(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Keys under a resource name without node metadata are reported.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, zarr_format=zarr_format)
    store.recordings.create("rec", sample_shape=(4,))
    store.recordings.create("gone", sample_shape=(4,))
    store.collections.create("col", recording_ids=["rec"])
    _remove_node_document(store_path, "recordings/gone", zarr_format)
    _remove_node_document(store_path, "collections/col", zarr_format)

    assert _issues(validate_store(store_path)) == [
        (
            "collections/col",
            "keys exist under this name, but it has no Zarr node metadata",
        ),
        (
            "recordings/gone",
            "keys exist under this name, but it has no Zarr node metadata",
        ),
    ]


@FORMATS
@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (
            {"core:version": 7},
            "$.collection['core:version']: 7 is not of type 'string'",
        ),
        (
            {"core:description": ["a"]},
            "$.collection['core:description']: ['a'] is not of type 'string'",
        ),
    ],
)
def test_validation_applies_sigmf_collection_schema(
    tmp_path: Path,
    zarr_format: ZarrFormat,
    metadata: dict[str, Any],
    message: str,
) -> None:
    """Collection metadata that export would reject is reported.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        metadata: Collection metadata.
        message: Expected issue detail.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, zarr_format=zarr_format)
    store.recordings.create("rec", sample_shape=(4,))
    store.collections.create("col", recording_ids=["rec"], metadata=metadata)

    prefix = "metadata does not satisfy the SigMF collection schema: "
    assert _issues(validate_store(store_path)) == [
        ("collections/col", prefix + message)
    ]


def test_collection_schema_permits_absent_version(tmp_path: Path) -> None:
    """Export supplies `core:version`, so a collection may omit it.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path)
    store.recordings.create("rec", sample_shape=(4,))
    store.collections.create(
        "col",
        recording_ids=["rec"],
        metadata={"core:description": "pair", "x:field": [1, 2]},
    )

    assert validate_store(store_path).issues == ()


@FORMATS
def test_collection_recording_ids_must_be_unique(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Writers reject, and validation reports, repeated recording IDs.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, zarr_format=zarr_format)
    store.recordings.create("rec", sample_shape=(4,))
    collection = store.collections.create("col", recording_ids=["rec"])
    message = "recording IDs must be unique"
    with pytest.raises(ValueError, match=message):
        store.collections.create("dup", recording_ids=["rec", "rec"])
    with pytest.raises(ValueError, match=message):
        collection.set_recording_ids(["rec", "rec"])
    _raw_group(store_path, "collections/col").attrs["recording_ids"] = [
        "rec",
        "rec",
    ]

    assert _issues(validate_store(store_path)) == [
        (
            "collections/col",
            "recording_ids must be unique, got ['rec'] more than once",
        )
    ]
