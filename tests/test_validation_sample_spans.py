"""Validation reports the sample spans that export would refuse."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import zarr

from sigmf_zarr.json import JSONObject
from sigmf_zarr.sigmf import export_sigmf
from sigmf_zarr.store import SigMFZarrStore, ZarrFormat
from sigmf_zarr.validation import validate_store

_GLOBAL: JSONObject = {"core:datatype": "rf32_le", "core:version": "1.2.0"}


def _make_store(
    tmp_path: Path, *, batched: bool, zarr_format: ZarrFormat = 3
) -> Path:
    """Create a store with one recording of eight samples.

    Args:
        tmp_path: Temporary directory.
        batched: Whether the recording has an item axis of two items.
        zarr_format: Physical Zarr format.

    Returns:
        Store path.
    """
    path = tmp_path / "store.zarr"
    with SigMFZarrStore.create(path, zarr_format=zarr_format) as store:
        recording = store.recordings.create(
            "rec",
            batched=batched,
            sample_dtype="f4",
            sample_shape=(8,),
            sample_axes=("time",),
            global_metadata=_GLOBAL,
            captures=[{"core:sample_start": 0}],
        )
        if batched:
            recording.append_samples(np.zeros((2, 8), dtype="f4"))
        else:
            recording.set_samples(np.zeros(8, dtype="f4"))
    return path


def _edit(path: Path, key: str, value: object) -> None:
    """Replace a recording attribute as another tool would.

    Args:
        path: Store path.
        key: Attribute name.
        value: New value.
    """
    group = zarr.open_group(path, path="recordings/rec", mode="r+")
    if key == "global":
        # Keep the SigMF-Zarr fields that the recording requires.
        value = {
            **cast(JSONObject, group.attrs["global"]),
            **cast(JSONObject, value),
        }
    group.attrs[key] = cast(Any, value)


def _messages(path: Path) -> list[str]:
    """Return the validation messages of a store.

    Args:
        path: Store path.

    Returns:
        Issue messages.
    """
    return [issue.message for issue in validate_store(path).issues]


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        (
            "captures",
            [{"core:sample_start": 0.0}],
            "capture 0 field 'core:sample_start' must be an integer",
        ),
        (
            "captures",
            [{"core:sample_start": 0, "core:sample_count": 8.0}],
            "capture 0 field 'core:sample_count' must be an integer",
        ),
        (
            "captures",
            [{"core:sample_start": 9}],
            "capture 0 starts at sample 9, outside sample range 0..8",
        ),
        (
            "captures",
            [{"core:sample_start": 4, "core:sample_count": 8}],
            "capture 0 ends at sample 12, beyond sample end 8",
        ),
        (
            "captures",
            [{"core:sample_start": 0, "core:sample_count": 4}],
            "Capture metadata describes 4 samples",
        ),
        (
            "annotations",
            [{"core:sample_start": 6, "core:sample_count": 4}],
            "annotation 0 ends at sample 10, beyond sample end 8",
        ),
    ],
)
def test_unbatched_span_issues(
    tmp_path: Path,
    zarr_format: ZarrFormat,
    key: str,
    value: object,
    message: str,
) -> None:
    """Report each span problem of an unbatched recording once.

    Args:
        tmp_path: Temporary directory.
        zarr_format: Physical Zarr format.
        key: Recording attribute to replace.
        value: Replacement written by another tool.
        message: Expected part of the issue message.
    """
    path = _make_store(tmp_path, batched=False, zarr_format=zarr_format)
    assert validate_store(path).valid
    _edit(path, key, value)
    issues = _messages(path)
    assert len(issues) == 1
    assert message in issues[0]


def test_unbatched_offset_must_be_an_integer(tmp_path: Path) -> None:
    """Report a fractional `core:offset`.

    Args:
        tmp_path: Temporary directory.
    """
    path = _make_store(tmp_path, batched=False)
    _edit(path, "global", {"core:offset": 0.0})
    issues = _messages(path)
    assert len(issues) == 1
    assert "'core:offset' must be an integer" in issues[0]


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        (
            "captures",
            [{"core:sample_start": 0.0}],
            "capture 0 field 'core:sample_start' must be an integer",
        ),
        (
            "captures",
            [{"core:sample_start": 0, "core:sample_count": 1.5}],
            "capture 0 field 'core:sample_count' must be an integer",
        ),
        (
            "global",
            {"core:offset": 0.0},
            "'core:offset' must be an integer",
        ),
        (
            "captures",
            [
                {"core:sample_start": 0, "core:sample_count": 4},
            ],
            "item 0: Capture metadata describes 4 samples",
        ),
        (
            "captures",
            [{"core:sample_start": 0, "core:sample_count": 12}],
            "item 0: capture 0 ends at sample 12, beyond sample end 8",
        ),
        (
            "annotations",
            [{"core:sample_start": 6, "core:sample_count": 4}],
            "item 0: annotation 0 ends at sample 10, beyond sample end 8",
        ),
    ],
)
def test_batched_shared_span_issues(
    tmp_path: Path, key: str, value: object, message: str
) -> None:
    """Report shared metadata problems of a batched recording.

    Shared capture starts index items, so a start of one is not compared with
    the time length.

    Args:
        tmp_path: Temporary directory.
        key: Recording attribute to replace.
        value: Replacement written by another tool.
        message: Expected part of the issue message.
    """
    path = _make_store(tmp_path, batched=True)
    assert validate_store(path).valid
    _edit(path, key, value)
    issues = _messages(path)
    assert len(issues) == 1
    assert message in issues[0]


def test_batched_shared_start_is_an_item_index(tmp_path: Path) -> None:
    """Accept a shared capture start beyond the time length.

    Args:
        tmp_path: Temporary directory.
    """
    path = _make_store(tmp_path, batched=True)
    _edit(
        path,
        "captures",
        [{"core:sample_start": 0}, {"core:sample_start": 1}],
    )
    assert validate_store(path).valid
    for item in range(2):
        export_sigmf(
            SigMFZarrStore.open(path),
            "rec",
            tmp_path / f"item{item}",
            item_index=item,
        )


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (
            {
                "annotations": [
                    {"core:sample_start": 6, "core:sample_count": 4}
                ]
            },
            "item 1: annotation 0 ends at sample 10",
        ),
        (
            {"captures": [{"core:sample_start": 0, "core:sample_count": 4}]},
            "item 1: Capture metadata describes 4 samples",
        ),
        (
            {"captures": [{"core:sample_start": 12}]},
            "item 1: capture 1 starts at sample 12, outside sample range",
        ),
    ],
)
def test_batched_item_span_issues(
    tmp_path: Path, entry: JSONObject, message: str
) -> None:
    """Report a per-item entry that export of the item would refuse.

    Args:
        tmp_path: Temporary directory.
        entry: Per-item metadata bundle written by another tool.
        message: Expected part of the issue message.
    """
    path = _make_store(tmp_path, batched=True)
    with SigMFZarrStore.open(path, mode="r+") as store:
        store.recordings["rec"].set_item_metadata_entry(0, {})
        store.recordings["rec"].set_item_metadata_entry(
            1, {"global": {"core:offset": 0}}
        )
    group = zarr.open_group(path, path="recordings/rec", mode="r+")
    cast(Any, group["item_metadata"])[1] = json.dumps(entry)
    issues = _messages(path)
    assert len(issues) == 1
    assert message in issues[0]


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_item_schema_checked_by_setter_and_validation(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Reject invalid projected fields and report externally stored ones.

    Args:
        tmp_path: Temporary directory.
        zarr_format: Physical Zarr format.
    """
    path = _make_store(tmp_path, batched=True, zarr_format=zarr_format)
    with SigMFZarrStore.open(path, mode="r+") as store:
        recording = store.recordings["rec"]
        recording.set_item_metadata_entry(0, {})
        with pytest.raises(ValueError, match="not-a-dtype"):
            recording.set_item_metadata_entry(
                1, {"global": {"core:datatype": "not-a-dtype"}}
            )
        with pytest.raises(ValueError, match="core:sample_start"):
            recording.set_item_metadata_entry(1, {"captures": [{}]})
        assert recording.get_item_metadata(1) == {}
    group = zarr.open_group(path, path="recordings/rec", mode="r+")
    cast(Any, group["item_metadata"])[1] = json.dumps(
        {"global": {"core:datatype": "not-a-dtype"}}
    )
    issues = _messages(path)
    assert len(issues) == 1
    assert "not-a-dtype" in issues[0]


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_offset_changes_check_projected_item_spans(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """A global or per-item offset change cannot strand an annotation.

    Args:
        tmp_path: Temporary directory.
        zarr_format: Physical Zarr format.
    """
    path = _make_store(tmp_path, batched=True, zarr_format=zarr_format)
    with SigMFZarrStore.open(path, mode="r+") as store:
        recording = store.recordings["rec"]
        recording.set_item_metadata_entry(
            0, {"annotations": [{"core:sample_start": 2}]}
        )
        with pytest.raises(ValueError, match="annotation 0 starts"):
            recording.set_global_field("core:offset", 4)
        assert recording.global_metadata.get("core:offset") is None

        recording.set_item_metadata_entry(0, {})
    group = zarr.open_group(path, path="recordings/rec", mode="r+")
    group.attrs["annotations"] = [{"core:sample_start": 2}]
    with SigMFZarrStore.open(path, mode="r+") as store:
        recording = store.recordings["rec"]
        with pytest.raises(ValueError, match="annotation 0 starts"):
            recording.set_item_metadata_entry(
                0, {"global": {"core:offset": 4}}
            )
        assert recording.get_item_metadata(0) == {}


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_shared_offset_checks_annotations_without_item_metadata(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """A batched shared offset change checks shared time annotations.

    Args:
        tmp_path: Temporary directory.
        zarr_format: Physical Zarr format.
    """
    path = _make_store(tmp_path, batched=True, zarr_format=zarr_format)
    group = zarr.open_group(path, path="recordings/rec", mode="r+")
    group.attrs["annotations"] = [{"core:sample_start": 2}]
    with SigMFZarrStore.open(path, mode="r+") as store:
        recording = store.recordings["rec"]
        with pytest.raises(ValueError, match="annotation 0 starts"):
            recording.set_global_field("core:offset", 4)
        assert recording.global_metadata.get("core:offset") is None


def test_accepted_recordings_export_without_force(tmp_path: Path) -> None:
    """Export every recording that validation accepts.

    Args:
        tmp_path: Temporary directory.
    """
    path = _make_store(tmp_path, batched=False)
    _edit(
        path,
        "captures",
        [
            {"core:sample_start": 0, "core:sample_count": 4},
            {"core:sample_start": 4, "core:sample_count": 4},
        ],
    )
    assert validate_store(path).valid
    export_sigmf(SigMFZarrStore.open(path), "rec", tmp_path / "out")
