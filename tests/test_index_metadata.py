"""Independent metadata, index decoding, and bounded opening contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from zarr.core.array import Array

from sigmf_zarr import SigMFRecording, SigMFZarrStore, validate_store
from sigmf_zarr.indexes import validate_categorical_values
from sigmf_zarr.json import JSONObject
from sigmf_zarr.store import ZarrFormat


@pytest.fixture(params=[2, 3])
def recording(
    tmp_path: Path, request: pytest.FixtureRequest
) -> SigMFRecording:
    """Create a three-item recording in each physical format.

    Args:
        tmp_path: Temporary directory fixture.
        request: Parametrized physical format.

    Returns:
        Recording with JSON metadata and independently stored category IDs.
    """
    store = SigMFZarrStore.create(
        tmp_path / "data.zarr", zarr_format=cast(ZarrFormat, request.param)
    )
    result = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
        sample_axes=("iq", "time"),
        global_metadata={"example:class": "shared"},
    )
    result.append_samples(
        np.zeros((3, 2, 4), dtype=np.float32),
        item_metadata=[{"global": {"example:class": "JSON"}}, None, None],
    )
    result.add_index(
        "class_id",
        np.array([0, 1, 0], dtype=np.int16),
        axis="item",
        field="example:class",
        labels=["BPSK", "QPSK"],
        chunks=(1,),
    )
    return result


def test_discovery_reads_only_descriptors(
    recording: SigMFRecording, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Find all nested alternatives without reading values or certifying them.

    Args:
        recording: Example recording.
        monkeypatch: Patch fixture.
    """
    recording.add_index(
        "quality/alternative",
        [1, 0, 1],
        axis="item",
        field="example:class",
        labels=["BPSK", "QPSK"],
    )
    recording.add_index(
        "time_class",
        [0, 0, 1, 1],
        axis="time",
        field="example:class",
    )
    recording._indexes_group["quality/alternative"].attrs[
        "sigmf-zarr:valid"
    ] = False

    def no_read(*args: object, **kwargs: object) -> None:
        """Reject array payload reads during discovery.

        Args:
            *args: Positional arguments supplied by the caller.
            **kwargs: Keyword arguments supplied by the caller.

        Raises:
            AssertionError: If the operation attempts to read array data.
        """
        raise AssertionError("Discovery read an array payload")

    monkeypatch.setattr(Array, "__getitem__", no_read)
    assert recording.find_indexes("example:class") == (
        "class_id",
        "quality/alternative",
        "time_class",
    )
    assert recording.find_indexes("example:class", axis="item") == (
        "class_id",
        "quality/alternative",
    )
    assert recording.find_indexes("missing") == ()
    with pytest.raises(ValueError, match="invalid"):
        recording.index("quality/alternative")


@pytest.mark.parametrize(
    ("values", "labels"),
    [
        ([True], ["a"]),
        ([0.0], ["a"]),
        ([[0]], ["a"]),
        ([-1], ["a"]),
        ([1], ["a"]),
        ([0], None),
        ([0], "a"),
        ([0], [float("nan")]),
        ([0], []),
        (np.array([2**64 - 1], dtype=np.uint64), ["a"]),
    ],
)
def test_categorical_validation(values: Any, labels: object) -> None:
    """Reject malformed category values and lookup tables without storage.

    Args:
        values: Invalid category vector.
        labels: Lookup metadata to validate.
    """
    with pytest.raises(ValueError, match=r"Categorical|finite"):
        validate_categorical_values(values, labels=labels)


@pytest.mark.parametrize(
    "key",
    [
        "axis",
        "field",
        "labels",
        "unit",
        "kind",
        "sigmf-zarr:valid",
        "sigmf-zarr:invalid-reason",
    ],
)
def test_attributes_cannot_override_index_contract(
    recording: SigMFRecording, key: str
) -> None:
    """Invalid replacement attributes fail before touching the existing index.

    Args:
        recording: Example recording.
        key: Attribute owned by the index model.
    """
    recording.update_integrity()
    before = recording.integrity
    with pytest.raises(ValueError, match="override"):
        recording.add_index(
            "class_id",
            [1, 1, 1],
            axis="item",
            field="example:class",
            overwrite=True,
            attributes={key: "override"},
        )
    assert recording.index("class_id")[:].tolist() == [0, 1, 0]
    assert recording.integrity == before


def test_descriptive_attributes(recording: SigMFRecording) -> None:
    """Persist detached provenance without introducing a binding.

    Args:
        recording: Example recording.
    """
    attributes: dict[str, JSONObject] = {
        "measurement": {"definition": "source"}
    }
    index = recording.add_index(
        "snr",
        [1, 2, 3],
        axis="item",
        field="example:snr",
        attributes=attributes,
    )
    attributes["measurement"]["definition"] = "changed"
    assert index.attrs["measurement"] == {"definition": "source"}


def test_invalid_attributes_fail_before_replacement(
    recording: SigMFRecording,
) -> None:
    """Reject non-JSON provenance before deleting an existing array.

    Args:
        recording: Example recording.
    """
    with pytest.raises(ValueError, match="finite"):
        recording.add_index(
            "class_id",
            [1, 1, 1],
            axis="item",
            field="example:class",
            overwrite=True,
            attributes={"measurement": float("nan")},
        )
    assert recording.index("class_id")[:].tolist() == [0, 1, 0]


@pytest.mark.parametrize("key", ["field", "kind"])
def test_required_descriptors_are_checked_on_read_and_mutation(
    recording: SigMFRecording, key: str
) -> None:
    """Missing descriptors must prevent reads, validation, and certification.

    Args:
        recording: Example recording in either physical format.
        key: Required descriptor to remove.
    """
    original = recording.index("class_id").attrs[key]
    with (
        pytest.raises(ValueError, match=key),
        recording.mutate_index("class_id") as index,
    ):
        del index.attrs[key]
    with pytest.raises(ValueError, match="invalid"):
        recording.index("class_id")

    # A separately produced store may omit descriptors without an invalid
    # marker. Its reader must apply the same structural contract.
    array = recording._indexes_group["class_id"]
    del array.attrs["sigmf-zarr:valid"]
    with pytest.raises(ValueError, match=key):
        recording.index("class_id")
    report = validate_store(recording._store, require_integrity=True)
    assert not report.valid
    assert any(key in issue.message for issue in report.issues)
    with pytest.raises(ValueError, match=key):
        recording._store.update_integrity()

    with recording.mutate_index("class_id") as index:
        index.attrs[key] = original
    recording._store.update_integrity()
    assert validate_store(recording._store, require_integrity=True).valid


@pytest.mark.parametrize("key", ["field", "kind"])
@pytest.mark.parametrize("value", ["", None, 12])
def test_invalid_descriptors_do_not_replace_an_index(
    recording: SigMFRecording, key: str, value: Any
) -> None:
    """Reject malformed descriptors before changing an existing index.

    Args:
        recording: Example recording in either physical format.
        key: Required descriptor to replace.
        value: Invalid descriptor value.
    """
    recording._store.update_integrity()
    attributes = dict(recording.index("class_id").attrs)
    descriptors = {"field": "example:class", "kind": "metadata", key: value}
    with pytest.raises(ValueError, match=key):
        recording.add_index(
            "class_id", [1, 1, 1], axis="item", overwrite=True, **descriptors
        )
    np.testing.assert_array_equal(recording.index("class_id")[:], [0, 1, 0])
    assert dict(recording.index("class_id").attrs) == attributes
    assert recording._store.verify_integrity()


def test_validation_reports_non_group_containers(
    recording: SigMFRecording,
) -> None:
    """A recording `indexes` array is an issue rather than an exception.

    Args:
        recording: Example recording in either physical format.
    """
    group = recording._raw_group
    del group["indexes"]
    group.create_array("indexes", shape=(1,), dtype="int8")
    report = validate_store(recording._store)
    assert not report.valid
    assert [issue.path for issue in report.issues] == ["recordings/rec"]
    assert "'indexes' must be a group" in report.issues[0].message


def test_add_index_rejects_non_string_unit(recording: SigMFRecording) -> None:
    """The optional unit descriptor must be a string.

    Args:
        recording: Example recording.
    """
    with pytest.raises(ValueError, match="unit must be a string"):
        recording.add_index(
            "snr_db",
            np.zeros(3),
            axis="item",
            field="radioml:snr",
            unit=cast(Any, 5),
        )
    assert "snr_db" not in recording.indexes
