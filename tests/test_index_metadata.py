"""Independent metadata, index decoding, and bounded opening contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from zarr.core.array import Array

from sigmf_zarr import SigMFRecording, SigMFZarrStore, validate_store
from sigmf_zarr.indexes import validate_categorical_values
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
