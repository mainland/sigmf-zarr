"""Independent metadata, index decoding, and bounded opening contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from zarr.core.array import Array

from sigmf_zarr import SigMFRecording, SigMFZarrStore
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
    ("selection", "expected"),
    [
        (1, ["QPSK"]),
        (-1, ["BPSK"]),
        ([2, 1, 2, 0], ["BPSK", "QPSK", "BPSK", "BPSK"]),
        ((-1, 1), ["BPSK", "QPSK"]),
        ([], []),
        (slice(None, None, -1), ["BPSK", "QPSK", "BPSK"]),
        (slice(0, 3, 2), ["BPSK", "BPSK"]),
        (slice(2, 1), []),
    ],
)
def test_decode_selection(
    recording: SigMFRecording, selection: Any, expected: list[str]
) -> None:
    """Decode bounded selections while preserving order and shape.

    Args:
        recording: Example recording.
        selection: Requested positions.
        expected: Corresponding labels.
    """
    result = recording.decode_index("class_id", selection=selection)
    assert result.ndim == 1
    assert result.tolist() == expected
    assert recording.index("class_id").dtype == np.dtype("int16")


@pytest.mark.parametrize("selection", [3, -4, [0, 2**100]])
def test_decode_rejects_out_of_range_positions(
    recording: SigMFRecording, selection: Any
) -> None:
    """Reject invalid positions before narrowing their integer dtype.

    Args:
        recording: Example recording.
        selection: Invalid position selection.
    """
    with pytest.raises(IndexError):
        recording.decode_index("class_id", selection=selection)


@pytest.mark.parametrize("selection", [True, [0, True], [1.0], "1"])
def test_decode_rejects_noninteger_positions(
    recording: SigMFRecording, selection: Any
) -> None:
    """Do not interpret Boolean masks or floats as positional selections.

    Args:
        recording: Example recording.
        selection: Invalid selection type.
    """
    with pytest.raises(TypeError):
        recording.decode_index("class_id", selection=selection)


def test_decoding_checks_selected_values_only(
    recording: SigMFRecording,
) -> None:
    """An invalid category outside the selection does not trigger a full scan.

    Args:
        recording: Example recording.
    """
    with recording.mutate_index("class_id") as index:
        index[1] = 99
    assert recording.decode_index("class_id", selection=[2, 0]).tolist() == [
        "BPSK",
        "BPSK",
    ]
    with pytest.raises(ValueError, match="outside"):
        recording.decode_index("class_id", selection=1)
    assert recording.index("class_id")[1] == 99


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
