"""Optional CPU tensor adapter for dense, batched recordings."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypedDict, cast

import numpy as np
import numpy.typing as npt
from torch import Tensor, from_numpy

from sigmf_zarr._chunks import chunk_spans
from sigmf_zarr.indexes import validate_categorical_values
from sigmf_zarr.readonly import ReadOnlyArray
from sigmf_zarr.store import SigMFRecording


class RecordingItem(TypedDict):
    """One dense recording item, suitable for PyTorch default collation."""

    samples: Tensor
    """CPU samples in stored axis order, before optional transforms."""
    targets: dict[str, Tensor]
    """Explicitly selected numerical item targets."""

    item_index: int
    """Original position in the source recording."""


def _tensor_dtype(dtype: np.dtype[Any]) -> None:
    """Check that a numerical dtype has a lossless native PyTorch mapping.

    Args:
        dtype: Stored NumPy dtype.

    Raises:
        ValueError: If PyTorch cannot represent the numerical dtype.
    """
    if dtype.kind not in "biufc":
        raise ValueError(f"Unsupported tensor dtype: {dtype}")
    try:
        from_numpy(np.empty(0, dtype=dtype.newbyteorder("=")))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Unsupported tensor dtype: {dtype}") from error


def _tensor(values: npt.ArrayLike) -> Tensor:
    """Copy values into independent native-endian CPU tensor storage.

    Args:
        values: Numerical sample or target values.

    Returns:
        CPU tensor preserving shape, signedness, and precision.
    """
    array = np.asarray(values)
    # from_numpy shares its input buffer. Copy before exposing a writable
    # tensor so in-place transforms cannot modify a cached or shared read.
    return from_numpy(
        np.array(array, dtype=array.dtype.newbyteorder("="), copy=True)
    )


def _target_labels(array: ReadOnlyArray) -> tuple[str, ...] | None:
    """Validate the dense target descriptor and its optional lookup table.

    Args:
        array: Selected index array.

    Returns:
        Source string labels, or None for an uncategorized target.

    Raises:
        ValueError: If alignment, dtype, validity, or labels are unsupported.
    """
    if array.attrs.get("axis") != "item" or array.ndim != 1:
        raise ValueError("Targets must be one-dimensional item indexes")
    if "validity" in array.attrs:
        raise ValueError("Nullable item targets are not supported")
    _tensor_dtype(array.dtype)
    if "labels" not in array.attrs:
        return None
    table = validate_categorical_values(
        np.empty(0, dtype=array.dtype), labels=array.attrs["labels"]
    )
    if not table or any(
        not isinstance(value, str) or not value for value in table
    ):
        raise ValueError("Target labels must be nonempty strings")
    labels = cast(list[str], table)
    if len(set(labels)) != len(labels):
        raise ValueError("Target labels must be unique")
    return tuple(labels)


def _source_selection(
    recording: SigMFRecording,
    split: tuple[str, str | Sequence[str]] | None,
) -> range | npt.NDArray[np.intp]:
    """Select checked split assignments in source order without group scans.

    Args:
        recording: Source batched recording.
        split: Explicit split index and partition labels, or all items.

    Returns:
        Original item positions in source order. Without a split, a range
        stands for every item, so memory does not grow with the declared item
        count.

    Raises:
        ValueError: If split selection or stored assignments are invalid.
    """
    if split is None:
        return range(len(recording))
    # Untyped callers can pass any value.
    if not isinstance(split, tuple) or len(split) != 2:  # type: ignore[redundant-expr]
        raise ValueError("split must be None or an (index, partitions) tuple")
    name, partitions = split
    selected = (
        [partitions] if isinstance(partitions, str) else list(partitions)
    )
    view = recording.split(name)
    labels = view.labels
    if not selected or any(part not in labels for part in selected):
        raise ValueError("Select one or more named split partitions")
    ids = [labels.index(part) for part in selected]
    array = view.assignments
    positions = []
    # Chunk-aligned spans decode each stored chunk once, however long.
    for start, stop in chunk_spans(
        0, len(recording), int(array.chunks[0]), 65536
    ):
        values = np.asarray(array[start:stop])
        validate_categorical_values(values, labels=list(labels))
        # flatnonzero returns batch-local offsets. Translate them back to
        # recording positions before concatenating the selected batches.
        positions.append(np.flatnonzero(np.isin(values, ids)) + start)
    return (
        np.concatenate(positions).astype(np.intp, copy=False)
        if positions
        else np.empty(0, dtype=np.intp)
    )


__all__ = ["RecordingItem"]
