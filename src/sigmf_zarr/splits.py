"""Named split indexes with explicit assignment and group validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from sigmf_zarr._dtype import is_integer_scalar
from sigmf_zarr.indexes import (
    _check_category_bounds,
    validate_categorical_values,
)
from sigmf_zarr.provenance import _validate_binding

if TYPE_CHECKING:
    pass


def _split_labels(attributes: Mapping[str, Any]) -> tuple[str, ...]:
    """Validate split descriptors without reading assignments or groups.

    Args:
        attributes: Stored or proposed index attributes.

    Returns:
        Ordered partition names.

    Raises:
        ValueError: If a descriptor is malformed or requires later features, or
            `inputs` is not a binding that capture_inputs() returns.
    """
    if (
        attributes.get("axis"),
        attributes.get("field"),
        attributes.get("kind"),
    ) != ("item", "sigmf-zarr:split", "split"):
        raise ValueError(
            "A split must be an item-aligned sigmf-zarr:split index"
        )
    labels = attributes.get("labels")
    if not isinstance(labels, list) or len(labels) < 2:
        raise ValueError("A split requires at least two partition labels")
    if not all(isinstance(label, str) and label for label in labels):
        raise ValueError("Split labels must be nonempty strings")
    if len(set(labels)) != len(labels):
        raise ValueError("Split labels must be unique")
    _validate_provenance(attributes)
    if "inputs" in attributes:
        try:
            _validate_binding(attributes["inputs"])
        except ValueError as exc:
            raise ValueError(f"Split inputs: {exc}") from exc
    return tuple(labels)


def _validate_provenance(attributes: Mapping[str, Any]) -> None:
    """Check descriptive split metadata without accessing its sources.

    Args:
        attributes: Stored or proposed index attributes.

    Raises:
        ValueError: If provenance is invalid or requires unsupported features.
    """
    if "split_type" in attributes and attributes["split_type"] not in (
        "holdout",
        "kfold",
        "custom",
    ):
        raise ValueError("Unsupported split_type")
    if "method" in attributes and attributes["method"] not in (
        "published",
        "random",
        "group_random",
        "chronological",
        "custom",
    ):
        raise ValueError("Unsupported split method")
    for key in ("group_index", "generator", "description"):
        if key in attributes and not isinstance(attributes[key], str):
            raise ValueError(f"Split {key} must be a string")
    if "group_index" in attributes and not attributes["group_index"]:
        raise ValueError("Split group_index must not be empty")
    if attributes.get("method") == "group_random" and not attributes.get(
        "group_index"
    ):
        raise ValueError("group_random requires group_index")
    if "seed" in attributes:
        seed = attributes["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("Split seed must be a nonnegative integer")
    if "validity" in attributes:
        raise ValueError("Nullable splits are not supported")


def _encode_assignments(
    assignments: npt.ArrayLike, labels: Sequence[str]
) -> npt.NDArray[Any]:
    """Encode caller-supplied IDs or exact partition strings.

    Args:
        assignments: Vector of category IDs or partition labels.
        labels: Validated partition vocabulary.

    Returns:
        Compact unsigned integer assignments.

    Raises:
        ValueError: If assignments have invalid types, labels, or IDs.
    """
    # Preserve mixed Python types instead of coercing integers to strings.
    values = np.asarray(
        assignments,
        dtype=None if isinstance(assignments, np.ndarray) else object,
    )
    if values.ndim != 1:
        raise ValueError("Split assignments must be one-dimensional")
    dtype = np.min_scalar_type(len(labels) - 1)
    if values.dtype.kind in {"i", "u"}:
        validate_categorical_values(values, labels=list(labels))
        return values.astype(dtype)
    if values.dtype.kind in "OUT" and all(
        isinstance(value, str) for value in values
    ):
        lookup = {label: position for position, label in enumerate(labels)}
        try:
            return np.asarray([lookup[value] for value in values], dtype=dtype)
        except KeyError as exc:
            raise ValueError(f"Unknown split label {exc.args[0]!r}") from exc
    if values.dtype.kind == "O" and all(is_integer_scalar(v) for v in values):
        _check_category_bounds(values, len(labels), kind="Split")
        return values.astype(dtype)
    raise ValueError("Split assignments must be integer IDs or label strings")


__all__ = []
