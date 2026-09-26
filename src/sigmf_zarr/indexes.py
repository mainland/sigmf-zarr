"""Explicit categorical validation for independent metadata indexes."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt

from sigmf_zarr.json import JSONValue, json_value


def validate_categorical_values(
    values: npt.ArrayLike, *, labels: object
) -> list[JSONValue]:
    """Validate categorical IDs and return a detached JSON lookup table.

    This checks the supplied values only. It neither reads an entire index nor
    compares its values with recording metadata. Domain consumers can apply
    additional constraints such as unique string labels.

    Args:
        values: One-dimensional array of non-Boolean integer category IDs.
        labels: JSON list of lookup values.

    Returns:
        Validated lookup table, detached from the input's mutable objects.

    Raises:
        ValueError: If the lookup table is malformed, values are not a vector
            of integer IDs, or an ID is outside the lookup table.
    """
    if not isinstance(labels, list):
        raise ValueError("Categorical index labels must be a JSON list")
    table = cast(list[JSONValue], json_value(labels, name="index labels"))
    ids = np.asarray(values)
    if ids.ndim != 1 or ids.dtype.kind not in {"i", "u"}:
        raise ValueError(
            "Categorical values must be one-dimensional integer IDs"
        )
    _check_category_bounds(ids, len(table))
    return table


def _check_category_bounds(
    ids: npt.NDArray[Any], size: int, *, kind: str = "Categorical"
) -> None:
    """Require every integer category ID to index the given table.

    Args:
        ids: Integer category IDs.
        size: Number of entries in the label table.
        kind: Category name for error messages.

    Raises:
        ValueError: If any ID is outside the table.
    """
    if np.any(ids < 0) or np.any(ids >= size):
        raise ValueError(f"{kind} ID is outside the labels lookup table")


__all__ = ["validate_categorical_values"]
