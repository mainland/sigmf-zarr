"""Independent metadata, index decoding, and bounded opening contracts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sigmf_zarr.indexes import validate_categorical_values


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
