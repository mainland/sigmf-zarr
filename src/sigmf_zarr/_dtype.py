"""Kinds and logical byte order of stored sample dtypes."""

from __future__ import annotations

from typing import Any, TypeGuard

import numpy as np


def is_integer_scalar(value: object) -> TypeGuard[int | np.integer[Any]]:
    """Return whether a scalar represents a non-Boolean integer.

    Args:
        value: Python or NumPy scalar.

    Returns:
        True for Python integers and NumPy signed or unsigned integers.
    """
    if isinstance(value, np.integer):
        # NumPy time deltas are also integer subclasses.
        return value.dtype.kind in "iu"
    return isinstance(value, int) and not isinstance(value, bool)
