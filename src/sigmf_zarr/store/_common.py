"""Types and helpers shared by SigMF-Zarr store implementations."""

from collections.abc import Mapping
from typing import Literal, cast

import numpy as np

from sigmf_zarr._dtype import is_integer_scalar

type ChecksumName = Literal["crc32c"]
"""Supported chunk-level sample checksum names."""

type ZarrFormat = Literal[2, 3]
"""Supported physical Zarr storage formats."""

__all__ = ["ChecksumName", "ZarrFormat"]


def _python_dimensions[T](dimensions: T) -> T:
    """Convert NumPy integers in a shape, chunk, or shard tuple to `int`.

    Zarr format 3 treats a NumPy integer dimension as a nested sequence and
    fails with `TypeError`. Normalize the explicit shape in a shard mapping as
    well as dimensions in tuple or list options.

    Args:
        dimensions: Tuple or list of dimensions, or any other shape option.

    Returns:
        A sequence of the same type with NumPy integers replaced, or the
        equivalent scalar or shard option.

    Raises:
        ValueError: If a dimension is a Boolean or NumPy time delta.
    """
    if isinstance(dimensions, Mapping) and "shape" in dimensions:
        return cast(
            T, {**dimensions, "shape": _python_dimensions(dimensions["shape"])}
        )
    if isinstance(dimensions, tuple | list):
        converted = [_python_dimensions(value) for value in dimensions]
        return cast(
            T, tuple(converted) if isinstance(dimensions, tuple) else converted
        )
    if isinstance(dimensions, np.integer | np.bool_ | bool):
        if not is_integer_scalar(dimensions):
            raise ValueError(
                f"Array dimensions must be integers, got {dimensions!r}"
            )
        return cast(T, int(dimensions))
    return dimensions
