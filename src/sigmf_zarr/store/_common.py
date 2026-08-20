"""Types and helpers shared by SigMF-Zarr store implementations."""

import re
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Literal, cast

import numpy as np

from sigmf_zarr._dtype import is_integer_scalar

type ChecksumName = Literal["crc32c"]

type ZarrFormat = Literal[2, 3]


_URL_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]+(?:://|::)")
"""Explicit scheme that starts a store URL, as in `s3://` or `zip::`.

A scheme has at least two characters, so a Windows drive letter is part of
a path.
"""


def is_store_url(location: str) -> bool:
    """Return whether a store location string is a URL.

    A string is a URL only when it starts with an explicit scheme followed by
    `://`, as in `s3://bucket/key`, `file:///data/a.zarr`, or `memory://store`,
    or by `::`, as in the chained URL `simplecache::s3://bucket/key`. Every
    other string is a local path.

    Args:
        location: Store path or URL.

    Returns:
        True when Zarr should parse `location` as a URL.
    """
    return _URL_SCHEME.match(location) is not None


def store_location(location: str | PathLike[str]) -> str | Path:
    """Return a store location in the form that Zarr interprets as intended.

    Zarr parses every string as a URL and drops a fragment or query from it. A
    local path therefore goes to Zarr as a `Path`, which keeps `#` and `?`
    literal.

    Args:
        location: Store path or URL.

    Returns:
        A URL string unchanged, or a local path as a `Path`.
    """
    if isinstance(location, str) and is_store_url(location):
        return location
    return Path(location)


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


__all__ = ["ChecksumName", "ZarrFormat"]
