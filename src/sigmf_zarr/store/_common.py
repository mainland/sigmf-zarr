"""Types and helpers shared by SigMF-Zarr store implementations."""

import re
import unicodedata
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Literal, cast

import numpy as np

from sigmf_zarr._dtype import is_integer_scalar

type ChecksumName = Literal["crc32c"]

type ZarrFormat = Literal[2, 3]


ZARR_METADATA_KEYS = frozenset(
    {".zarray", ".zattrs", ".zgroup", ".zmetadata", "zarr.json"}
)
"""Zarr format 2 and Zarr format 3 metadata document names."""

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


_INVALID_NAME_CATEGORIES = frozenset({"Cc", "Cs"})
"""Unicode categories that names must not contain.

Category `Cc` holds the C0 and C1 control characters, including NUL, line
feed, and escape. Category `Cs` holds surrogate code points, which Python
uses to represent undecodable bytes of a file name.
"""


def has_invalid_name_character(name: str) -> bool:
    """Return whether a name contains a control character or a surrogate.

    Resource names and array-name segments must be valid Unicode text that a
    terminal displays as written. A lone surrogate has no UTF-8 encoding, and a
    control character can forge command-line output.

    Args:
        name: Resource name, array name, or name segment.

    Returns:
        True when `name` contains a code point in Unicode category `Cc` or
        `Cs`.
    """
    return any(
        unicodedata.category(character) in _INVALID_NAME_CATEGORIES
        for character in name
    )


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


def _validate_resource_name(name: str, *, kind: str) -> None:
    """Require a resource identifier to name one child group.

    Args:
        name: Recording or collection identifier.
        kind: Resource kind used in the error message.

    Raises:
        ValueError: If the identifier is empty, contains path components, is a
            reserved Zarr metadata document name, or contains a control
            character or lone surrogate.
    """
    # Untyped callers can pass any value.
    if (
        not isinstance(name, str)  # type: ignore[redundant-expr]
        or not name
        or name in {".", ".."}
        or any(character in name for character in ("/", "\\", "\x00"))
    ):
        raise ValueError(
            f"{kind} name must be a single nonempty Zarr group name"
        )
    if name in ZARR_METADATA_KEYS:
        raise ValueError(
            f"{kind} name {name!r} is reserved for Zarr metadata documents"
        )
    if has_invalid_name_character(name):
        raise ValueError(
            f"{kind} name {name!r} must not contain control characters or "
            "lone surrogates"
        )


def _validate_array_name(name: str, *, kind: str) -> None:
    """Require a name to identify one array below its parent group.

    Names may contain nested groups separated by `/`. An empty name or empty
    segment would name the parent group itself. A segment equal to a Zarr
    metadata document name would name that document.

    Args:
        name: Index, split, or extension-array name relative to its group.
        kind: Name kind used in the error message.

    Raises:
        ValueError: If the name is empty, has an empty, `.`, or `..` segment,
            starts or ends with `/`, contains NUL, has a segment that is a
            reserved Zarr metadata document name, or contains a control
            character or lone surrogate.
    """
    # Untyped callers can pass any value.
    if (
        not isinstance(name, str)  # type: ignore[redundant-expr]
        or "\x00" in name
        or any(segment in {"", ".", ".."} for segment in name.split("/"))
    ):
        raise ValueError(
            f"{kind} name {name!r} must be one or more nonempty segments "
            "separated by '/', without '.' or '..' segments or NUL"
        )
    reserved = sorted(set(name.split("/")) & ZARR_METADATA_KEYS)
    if reserved:
        raise ValueError(
            f"{kind} name {name!r} has segment {reserved[0]!r}, which is "
            "reserved for Zarr metadata documents"
        )
    if has_invalid_name_character(name):
        raise ValueError(
            f"{kind} name {name!r} must not contain control characters or "
            "lone surrogates"
        )


__all__ = ["ChecksumName", "ZarrFormat"]
