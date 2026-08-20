"""Canonical integrity helpers for logical SigMF-Zarr content."""

from __future__ import annotations

import json


def canonical_json_bytes(value: object) -> bytes:
    """Encode a JSON-compatible value in the format's canonical form.

    This operation raises `TypeError` if the value is not JSON serializable.

    This operation raises `ValueError` if the value contains a non-finite
    float.

    Args:
        value: JSON-compatible value to encode.

    Returns:
        UTF-8 encoded JSON with sorted keys and no insignificant whitespace.
    """
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


__all__ = ["canonical_json_bytes"]
