"""Tests for reusable RadioML helpers."""

from __future__ import annotations

import pytest

from sigmf_zarr.sample_storage import _validate_storage_shape


def test_explicit_chunk_shape_has_positive_dimensions() -> None:
    """Require a positive extent for each chunk dimension."""
    assert _validate_storage_shape("chunks", [2, 4], 2) == (2, 4)
    with pytest.raises(ValueError, match="positive"):
        _validate_storage_shape("chunks", [0, 4], 2)
