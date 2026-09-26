"""Tests for the reusable SigMF import/export helpers."""

from __future__ import annotations

import numpy as np
import pytest

import sigmf_zarr.sigmf as sigmf_module
from sigmf_zarr.json import (
    JSONObject,
)


def test_coerce_sigmf_samples_rejects_channel_remainder() -> None:
    """Import sample coercion should require whole channel frames."""
    with pytest.raises(
        ValueError, match="not divisible by core:num_channels 2"
    ):
        sigmf_module.coerce_sigmf_samples(
            np.arange(15, dtype=np.float32),
            num_channels=2,
        )


def test_strip_zarr_metadata_preserves_unrelated_extensions() -> None:
    """Stripping should remove only SigMF-Zarr export-internal metadata."""
    global_metadata: JSONObject = {
        "core:datatype": "rf32_le",
        "core:extensions": [
            {
                "name": "sigmf-zarr",
                "version": "0.1.0",
                "optional": False,
            },
            {
                "name": "other-extension",
                "version": "1.0.0",
                "optional": False,
            },
        ],
        "sigmf-zarr:dtype": "<f4",
        "sigmf-zarr:sample-shape": [16],
        "sigmf-zarr:sample-axes": ["time"],
        "other-extension:field": "kept",
    }

    stripped = sigmf_module.strip_zarr_metadata(global_metadata)

    assert stripped == {
        "core:datatype": "rf32_le",
        "core:extensions": [
            {
                "name": "other-extension",
                "version": "1.0.0",
                "optional": False,
            }
        ],
        "other-extension:field": "kept",
    }
    assert "sigmf-zarr:dtype" in global_metadata


def test_sigmf_dtype_to_zarr_for_real_samples() -> None:
    """Real SigMF datatypes should map to scalar Zarr samples."""
    dtype, sample_shape = sigmf_module.sigmf_dtype_to_zarr("rf32_le")

    assert dtype == np.dtype("<f4")
    assert sample_shape == ()


def test_sigmf_dtype_to_zarr_for_complex_samples() -> None:
    """Complex SigMF datatypes should map to an I/Q axis."""
    dtype, sample_shape = sigmf_module.sigmf_dtype_to_zarr("cf32_le")

    assert dtype == np.dtype("<f4")
    assert sample_shape == (2,)


def test_sigmf_dtype_to_zarr_for_complex_float64_samples() -> None:
    """Complex float64 datatypes should retain 64-bit I/Q components."""
    little_dtype, little_shape = sigmf_module.sigmf_dtype_to_zarr("cf64_le")
    big_dtype, big_shape = sigmf_module.sigmf_dtype_to_zarr("cf64_be")

    assert little_dtype == np.dtype("<f8")
    assert big_dtype == np.dtype("<f8")
    assert little_shape == (2,)
    assert big_shape == (2,)
