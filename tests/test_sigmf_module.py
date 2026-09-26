"""Tests for the reusable SigMF import/export helpers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import pytest
from sigmf import SHA512_KEY
from sigmf.sigmffile import SigMFFile

import sigmf_zarr.sigmf as sigmf_module
from sigmf_zarr.json import (
    JSONObject,
    json_object,
    json_value,
)
from sigmf_zarr.store import SigMFRecording
from tests.testdata import (
    TEST_FLOAT32_DATA,
    TEST_METADATA,
)


def as_recording(recording: FakeRecording) -> SigMFRecording:
    """Pass a fake recording to an API that expects a recording.

    Args:
        recording: Fake recording implementing the subset of the API in use.

    Returns:
        The same object, typed as a recording.
    """
    # The fake only duck-types the recording, so no runtime check can apply.
    return cast(SigMFRecording, recording)


def copy_test_global() -> JSONObject:
    """Return a validated copy of the shared global test metadata.

    Returns:
        Global metadata object.
    """
    return json_object(TEST_METADATA[SigMFFile.GLOBAL_KEY], name="global")


def global_metadata_of(metadata: JSONObject) -> JSONObject:
    """Return the global object of SigMF metadata without copying it.

    Args:
        metadata: SigMF metadata object.

    Returns:
        Global metadata object, which callers may update in place.
    """
    global_metadata = metadata[SigMFFile.GLOBAL_KEY]
    assert isinstance(global_metadata, dict)
    return global_metadata


def metadata_without_hash() -> JSONObject:
    """Return shared SigMF metadata without the fixed test hash.

    Returns:
        Test metadata with the fixed hash removed.
    """
    global_metadata = copy_test_global()
    global_metadata.pop(SHA512_KEY, None)
    return {
        SigMFFile.GLOBAL_KEY: global_metadata,
        SigMFFile.CAPTURE_KEY: json_value(
            TEST_METADATA[SigMFFile.CAPTURE_KEY], name="captures"
        ),
        SigMFFile.ANNOTATION_KEY: json_value(
            TEST_METADATA[SigMFFile.ANNOTATION_KEY], name="annotations"
        ),
    }


@dataclass
class FakeRecording:
    """Simple fake recording used by the module tests."""

    name: str
    """Name used to identify the recording."""
    batched: bool = False
    """Whether the sample array has an item dimension."""
    global_metadata: JSONObject = field(default_factory=dict)
    """Global SigMF metadata."""
    captures: list[JSONObject] = field(default_factory=list)
    """Recording capture segments."""
    annotations: list[JSONObject] = field(default_factory=list)
    """Recording annotations."""
    samples: np.ndarray | ChunkTrackingSamples = field(
        default_factory=lambda: np.empty((0,), dtype=np.float32)
    )
    """Array supplying sample values."""
    sample_axes: tuple[str, ...] = ("time",)
    """Axis names in storage order."""

    def axis_index(self, axis_name: str) -> int:
        """Return the fake runtime axis index.

        Args:
            axis_name: Axis name to locate.

        Returns:
            Runtime axis index.
        """
        return self.sample_axes.index(axis_name)

    @property
    def sample_count(self) -> int:
        """Return the fake time-axis size.

        Returns:
            Number of samples along the fake time axis.
        """
        return int(self.samples.shape[self.axis_index("time")])


class ChunkTrackingSamples:
    """Small Zarr-like sample array that records read slices."""

    shape: tuple[int, ...]
    """Sample array shape."""

    chunks: tuple[int, ...]
    """Sample array chunk shape."""

    reads: list[slice]
    """Sample-axis slices requested by the export path."""

    def __init__(
        self,
        samples: np.ndarray,
        *,
        chunks: tuple[int, ...],
    ) -> None:
        """Initialize a chunk-tracking sample array.

        Args:
            samples: Sample data to expose.
            chunks: Chunk shape to report.
        """
        self._samples = samples
        self.shape = tuple(int(dim) for dim in samples.shape)
        self.chunks = chunks
        self.reads = []

    def __getitem__(self, key: slice | tuple[slice | int, ...]) -> np.ndarray:
        """Return a sample slice and record the requested sample span.

        Args:
            key: Index or slice requested by the export path.

        Returns:
            Sliced sample array.
        """
        if isinstance(key, slice):
            self.reads.append(key)
        elif isinstance(key, tuple):
            for item in key:
                if isinstance(item, slice) and item != slice(None):
                    self.reads.append(item)
                    break
        return self._samples[key]

    @property
    def dtype(self) -> np.dtype[Any]:
        """Return the sample dtype.

        Returns:
            Sample array dtype.
        """
        return self._samples.dtype


def test_coerce_sigmf_samples_rejects_channel_remainder() -> None:
    """Import sample coercion should require whole channel frames."""
    with pytest.raises(
        ValueError, match="not divisible by core:num_channels 2"
    ):
        sigmf_module.coerce_sigmf_samples(
            np.arange(15, dtype=np.float32),
            num_channels=2,
        )


def test_calculate_and_verify_sha512_stream_sample_chunks() -> None:
    """Whole-recording hashing should use exported bytes and chunked reads."""
    samples = ChunkTrackingSamples(TEST_FLOAT32_DATA.copy(), chunks=(5,))
    recording = FakeRecording(
        name="rec",
        global_metadata=global_metadata_of(metadata_without_hash()),
        samples=samples,
    )
    expected = hashlib.sha512(TEST_FLOAT32_DATA.tobytes()).hexdigest()

    assert sigmf_module.calculate_sha512(as_recording(recording)) == expected
    assert sigmf_module.verify_sha512(as_recording(recording)) is False

    recording.global_metadata[SHA512_KEY] = expected
    assert sigmf_module.verify_sha512(as_recording(recording)) is True
    assert samples.reads == [
        slice(0, 5),
        slice(5, 10),
        slice(10, 15),
        slice(15, 16),
        slice(0, 5),
        slice(5, 10),
        slice(10, 15),
        slice(15, 16),
    ]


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
