"""Validate explicit sample grids before replacing an import destination."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import zarr
from zarr.core.array import ShardsLike
from zarr.storage import MemoryStore

from sigmf_zarr._dtype import is_integer_scalar
from sigmf_zarr.store import SigMFRecording, ZarrFormat


def _validate_storage_shape(
    name: str, shape: object, array_ndim: int
) -> tuple[int, ...]:
    """Require an explicit chunk or shard shape of positive integers.

    Args:
        name: Option name for error messages.
        shape: Explicit shape.
        array_ndim: Number of dimensions of the sample array.

    Returns:
        Shape as a tuple.

    Raises:
        ValueError: If `shape` is not a sequence of `array_ndim` positive
            integers.
    """
    if not isinstance(shape, tuple | list) or not all(
        is_integer_scalar(extent) and extent > 0 for extent in shape
    ):
        raise ValueError(
            f"{name} must contain positive integers, got {shape!r}"
        )
    if len(shape) != array_ndim:
        raise ValueError(
            f"{name} {tuple(shape)!r} must have {array_ndim} dimensions to "
            "match the sample array"
        )
    return tuple(int(extent) for extent in shape)


def _normalize_shard_shape(
    sample_shards: ShardsLike | None, array_ndim: int
) -> ShardsLike | None:
    """Normalize explicit shard extents and preserve other codec settings.

    This operation raises `ValueError` if an explicit shape has the wrong rank
    or contains an extent that is not a positive integer.

    Args:
        sample_shards: Requested shard option.
        array_ndim: Number of dimensions of the sample array.

    Returns:
        Shard option with explicit extents converted to Python integers.
    """
    if isinstance(sample_shards, tuple | list):
        return _validate_storage_shape(
            "sample_shards", sample_shards, array_ndim
        )
    if isinstance(sample_shards, dict) and "shape" in sample_shards:
        return {
            **sample_shards,
            "shape": _validate_storage_shape(
                "sample_shards", sample_shards["shape"], array_ndim
            ),
        }
    return sample_shards


def _resolve_import_layout(
    dtype: npt.DTypeLike,
    shape: tuple[int, ...],
    axes: tuple[str, ...],
    chunks: tuple[int, ...] | None,
    shards: ShardsLike | None,
    zarr_format: ZarrFormat,
) -> tuple[tuple[int, ...] | None, ShardsLike | None]:
    """Check the grid for an empty batched recording before replacement.

    Args:
        dtype: NumPy dtype of the stored samples.
        shape: Recording dimensions in storage order.
        axes: Semantic names of the recording dimensions.
        chunks: Requested chunk shape, or `None` for automatic chunking.
        shards: Requested shard layout.
        zarr_format: Zarr storage format.

    Returns:
        Chunk and shard layouts to use for import.
    """
    if chunks is None and shards is None:
        return None, None
    shards = _normalize_shard_shape(shards, len(shape) + 1)
    if chunks is None:
        chunks = SigMFRecording._default_creation_chunks(
            dtype, shape, sample_axes=axes, batched=True, sample_shards=shards
        )
    else:
        chunks = _validate_storage_shape(
            "sample_chunks", chunks, len(shape) + 1
        )
    with MemoryStore() as probe:
        zarr.create_array(
            probe,
            shape=(0, *shape),
            dtype=np.dtype(dtype),
            chunks=chunks,
            shards=shards,
            zarr_format=zarr_format,
        )
    return chunks, shards
