"""Zarr-backed SigMF-Zarr recording implementation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import numpy.typing as npt
from zarr.core.array import (
    ShardsLike,
)

from sigmf_zarr._dtype import (
    is_integer_scalar,
)
from sigmf_zarr.store._common import (
    DEFAULT_SAMPLE_CHUNK_BYTES,
)

if TYPE_CHECKING:
    from sigmf_zarr.store._container import SigMFZarrStore


class SigMFRecording:
    """Thin wrapper around one SigMF-Zarr recording stored in Zarr.

    This class models the per-recording part of the container. The core SigMF
    mapping is kept on the recording group itself:

    - The `samples` array stores the recording's sample tensor.
    - The `channels/` group stores metadata for each explicit sample channel.
    - The optional `item_metadata` array stores JSON bundles aligned with batch
      items.
    - The recording attributes `global`, `captures`, and `annotations` mirror
      the standard SigMF metadata objects.

    SigMF extension declarations and namespaced extension metadata live in the
    recording's `global` metadata object. Dense metadata arrays aligned with
    runtime sample axes live under `indexes/`, while extension-owned Zarr
    arrays may still live under `extensions/` when an extension needs
    structured data outside the generic index model. Sample chunks use CRC32C
    integrity checks by default.

    In this schema, a recording may store either one unbatched sample array or
    a homogeneous batch of equal-shaped samples with shared recording metadata.
    That is close to SigMF's recording concept, but adapted for Zarr-backed
    tensor storage and contiguous loading.
    """

    _store: SigMFZarrStore
    """Parent SigMF-Zarr store containing this recording."""

    _recording_name: str
    """Recording identifier relative to the store's `recordings/` group."""

    ZARR_EXTENSION_NAMESPACE: ClassVar[str] = "sigmf-zarr"
    """Namespace used for SigMF-Zarr metadata extension fields."""

    ZARR_EXTENSION_VERSION: ClassVar[str] = "0.1.0"
    """Version of the SigMF-Zarr metadata extension schema."""

    _SHA512_ENCODING_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"core:datatype"}
    )
    """Settable metadata fields whose changes alter SigMF dataset bytes."""

    _INTEGRITY_SAMPLE_FIELD: ClassVar[str] = "sample_sha512"
    """Internal integrity field containing the logical sample-array hash."""

    _INTEGRITY_METADATA_FIELD: ClassVar[str] = "metadata_sha512"
    """Internal integrity field containing the logical metadata hash."""

    @staticmethod
    def _largest_divisor_at_most(value: int, limit: int) -> int:
        """Return the largest divisor of a positive integer within a limit.

        Args:
            value: Positive integer to divide.
            limit: Positive upper bound.

        Returns:
            Largest `d <= limit` such that `value % d == 0`.
        """
        best = 1
        for small in range(1, math.isqrt(value) + 1):
            if value % small == 0:
                for divisor in (small, value // small):
                    if best < divisor <= limit:
                        best = divisor
        return best

    @classmethod
    def _default_creation_chunks(
        cls,
        sample_dtype: npt.DTypeLike,
        sample_shape: tuple[int, ...],
        *,
        sample_axes: tuple[str, ...],
        batched: bool,
        sample_shards: ShardsLike | None,
    ) -> tuple[int, ...]:
        """Choose chunks for a new recording whose final length is unknown.

        Chunks keep complete items, or complete I/Q and channel planes, and
        span about `DEFAULT_SAMPLE_CHUNK_BYTES` along the growth axis. Unlike
        import chunks, they are not limited by the initial length, because
        appends extend that axis. With an explicit shard shape, the chunk
        length is the largest divisor of the shard length within that size, so
        every shard holds whole chunks.

        Args:
            sample_dtype: Sample array dtype.
            sample_shape: Per-item shape, or the complete unbatched shape.
            sample_axes: Validated axis names for `sample_shape`.
            batched: Whether the sample array has a leading item axis.
            sample_shards: Optional sample shard shape.

        Returns:
            Logical chunk shape for the complete sample array.
        """
        itemsize = np.dtype(sample_dtype).itemsize
        if batched:
            growth_axis = 0
            chunks = [1, *sample_shape]
            position_elements = math.prod(sample_shape)
        else:
            growth_axis = sample_axes.index("time")
            chunks = list(sample_shape)
            position_elements = math.prod(
                size
                for axis, size in enumerate(sample_shape)
                if axis != growth_axis
            )
        length = max(
            1, DEFAULT_SAMPLE_CHUNK_BYTES // (itemsize * position_elements)
        )
        # Zarr accepts a shard shape as a sequence or as the "shape" entry of a
        # mapping. Each regular form gets the same divisor rule.
        shard_shape: object = (
            sample_shards.get("shape")
            if isinstance(sample_shards, Mapping)
            else sample_shards
        )
        if (
            isinstance(shard_shape, Sequence)
            and not isinstance(shard_shape, str)
            and len(shard_shape) == len(chunks)
            and all(
                is_integer_scalar(size) and size > 0 for size in shard_shape
            )
        ):
            length = cls._largest_divisor_at_most(
                int(shard_shape[growth_axis]), length
            )
        chunks[growth_axis] = length
        return tuple(chunks)
