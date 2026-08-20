"""Zarr-backed SigMF-Zarr recording implementation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import numpy as np
import numpy.typing as npt
from numcodecs import Blosc as NumcodecsBlosc
from numcodecs import GZip as NumcodecsGZip
from numcodecs import Zstd as NumcodecsZstd
from numcodecs.abc import Codec as NumcodecsCodec
from zarr.abc.codec import BytesBytesCodec
from zarr.codecs import (
    BloscCodec,
    Crc32cCodec,
    GzipCodec,
    ZstdCodec,
)
from zarr.core.array import (
    CompressorLike,
    CompressorsLike,
    ShardsLike,
)

from sigmf_zarr._dtype import (
    has_complex_iq_planes,
    is_integer_scalar,
)
from sigmf_zarr.json import (
    JSONObject,
    JSONValue,
    json_object,
    json_object_list,
)
from sigmf_zarr.store._common import (
    DEFAULT_SAMPLE_CHUNK_BYTES,
    ChecksumName,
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
    def _check_complex_axes(
        sample_dtype: np.dtype[Any], sample_axes: Sequence[str]
    ) -> None:
        """Reject a complex sample dtype combined with an `iq` axis.

        Each element of a complex dtype holds one I/Q pair, so an `iq` axis
        would give a second, contradictory place for the components.

        Args:
            sample_dtype: Sample element dtype.
            sample_axes: Sample axis names.

        Raises:
            ValueError: If `sample_dtype` is complex and `sample_axes` contains
                `iq`.
        """
        if has_complex_iq_planes(sample_dtype, sample_axes):
            raise ValueError(
                f"A complex sample dtype {sample_dtype.str!r} holds I and Q "
                "in each element, so the sample axes must not contain an "
                f"'iq' axis, got {tuple(sample_axes)!r}"
            )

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

    @classmethod
    def _sample_compressors(
        cls,
        sample_compressor: CompressorLike,
        *,
        sample_checksum: ChecksumName | None,
    ) -> CompressorsLike:
        """Build the sample array byte-to-byte codec pipeline.

        Args:
            sample_compressor: Requested sample compressor.
            sample_checksum: Requested chunk-level checksum.

        Returns:
            Zarr compressors configuration with the checksum last.

        Raises:
            ValueError: If the checksum name is unsupported or the compressor
                cannot be represented in Zarr format 3.
        """
        if sample_checksum not in {None, "crc32c"}:
            raise ValueError(
                f"Unsupported sample checksum {sample_checksum!r}"
            )

        if sample_compressor == "auto":
            if sample_checksum is None:
                return "auto"
            codecs: list[object] = [ZstdCodec()]
        elif sample_compressor is None:
            codecs = []
        else:
            codecs = [cls._compressor_v3(sample_compressor)]

        if sample_checksum == "crc32c":
            # Checksums protect compressed bytes and therefore terminate the
            # format-3 byte-to-byte codec pipeline.
            codecs.append(Crc32cCodec())
        return cast(CompressorsLike, tuple(codecs))

    @staticmethod
    def _sample_compressor_v2(
        sample_compressor: CompressorLike,
    ) -> NumcodecsCodec | None | Literal["auto"]:
        """Translate a sample compressor to a Zarr format 2 codec.

        Args:
            sample_compressor: Requested sample compressor.

        Returns:
            Equivalent numcodecs compressor for Zarr format 2.

        Raises:
            ValueError: If the compressor cannot be represented in Zarr format
                2.
            TypeError: If the codec rejects the supplied options.
        """
        if sample_compressor == "auto":
            return NumcodecsZstd()
        if sample_compressor is None or isinstance(
            sample_compressor, NumcodecsCodec
        ):
            return sample_compressor
        if isinstance(sample_compressor, ZstdCodec):
            return NumcodecsZstd(
                level=sample_compressor.level,
                checksum=sample_compressor.checksum,
            )
        if isinstance(sample_compressor, GzipCodec):
            return NumcodecsGZip(level=sample_compressor.level)
        if isinstance(sample_compressor, BloscCodec):
            shuffle_name = getattr(
                sample_compressor.shuffle,
                "value",
                sample_compressor.shuffle,
            )
            shuffle = {
                "noshuffle": NumcodecsBlosc.NOSHUFFLE,
                "shuffle": NumcodecsBlosc.SHUFFLE,
                "bitshuffle": NumcodecsBlosc.BITSHUFFLE,
            }.get(str(shuffle_name))
            if shuffle is None:
                raise ValueError(
                    "Unsupported Blosc shuffle setting for Zarr format 2: "
                    f"{shuffle_name!r}"
                )
            cname = getattr(
                sample_compressor.cname,
                "value",
                sample_compressor.cname,
            )
            blosc_options: dict[str, Any] = {
                "cname": str(cname),
                "clevel": sample_compressor.clevel,
                "shuffle": shuffle,
                "blocksize": sample_compressor.blocksize,
            }
            if sample_compressor.typesize is not None:
                blosc_options["typesize"] = sample_compressor.typesize
            try:
                return NumcodecsBlosc(**blosc_options)
            except TypeError as exc:
                # Older numcodecs releases do not accept the Zarr 3 typesize
                # setting. Retry only for that compatibility failure.
                if "typesize" not in blosc_options or "typesize" not in str(
                    exc
                ):
                    raise
                del blosc_options["typesize"]
                return NumcodecsBlosc(**blosc_options)
        raise ValueError(
            "Compressor cannot be represented in Zarr format 2: "
            f"{sample_compressor!r}. Use 'auto', None, a numcodecs codec, "
            "or a zarr.codecs BloscCodec, ZstdCodec, or GzipCodec"
        )

    @staticmethod
    def _compressor_v3(compressor: object) -> object:
        """Translate one compressor to a Zarr format 3 codec.

        Args:
            compressor: Requested compressor other than `"auto"` or `None`.

        Returns:
            Zarr format 3 bytes-to-bytes codec or codec mapping.

        Raises:
            ValueError: If the compressor cannot be represented in Zarr format
                3.
        """
        if isinstance(compressor, BytesBytesCodec | Mapping):
            # Zarr validates codec mappings when it creates the array.
            return compressor
        if isinstance(compressor, NumcodecsBlosc):
            config = compressor.get_config()
            shuffles: dict[int, str | None] = {
                NumcodecsBlosc.NOSHUFFLE: "noshuffle",
                NumcodecsBlosc.SHUFFLE: "shuffle",
                NumcodecsBlosc.BITSHUFFLE: "bitshuffle",
                # Zarr format 3 chooses the shuffle from the array dtype when
                # it is unset, as numcodecs does for automatic shuffle.
                NumcodecsBlosc.AUTOSHUFFLE: None,
            }
            if config["shuffle"] not in shuffles:
                raise ValueError(
                    "Unsupported Blosc shuffle setting for Zarr format 3: "
                    f"{config['shuffle']!r}"
                )
            return BloscCodec(
                cname=config["cname"],
                clevel=config["clevel"],
                shuffle=cast(Any, shuffles[config["shuffle"]]),
                blocksize=config["blocksize"],
            )
        if isinstance(compressor, NumcodecsZstd):
            config = compressor.get_config()
            return ZstdCodec(
                level=config["level"],
                checksum=bool(config.get("checksum", False)),
            )
        if isinstance(compressor, NumcodecsGZip):
            return GzipCodec(level=compressor.get_config()["level"])
        raise ValueError(
            "Compressor cannot be represented in Zarr format 3: "
            f"{compressor!r}. Use 'auto', None, a Zarr format 3 "
            "bytes-to-bytes codec or codec mapping, or a numcodecs Blosc, "
            "Zstd, or GZip codec"
        )

    @classmethod
    def _normalize_channel_metadata(
        cls,
        sample_shape: tuple[int, ...],
        *,
        sample_axes: tuple[str, ...],
        channel_metadata: Sequence[JSONObject] | None,
    ) -> tuple[JSONObject, ...]:
        """Validate metadata supplied for an explicit channel axis.

        Args:
            sample_shape: Logical sample tensor shape.
            sample_axes: Validated logical sample axes.
            channel_metadata: Optional metadata object for each channel.

        Returns:
            One copied metadata object per explicit channel.

        Raises:
            ValueError: If metadata is supplied without a channel axis, has the
                wrong length, or is not JSON serializable.
        """
        if "channel" not in sample_axes:
            if channel_metadata is not None:
                raise ValueError(
                    "channel_metadata requires a declared 'channel' axis"
                )
            return ()

        num_channels = sample_shape[sample_axes.index("channel")]
        if channel_metadata is None:
            return tuple({} for _ in range(num_channels))
        if len(channel_metadata) != num_channels:
            raise ValueError(
                f"Expected metadata for {num_channels} channels, got "
                f"{len(channel_metadata)}"
            )

        normalized: list[JSONObject] = []
        for channel_index, metadata in enumerate(channel_metadata):
            normalized.append(
                json_object(
                    dict(metadata),
                    name=f"channel {channel_index} metadata",
                )
            )
        return tuple(normalized)

    @classmethod
    def _zarr_extension_declaration(cls) -> JSONObject:
        """Return the SigMF extension declaration for SigMF-Zarr.

        Returns:
            SigMF extension declaration object.
        """
        return {
            "name": cls.ZARR_EXTENSION_NAMESPACE,
            "version": cls.ZARR_EXTENSION_VERSION,
            "optional": True,
        }

    @classmethod
    def _normalize_extension_declarations(
        cls, declarations: object
    ) -> list[JSONObject]:
        """Preserve other declarations and maintain the storage extension.

        This operation raises `ValueError` if declarations are not a list of
        finite JSON objects.

        Args:
            declarations: Caller-supplied extension declarations.

        Returns:
            Declarations with one canonical SigMF-Zarr entry.
        """
        extensions = json_object_list(declarations, name="core:extensions")
        result = [
            entry
            for entry in extensions
            if entry.get("name") != cls.ZARR_EXTENSION_NAMESPACE
        ]
        result.append(cls._zarr_extension_declaration())
        return result

    @classmethod
    def _normalize_global_metadata(
        cls,
        global_metadata: JSONObject | None,
        *,
        sample_dtype: npt.DTypeLike,
        sample_shape: tuple[int, ...],
        sample_axes: tuple[str, ...] | None,
        sample_checksum: ChecksumName | None,
    ) -> JSONObject:
        """Merge SigMF-Zarr extension metadata into `global`.

        Args:
            global_metadata: Optional source global metadata.
            sample_dtype: Element dtype for the sample array.
            sample_shape: Per-sample shape for the sample array.
            sample_axes: Optional axis names for the sample array.
            sample_checksum: Optional chunk-level sample checksum.

        Returns:
            Global metadata with SigMF-Zarr extension fields present.
        """
        normalized_axes = cls._normalize_sample_axes(
            sample_shape,
            sample_axes=sample_axes,
        )
        extension_field = "core:extensions"
        zarr_prefix = f"{cls.ZARR_EXTENSION_NAMESPACE}:"
        source_metadata = json_object(
            global_metadata or {}, name="global metadata"
        )
        # Replace any prior SigMF-Zarr declaration and storage fields as one
        # unit so caller-supplied values cannot contradict the array layout.
        normalized = {
            key: value
            for key, value in source_metadata.items()
            if key != extension_field and not key.startswith(zarr_prefix)
        }
        declared_extensions = cls._normalize_extension_declarations(
            source_metadata.get(extension_field, [])
        )
        normalized[extension_field] = cast(JSONValue, declared_extensions)
        normalized[f"{cls.ZARR_EXTENSION_NAMESPACE}:dtype"] = np.dtype(
            sample_dtype
        ).str
        normalized[f"{cls.ZARR_EXTENSION_NAMESPACE}:sample-shape"] = [
            int(dim) for dim in sample_shape
        ]
        normalized[f"{cls.ZARR_EXTENSION_NAMESPACE}:sample-axes"] = list(
            normalized_axes
        )
        num_channels = (
            sample_shape[normalized_axes.index("channel")]
            if "channel" in normalized_axes
            else 1
        )
        normalized[f"{cls.ZARR_EXTENSION_NAMESPACE}:num-channels"] = int(
            num_channels
        )
        normalized[f"{cls.ZARR_EXTENSION_NAMESPACE}:checksum"] = (
            sample_checksum
        )
        return normalized

    @classmethod
    def _default_sample_axes(
        cls,
        sample_shape: tuple[int, ...],
    ) -> tuple[str, ...]:
        """Infer a default axis order for a logical sample shape.

        Args:
            sample_shape: Logical sample shape.

        Returns:
            Inferred sample-axis names.

        Raises:
            ValueError: If the shape cannot be mapped to default axes.
        """
        if len(sample_shape) == 1:
            return ("time",)
        if len(sample_shape) == 2:
            if sample_shape[0] == 2:
                return ("iq", "time")
            if sample_shape[1] == 2:
                return ("time", "iq")
            return ("channel", "time")
        if len(sample_shape) == 3:
            if sample_shape[1] == 2:
                return ("channel", "iq", "time")
            if sample_shape[0] == 2:
                return ("iq", "channel", "time")
            if sample_shape[2] == 2:
                return ("time", "channel", "iq")
        raise ValueError(
            f"sample_axes must be provided for sample_shape {sample_shape!r}"
        )

    @classmethod
    def _normalize_sample_axes(
        cls,
        sample_shape: tuple[int, ...],
        *,
        sample_axes: tuple[str, ...] | None,
    ) -> tuple[str, ...]:
        """Validate and normalize sample-axis metadata.

        Args:
            sample_shape: Logical sample shape.
            sample_axes: Optional axis names for the sample shape.

        Returns:
            Normalized axis-name tuple.

        Raises:
            ValueError: If axis metadata is missing, ambiguous, or invalid.
        """
        axes = (
            cls._default_sample_axes(sample_shape)
            if sample_axes is None
            else tuple(sample_axes)
        )
        if len(axes) != len(sample_shape):
            raise ValueError(
                "sample_axes must have the same length as sample_shape: "
                f"got {axes!r} for {sample_shape!r}"
            )
        if len(set(axes)) != len(axes):
            raise ValueError(
                f"sample_axes must not contain duplicates: {axes!r}"
            )
        if "item" in axes:
            raise ValueError(
                "sample_axes must not contain reserved axis 'item'"
            )
        if axes.count("time") != 1:
            raise ValueError(
                "sample_axes must contain exactly one 'time' axis"
            )
        if axes.count("iq") > 1:
            raise ValueError("sample_axes may contain at most one 'iq' axis")
        if axes.count("channel") > 1:
            raise ValueError(
                "sample_axes may contain at most one 'channel' axis"
            )
        if "iq" in axes:
            iq_axis = axes.index("iq")
            if sample_shape[iq_axis] != 2:
                raise ValueError(
                    "The 'iq' axis must have length 2, got "
                    f"{sample_shape[iq_axis]}"
                )
        return axes

    @classmethod
    def _codecs_have_crc32c(cls, codecs: Sequence[object]) -> bool:
        """Return whether a codec pipeline protects sample chunks with CRC32C.

        Args:
            codecs: Top-level Zarr codec sequence.

        Returns:
            True if CRC32C appears directly or inside a sharding codec's inner
            chunk codec sequence.
        """
        for codec in codecs:
            if isinstance(codec, Crc32cCodec):
                return True
            nested = getattr(codec, "codecs", None)
            if isinstance(nested, tuple | list) and cls._codecs_have_crc32c(
                nested
            ):
                return True
        return False
