"""Zarr-backed SigMF-Zarr recording implementation."""

from __future__ import annotations

import json
import math
import tempfile
import warnings
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TextIO, cast

import numpy as np
import numpy.typing as npt
from numcodecs import CRC32C as NumcodecsCRC32C
from numcodecs import Blosc as NumcodecsBlosc
from numcodecs import GZip as NumcodecsGZip
from numcodecs import VLenUTF8 as NumcodecsVLenUTF8
from numcodecs import Zstd as NumcodecsZstd
from numcodecs.abc import Codec as NumcodecsCodec
from sigmf import SHA512_KEY
from sigmf.sigmffile import SigMFAccessError, SigMFFile
from zarr.abc.codec import BytesBytesCodec
from zarr.codecs import (
    BloscCodec,
    Crc32cCodec,
    GzipCodec,
    VLenUTF8Codec,
    ZstdCodec,
)
from zarr.core.array import (
    Array,
    CompressorLike,
    CompressorsLike,
    SerializerLike,
    ShardsLike,
)
from zarr.core.dtype import VariableLengthUTF8
from zarr.core.group import Group

from sigmf_zarr._consolidated import members, without_consolidated_metadata
from sigmf_zarr._dtype import (
    equal_sample_values,
    has_complex_iq_planes,
    is_integer_scalar,
    is_logical_sample_dtype,
    is_numeric_sample_dtype,
    logical_sample_dtype,
)
from sigmf_zarr._sample_spans import (
    _validate_batched_shared_spans,
    _validate_sample_metadata,
)
from sigmf_zarr.export_plan import (
    _check_reserved_signal_fields,
    validate_sigmf_schema,
)
from sigmf_zarr.indexes import (
    _read_index_selection,
    validate_categorical_values,
)
from sigmf_zarr.integrity import (
    INTEGRITY_ALGORITHM,
    INTEGRITY_ATTR,
    INTEGRITY_VERSION,
    METADATA_DOMAIN,
    _is_sha512_digest,
    calculate_array_sha512,
    calculate_group_metadata_sha512,
    calculate_payload_sha512,
    group_metadata_payload,
    integrity_is_supported,
)
from sigmf_zarr.json import (
    JSONObject,
    JSONValue,
    json_object,
    json_object_list,
    json_value,
)
from sigmf_zarr.readonly import ReadOnlyArray, ReadOnlyGroup
from sigmf_zarr.signals import project_item_metadata, sort_signal_metadata
from sigmf_zarr.splits import (
    SplitIndex,
    SplitMethod,
    SplitType,
    _encode_assignments,
    _split_labels,
    _validate_assignments,
)
from sigmf_zarr.store._common import (
    DAMAGED_METADATA_ERRORS,
    DEFAULT_SAMPLE_CHUNK_BYTES,
    INDEX_INVALID_REASON_FIELD,
    INDEX_VALID_FIELD,
    ChecksumName,
    ZarrFormat,
    _check_array_dtype,
    _check_array_target,
    _python_dimensions,
    _require_array,
    _validate_array_name,
    _validate_resource_name,
    child_exists,
    clear_index_markers,
    index_marker_error,
    mark_index_invalid,
)
from sigmf_zarr.store._transaction import (
    _settled_on_failure,
    replacement_transaction,
    retained_backup_directory,
)

if TYPE_CHECKING:
    from sigmf_zarr.signals import SignalView
    from sigmf_zarr.store._container import SigMFZarrStore


def _exact_samples(
    samples: npt.ArrayLike, dtype: npt.DTypeLike
) -> npt.NDArray[Any]:
    """Convert samples to a stored dtype only when every value is preserved.

    Args:
        samples: Numeric or Boolean sample values.
        dtype: Stored sample dtype.

    Returns:
        Samples with the stored dtype.

    Raises:
        ValueError: If the values are not numeric, or the conversion would
            wrap, round, saturate, or discard an imaginary component.
    """
    source = np.asarray(samples)
    target = np.dtype(dtype)
    if not is_numeric_sample_dtype(source.dtype):
        raise ValueError(f"Samples must be numeric, got dtype {source.dtype}")
    if source.dtype.kind in "iu" and target.kind in "iu":
        source_limits = np.iinfo(source.dtype)
        target_limits = np.iinfo(target)
        # Signedness changes can wrap and still survive a round trip. Each
        # compared bound fits the source dtype, avoiding mixed-sign promotion.
        if (
            target_limits.min > source_limits.min
            and np.any(source < target_limits.min)
        ) or (
            target_limits.max < source_limits.max
            and np.any(source > target_limits.max)
        ):
            raise ValueError(
                f"Samples of dtype {source.dtype} cannot be stored as "
                f"{target} "
                "without changing their values"
            )
    # Widening within one kind is exact. Other casts, including integer to
    # floating point, are checked by a round trip through the stored dtype.
    if source.dtype.kind == target.kind and np.can_cast(
        source.dtype, target, casting="safe"
    ):
        return np.asarray(source, dtype=target)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        converted = source.astype(target)
        restored = converted.astype(source.dtype)
    # A round trip does not detect infinity. Integer conversion maps it to an
    # integer bound, and float16 maps a large integer bound back to it.
    non_finite = (
        target.kind in "biu" and not np.all(np.isfinite(source))
    ) or (
        target.kind in "fc"
        and np.any(np.isfinite(source) & ~np.isfinite(converted))
    )
    if non_finite or not equal_sample_values(source, restored):
        raise ValueError(
            f"Samples of dtype {source.dtype} cannot be stored as {target} "
            "without changing their values"
        )
    return converted


_INT64_MAX = 2**63 - 1
"""Greatest sample index that the SigMF schema allows."""

_NAME_PREVIEW_LENGTH = 8
"""Greatest number of names that an error message lists."""


def _check_sample_index(value: object, *, name: str) -> None:
    """Require a sample index within the range of the SigMF schema.

    The schema bounds `core:offset` and `core:sample_start` to the int64 range,
    on which coordinate arithmetic relies.

    Args:
        value: Candidate sample index.
        name: Field name for the error message.

    Raises:
        ValueError: If `value` is not an integer from 0 to 2**63 - 1.
    """
    if type(value) is not int or not 0 <= value <= _INT64_MAX:
        raise ValueError(
            f"{name} must be a nonnegative integer at most {_INT64_MAX}"
        )


def _name_preview(names: Sequence[str]) -> str:
    """Format a list of names for an error message, truncating long lists.

    Args:
        names: Names in display order.

    Returns:
        Bracketed name list, followed by the number of omitted names.
    """
    shown = ", ".join(repr(name) for name in names[:_NAME_PREVIEW_LENGTH])
    omitted = len(names) - _NAME_PREVIEW_LENGTH
    return f"[{shown}]" + (f" and {omitted} more" if omitted > 0 else "")


def _is_channel_group_name(name: str, count: int) -> bool:
    """Return whether a name is the canonical decimal of a channel index.

    Args:
        name: Child group name below `channels/`.
        count: Number of declared channels.

    Returns:
        True for a name such as `3` that names a channel below `count`.
    """
    return (
        name.isascii()
        and name.isdecimal()
        and len(name) <= len(str(count))
        and (name == "0" or not name.startswith("0"))
        and int(name) < count
    )


def _check_sigmf_schema(
    global_fields: JSONObject,
    captures: list[JSONValue],
    *,
    name: str,
    annotations: list[JSONValue] | None = None,
) -> None:
    """Check metadata fields against the schema that validation applies.

    `validate_store()` checks recording metadata against the SigMF core schema,
    with a placeholder `core:datatype` when none is declared. Managed setters
    apply the same check to the fields they write, so they cannot store
    metadata that validation rejects.

    Args:
        global_fields: Global fields to check.
        captures: Ordered capture records to check.
        name: Metadata name for error messages.
        annotations: Annotation records to check, or `None` for none.

    Raises:
        ValueError: If the fields violate the SigMF schema.
    """
    document: JSONObject = {
        "global": {"core:datatype": "rf32_le", **global_fields},
        "captures": captures,
        "annotations": annotations or [],
    }
    with warnings.catch_warnings():
        # sigmf warns about undeclared namespaces, which SigMF-Zarr permits.
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            _check_reserved_signal_fields(
                document,
                namespace=SigMFRecording.ZARR_EXTENSION_NAMESPACE,
                name="SigMF metadata",
            )
            validate_sigmf_schema(document)
        except ValueError as exc:
            raise ValueError(f"Invalid {name}: {exc}") from exc


def _resolve_item_entry(shared: JSONObject, entry: JSONObject) -> JSONObject:
    """Resolve shared metadata and one decoded per-item bundle.

    Args:
        shared: Shared recording metadata.
        entry: Decoded per-item metadata bundle.

    Returns:
        Resolved `global`, `captures`, and `annotations`. The result shares
        nested objects with the arguments, so callers must not modify it.
    """
    metadata: JSONObject = {
        "global": {
            **cast(JSONObject, shared.get("global", {})),
            **cast(JSONObject, entry.get("global", {})),
        }
    }
    for key in ("captures", "annotations"):
        common = cast(list[JSONValue], shared.get(key, []))
        local = cast(list[JSONValue], entry.get(key, []))
        # Reuse the shared list when the item adds nothing, so the cost per
        # item does not grow with shared annotations.
        metadata[key] = [*common, *local] if local else common
    return metadata


def _check_signal_metadata(
    document: JSONObject, *, name: str, sample_count: int
) -> None:
    """Check a proposed SigMF document in time-sample coordinates.

    This operation raises `ValueError` if the metadata violates the SigMF
    schema or sample spans.

    Args:
        document: Globals, captures, and annotations to check.
        name: Metadata name for errors.
        sample_count: Proposed length of the time axis.
    """
    global_info = cast(JSONObject, document.get("global", {}))
    captures = cast(list[JSONObject], document.get("captures", []))
    annotations = cast(list[JSONObject], document.get("annotations", []))
    _check_sigmf_schema(
        global_info,
        cast(list[JSONValue], captures),
        name=name,
        annotations=cast(list[JSONValue], annotations),
    )
    _validate_sample_metadata(
        global_info, captures, annotations, sample_count=sample_count
    )


def _check_shared_item_metadata(
    shared: JSONObject, *, start: int, stop: int, sample_count: int
) -> None:
    """Check projections when a range of items has no local metadata.

    This operation raises `ValueError` if a projection violates the schema or
    sample spans.

    Args:
        shared: Proposed shared recording metadata.
        start: First affected item position.
        stop: Exclusive end of the affected range.
        sample_count: Proposed time length of each item.
    """
    # Between shared capture starts, only source anchors can differ. The
    # projection retains anchors at the capture start and omits them later.
    if start >= stop:
        return
    positions = {start}
    for capture in cast(list[JSONObject], shared.get("captures", [])):
        position = capture.get("core:sample_start")
        if type(position) is int and start <= position < stop:
            positions.add(position)
    for item in sorted(positions):
        _check_projected_item_metadata(
            shared, item, {}, sample_count=sample_count
        )


def _check_projected_item_metadata(
    shared: JSONObject, item: int, entry: JSONObject, *, sample_count: int
) -> JSONObject:
    """Check one item's resolved SigMF metadata before a write or export.

    Args:
        shared: Shared recording metadata, including proposed changes.
        item: Item position.
        entry: Per-item metadata bundle.
        sample_count: Proposed time length of the item.

    Returns:
        Projected metadata checked against the SigMF schema and spans.

    Raises:
        ValueError: If the projected metadata violates SigMF schema or
            sample-span requirements.
    """
    try:
        resolved = _resolve_item_entry(shared, entry)
        metadata = sort_signal_metadata(
            project_item_metadata(resolved, shared, entry, item)
        )
        _check_signal_metadata(
            metadata, name=f"item {item} metadata", sample_count=sample_count
        )
        return metadata
    except ValueError as exc:
        raise ValueError(f"item {item}: {exc}") from exc


def _check_sha512_digest(value: object) -> None:
    """Require `core:sha512` to be exactly 128 hexadecimal digits.

    The SigMF schema pattern has no end anchor, so it accepts trailing text.

    Args:
        value: Proposed `core:sha512` value.

    Raises:
        ValueError: If `value` is a string that is not exactly 128 hexadecimal
            digits. Other types are left to the schema.
    """
    if isinstance(value, str) and not _is_sha512_digest(value):
        raise ValueError(
            f"{SHA512_KEY!r} must be exactly 128 hexadecimal digits"
        )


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

    def __init__(
        self,
        store: SigMFZarrStore,
        recording_name: str,
        *,
        validation: Literal["full", "structural"] = "structural",
        create: bool = False,
        overwrite: bool = False,
        batched: bool = False,
        sample_dtype: npt.DTypeLike = np.float32,
        sample_shape: tuple[int, ...] | None = None,
        sample_axes: tuple[str, ...] | None = None,
        global_metadata: JSONObject | None = None,
        captures: list[JSONObject] | None = None,
        annotations: list[JSONObject] | None = None,
        channel_metadata: Sequence[JSONObject] | None = None,
        sample_chunks: tuple[int, ...] | None = None,
        sample_shards: ShardsLike | None = None,
        sample_compressor: CompressorLike = "auto",
        sample_checksum: ChecksumName | None = "crc32c",
    ) -> None:
        """Open an existing recording or create a new one.

        Use :meth:`SigMFRecordings.open` and :meth:`SigMFRecordings.create`
        rather than calling the constructor directly. Without `create`, the
        recording must exist and the creation arguments are ignored.

        This operation raises `KeyError` if `create` is false and the recording
        does not exist.

        Args:
            store: Parent SigMF-Zarr store containing the recording.
            recording_name: Recording identifier under `recordings/`.
            validation: Whether to validate only the storage descriptors of
                per-item metadata (`structural`, the default) or every stored
                JSON entry as well (`full`). Structural opening reads no array
                chunks, so its cost does not depend on the number of items.
                Accessors validate the entries they read.
            create: Whether to create the recording instead of opening it.
            overwrite: Whether creation may replace an existing recording.
            batched: Whether the `samples` array includes a leading batch axis
                of homogeneous samples.
            sample_dtype: Element dtype for the sample array when creating a
                new recording: a Boolean, integer, floating-point, or complex
                dtype. A big-endian dtype is stored and recorded in
                little-endian byte order.
            sample_shape: Per-sample tensor shape when creating a new
                recording. When `batched` is true, this excludes the leading
                batch axis. Otherwise, it is the full sample array shape.
            sample_axes: Optional axis names for `sample_shape`. When omitted,
                axes are inferred from the shape.
            global_metadata: SigMF-like global metadata to store on a newly
                created recording.
            captures: SigMF-like captures metadata to store on a newly created
                recording.
            annotations: SigMF-like annotations metadata to store on a newly
                created recording.
            channel_metadata: Optional metadata object for each declared
                channel in a newly created recording.
            sample_chunks: Optional chunk shape for the sample array when
                creating a new recording.
            sample_shards: Optional shard shape for the sample array when
                creating a new recording.
            sample_compressor: Optional compressor for the sample array when
                creating a new recording. Accepted forms follow
                :meth:`SigMFZarrStore.create_array`.
            sample_checksum: Optional chunk-level checksum for the sample
                array. Defaults to `crc32c`.

        Raises:
            ValueError: If `overwrite` is requested without `create`, the
                recording exists and `overwrite` is false, creation lacks a
                valid `sample_shape`, the validation mode is unsupported, or
                stored metadata is malformed.
        """
        if validation not in {"full", "structural"}:
            raise ValueError("validation must be full or structural")
        if overwrite and not create:
            raise ValueError("overwrite requires create=True")
        _validate_resource_name(recording_name, kind="Recording")
        self._store = store
        self._recording_name = recording_name
        if create:
            sample_shape = _python_dimensions(sample_shape)
            sample_chunks = _python_dimensions(sample_chunks)
            sample_shards = _python_dimensions(sample_shards)
        # Only creation needs rollback. An open must not write or delete
        # anything, even when the recording is damaged.
        with (
            replacement_transaction(
                store._recordings_group,
                recording_name,
                overwrite=overwrite,
                parents=(store._refresh_root(),),
            )
            if create
            else nullcontext()
        ):
            self._ensure_exists(
                create=create,
                overwrite=overwrite,
                batched=batched,
                sample_dtype=sample_dtype,
                sample_shape=sample_shape,
                sample_axes=sample_axes,
                global_metadata=global_metadata,
                captures=captures,
                annotations=annotations,
                channel_metadata=channel_metadata,
                sample_chunks=sample_chunks,
                sample_shards=sample_shards,
                sample_compressor=sample_compressor,
                sample_checksum=sample_checksum,
            )
            self._validate_metadata_attrs()
            self._validate_sample_array_shape()
            self._validate_item_metadata_array(entries=validation == "full")
            self._validate_channel_metadata_groups()
            self._validate_sample_checksum()

    def _validate_metadata_attrs(self) -> None:
        """Validate recording JSON attributes and stored dtype metadata.

        Raises:
            ValueError: If metadata is malformed, the declared dtype is not
                numeric, is not the canonical NumPy dtype string, is
                big-endian, or does not describe the samples array, or a
                complex dtype is declared with an `iq` axis.
        """
        global_metadata = json_object(
            self._raw_group.attrs.get("global", {}),
            name=f"recording {self.name!r} global metadata",
        )
        declarations = json_object_list(
            global_metadata.get("core:extensions", []), name="core:extensions"
        )
        managed = [
            entry
            for entry in declarations
            if entry.get("name") == self.ZARR_EXTENSION_NAMESPACE
        ]
        if (
            len(managed) != 1
            or managed[0].get("version") != self.ZARR_EXTENSION_VERSION
            or managed[0].get("optional") is not True
        ):
            raise ValueError(
                f"Recording {self.name!r} core:extensions must declare "
                f"one optional {self.ZARR_EXTENSION_NAMESPACE!r} extension "
                f"with version {self.ZARR_EXTENSION_VERSION!r}"
            )
        json_object_list(
            self._raw_group.attrs.get("captures", []),
            name=f"recording {self.name!r} captures",
        )
        json_object_list(
            self._raw_group.attrs.get("annotations", []),
            name=f"recording {self.name!r} annotations",
        )
        field = f"{self.ZARR_EXTENSION_NAMESPACE}:dtype"
        declared_dtype = global_metadata.get(field)
        if not isinstance(declared_dtype, str):
            raise ValueError(
                f"Recording {self.name!r} is missing required {field!r} "
                "metadata"
            )
        try:
            normalized_dtype = np.dtype(declared_dtype).str
        except TypeError as exc:
            raise ValueError(
                f"Recording {self.name!r} has invalid {field!r}: "
                f"{declared_dtype!r}"
            ) from exc
        if not is_numeric_sample_dtype(declared_dtype):
            raise ValueError(
                f"Recording {self.name!r} {field!r} value {declared_dtype!r} "
                "is not a Boolean, integer, floating-point, or complex dtype"
            )
        if not is_logical_sample_dtype(declared_dtype):
            raise ValueError(
                f"Recording {self.name!r} {field!r} value {declared_dtype!r} "
                "must use little-endian byte order"
            )
        # Other spellings, such as `float32` or `=f4`, would change the
        # metadata hash for identical content and need NumPy to interpret.
        if normalized_dtype != declared_dtype:
            raise ValueError(
                f"Recording {self.name!r} {field!r} value {declared_dtype!r} "
                f"is not the canonical dtype string {normalized_dtype!r}"
            )
        actual_dtype = np.dtype(cast(Any, self._samples_array.dtype)).str
        if normalized_dtype != actual_dtype:
            raise ValueError(
                f"Recording {self.name!r} {field!r} value {declared_dtype!r} "
                f"does not match samples dtype {actual_dtype!r}"
            )
        type(self)._check_complex_axes(
            np.dtype(declared_dtype), self._stored_sample_axes()
        )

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

    def _ensure_exists(
        self,
        *,
        create: bool,
        overwrite: bool,
        batched: bool,
        sample_dtype: npt.DTypeLike,
        sample_shape: tuple[int, ...] | None,
        sample_axes: tuple[str, ...] | None,
        global_metadata: JSONObject | None,
        captures: list[JSONObject] | None,
        annotations: list[JSONObject] | None,
        channel_metadata: Sequence[JSONObject] | None,
        sample_chunks: tuple[int, ...] | None,
        sample_shards: ShardsLike | None,
        sample_compressor: CompressorLike,
        sample_checksum: ChecksumName | None,
    ) -> None:
        """Create the backing recording group or require that it exists.

        Args:
            create: Whether to create the recording instead of opening it.
            overwrite: Whether creation may replace an existing recording.
            batched: Whether the sample array includes a batch axis.
            sample_dtype: Element dtype for a new sample array.
            sample_shape: Per-sample shape for a new sample array.
            sample_axes: Optional axis names for a new sample array.
            global_metadata: SigMF-like global metadata for a new recording.
            captures: Capture metadata for a new recording.
            annotations: Annotation metadata for a new recording.
            channel_metadata: Optional metadata for each channel.
            sample_chunks: Optional sample chunk shape.
            sample_shards: Optional sample shard shape.
            sample_compressor: Optional sample compressor.
            sample_checksum: Optional chunk-level sample checksum.

        Raises:
            KeyError: If `create` is false and the recording does not exist.
            ValueError: If the recording exists and `overwrite` is false, or
                creation lacks a valid `sample_shape`.
        """
        exists = child_exists(self._store._recordings_group, self.name)
        if not create:
            if not exists:
                raise KeyError(self.name)
            try:
                _ = self._raw_group
            except DAMAGED_METADATA_ERRORS as exc:
                raise ValueError(
                    f"Recording {self.name!r} has damaged group metadata: "
                    f"{exc}"
                ) from exc
            return
        if exists and not overwrite:
            raise ValueError(
                f"Recording {self.name!r} already exists. Pass "
                "overwrite=True to replace it"
            )
        self._store._invalidate_metadata_integrity()
        if exists:
            del self._store._recordings_group[self.name]
        self._create_group(
            batched=batched,
            sample_dtype=sample_dtype,
            sample_shape=sample_shape,
            sample_axes=sample_axes,
            global_metadata=global_metadata,
            captures=captures,
            annotations=annotations,
            channel_metadata=channel_metadata,
            sample_chunks=sample_chunks,
            sample_shards=sample_shards,
            sample_compressor=sample_compressor,
            sample_checksum=sample_checksum,
        )

    def _create_group(
        self,
        *,
        batched: bool,
        sample_dtype: npt.DTypeLike,
        sample_shape: tuple[int, ...] | None,
        sample_axes: tuple[str, ...] | None,
        global_metadata: JSONObject | None,
        captures: list[JSONObject] | None,
        annotations: list[JSONObject] | None,
        channel_metadata: Sequence[JSONObject] | None,
        sample_chunks: tuple[int, ...] | None,
        sample_shards: ShardsLike | None,
        sample_compressor: CompressorLike,
        sample_checksum: ChecksumName | None,
    ) -> None:
        """Create the Zarr group and arrays for a new recording.

        Args:
            batched: Whether the sample array includes a batch axis.
            sample_dtype: Element dtype for the sample array.
            sample_shape: Per-sample shape for the sample array.
            sample_axes: Optional axis names for the sample array.
            global_metadata: SigMF-like global metadata.
            captures: Capture metadata.
            annotations: Annotation metadata.
            channel_metadata: Optional metadata for each channel.
            sample_chunks: Optional sample chunk shape.
            sample_shards: Optional sample shard shape.
            sample_compressor: Optional sample compressor.
            sample_checksum: Optional chunk-level sample checksum.

        Raises:
            ValueError: If `sample_shape` is empty or contains non-positive
                dimensions, `sample_dtype` is not a Boolean, integer,
                floating-point, or complex dtype, or a complex `sample_dtype`
                is combined with an `iq` axis.
        """
        if not sample_shape:
            raise ValueError("sample_shape must not be empty when creating")
        # Both Zarr formats store and record the same little-endian dtype, so
        # recording metadata does not depend on the source byte order.
        sample_dtype = logical_sample_dtype(sample_dtype)
        if not is_numeric_sample_dtype(sample_dtype):
            raise ValueError(
                "sample_dtype must be a Boolean, integer, floating-point, or "
                f"complex dtype, got {sample_dtype.str!r}"
            )
        if any(dim <= 0 for dim in sample_shape):
            raise ValueError(
                f"sample_shape dimensions must be positive, got {sample_shape}"
            )
        if sample_checksum not in {None, "crc32c"}:
            raise ValueError(
                f"Unsupported sample checksum {sample_checksum!r}"
            )
        if self._store.zarr_format == 2 and sample_shards is not None:
            raise ValueError(
                "Sample sharding requires Zarr format 3. Omit sample_shards "
                "or create a Zarr format 3 store"
            )
        sample_compressor_v2 = (
            type(self)._sample_compressor_v2(sample_compressor)
            if self._store.zarr_format == 2
            else None
        )
        sample_compressors_v3 = (
            type(self)._sample_compressors(
                sample_compressor,
                sample_checksum=sample_checksum,
            )
            if self._store.zarr_format == 3
            else None
        )

        normalized_axes = type(self)._normalize_sample_axes(
            sample_shape,
            sample_axes=sample_axes,
        )
        type(self)._check_complex_axes(sample_dtype, normalized_axes)
        normalized_channels = type(self)._normalize_channel_metadata(
            sample_shape,
            sample_axes=normalized_axes,
            channel_metadata=channel_metadata,
        )
        # Reject malformed caller metadata before writing any arrays.
        json_object(global_metadata or {}, name="global metadata")
        recording_captures = json_object_list(captures or [], name="captures")
        recording_annotations = json_object_list(
            annotations or [], name="annotations"
        )
        type(self)._check_creation_metadata(
            global_metadata or {},
            recording_captures,
            recording_annotations,
            batched=batched,
            sample_count=sample_shape[normalized_axes.index("time")],
        )
        group = self._store._recordings_group.create_group(self.name)
        chunk_shape = sample_chunks or type(self)._default_creation_chunks(
            sample_dtype,
            sample_shape,
            sample_axes=normalized_axes,
            batched=batched,
            sample_shards=sample_shards,
        )
        array_shape = (0, *sample_shape) if batched else sample_shape
        if self._store.zarr_format == 2:
            group.create_array(
                "samples",
                shape=array_shape,
                dtype=sample_dtype,
                chunks=chunk_shape,
                compressor=sample_compressor_v2,
                filters=(
                    [NumcodecsCRC32C()]
                    if sample_checksum == "crc32c"
                    else None
                ),
            )
        else:
            group.create_array(
                "samples",
                shape=array_shape,
                dtype=sample_dtype,
                chunks=chunk_shape,
                shards=sample_shards,
                compressors=sample_compressors_v3,
            )
        group.create_group("extensions")
        group.create_group("indexes")
        channels = group.create_group("channels")
        for channel_index, metadata in enumerate(normalized_channels):
            channel = channels.create_group(str(channel_index))
            channel.attrs.update(metadata)
        recording_global = self._normalize_global_metadata(
            global_metadata,
            sample_dtype=cast(Array[Any], group["samples"]).dtype,
            sample_shape=sample_shape,
            sample_axes=normalized_axes,
            sample_checksum=sample_checksum,
        )
        group.attrs.update(
            {
                "global": recording_global,
                "captures": recording_captures,
                "annotations": recording_annotations,
            }
        )

    @classmethod
    def _check_creation_metadata(
        cls,
        global_metadata: JSONObject,
        captures: list[JSONObject],
        annotations: list[JSONObject],
        *,
        batched: bool,
        sample_count: int,
    ) -> None:
        """Apply the schema and sample-span checks of validation.

        Args:
            global_metadata: Caller global metadata.
            captures: Caller captures.
            annotations: Caller annotations.
            batched: Whether the recording has an item axis.
            sample_count: Initial time length. A batched recording starts with
                no items, so only its shared fields are checked.

        Raises:
            ValueError: If the metadata violates the SigMF schema, or a span
                lies outside the samples. Export would refuse such a recording.
        """
        fields = {
            key: value
            for key, value in global_metadata.items()
            if key != "core:extensions"
            and not key.startswith(
                f"{SigMFRecording.ZARR_EXTENSION_NAMESPACE}:"
            )
        }
        _check_sigmf_schema(
            fields,
            cast(list[JSONValue], captures),
            name="creation metadata",
            annotations=cast(list[JSONValue], annotations),
        )
        _check_sha512_digest(fields.get(SHA512_KEY))
        try:
            if batched:
                _validate_batched_shared_spans(global_metadata, captures)
            else:
                _validate_sample_metadata(
                    global_metadata,
                    captures,
                    annotations,
                    sample_count=sample_count,
                )
        except ValueError as exc:
            raise ValueError(f"Invalid creation metadata: {exc}") from exc

    @staticmethod
    def _largest_divisor_at_most(value: int, limit: int) -> int:
        """Return the largest divisor of a positive integer within a limit.

        Args:
            value: Positive integer to divide.
            limit: Positive upper bound.

        Returns:
            Largest `d <= limit` such that `value % d == 0`.
        """
        # The requested chunk length bounds the useful divisors. A search to
        # the square root of an arbitrary shard extent can take unbounded time
        # before Zarr validates the proposed layout.
        root = math.isqrt(value)
        if limit <= root:
            for divisor in range(limit, 0, -1):
                if value % divisor == 0:
                    return divisor
        best = 1
        for small in range(1, root + 1):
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

    def _stored_sample_shape(self) -> tuple[int, ...]:
        """Return the stored logical sample shape metadata.

        Returns:
            Logical sample shape stored in global metadata.

        Raises:
            ValueError: If the metadata is missing or malformed.
        """
        field = f"{self.ZARR_EXTENSION_NAMESPACE}:sample-shape"
        value = self.global_metadata.get(field)
        if not isinstance(value, list):
            raise ValueError(
                f"Recording {self.name!r} is missing required {field!r} "
                "metadata"
            )

        sample_shape: list[int] = []
        for dim in value:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
                raise ValueError(
                    f"Recording {self.name!r} has invalid {field!r} "
                    f"metadata: {value!r}"
                )
            sample_shape.append(dim)
        return tuple(sample_shape)

    def _stored_sample_axes(self) -> tuple[str, ...]:
        """Return the stored logical sample-axis metadata.

        Returns:
            Logical sample-axis names stored in global metadata.

        Raises:
            ValueError: If the metadata is missing or malformed.
        """
        field = f"{self.ZARR_EXTENSION_NAMESPACE}:sample-axes"
        value = self.global_metadata.get(field)
        if not isinstance(value, list):
            raise ValueError(
                f"Recording {self.name!r} is missing required {field!r} "
                "metadata"
            )
        if not all(isinstance(axis, str) for axis in value):
            raise ValueError(
                f"Recording {self.name!r} has invalid {field!r} metadata: "
                f"{value!r}"
            )
        return tuple(cast(list[str], value))

    def _validate_sample_array_shape(self) -> None:
        """Validate that sample rank agrees with stored sample shape.

        Raises:
            ValueError: If the sample array rank is inconsistent with
                `sigmf-zarr:sample-shape` or `sigmf-zarr:sample-axes`.
        """
        sample_shape = self._stored_sample_shape()
        _ = self.sample_axes
        actual_shape = (
            tuple(int(dim) for dim in self.samples.shape[1:])
            if self.batched
            else tuple(int(dim) for dim in self.samples.shape)
        )
        if actual_shape != sample_shape:
            raise ValueError(
                f"Recording {self.name!r} sample array shape {actual_shape!r} "
                "is inconsistent with stored "
                f"{self.ZARR_EXTENSION_NAMESPACE}:sample-shape "
                f"{sample_shape!r}"
            )

    def _validate_item_metadata_fill_value(
        self, item_metadata: Array[Any]
    ) -> None:
        """Require the empty string as the per-item metadata fill value.

        Missing chunks read as the fill value. The empty string is not a JSON
        object, so entry validation stops at the first missing chunk instead of
        iterating over every chunk that the declared shape implies.

        Args:
            item_metadata: Backing per-item metadata array.

        Raises:
            ValueError: If the fill value is not the empty string.
        """
        fill_value = item_metadata.fill_value
        if not isinstance(fill_value, str) or fill_value:
            raise ValueError(
                f"Recording {self.name!r} item_metadata fill value must be "
                f"the empty string, got {fill_value!r}"
            )

    def _validate_item_metadata_array(
        self,
        *,
        entries: bool = True,
        on_entry: Callable[[int, JSONObject], None] | None = None,
    ) -> None:
        """Validate optional per-item metadata storage.

        Args:
            entries: Whether to validate every stored JSON entry as well.
            on_entry: Optional check for each decoded entry.

        Raises:
            ValueError: If the recording layout, array shape, checksum, fill
                value, or an encoded metadata entry is invalid.
        """
        present = "item_metadata" in self._raw_group.array_keys()
        if not present:
            return
        if not self.batched:
            raise ValueError(
                f"Recording {self.name!r} has item_metadata but is not batched"
            )

        item_metadata = self._item_metadata_array
        expected_shape = (len(self),)
        if item_metadata.shape != expected_shape:
            raise ValueError(
                f"Recording {self.name!r} item_metadata shape "
                f"{item_metadata.shape!r} does not match item axis shape "
                f"{expected_shape!r}"
            )
        array_metadata = cast(Any, item_metadata.metadata)
        stored_dtype = (
            array_metadata.dtype
            if self._store.zarr_format == 2
            else array_metadata.data_type
        )
        if not isinstance(stored_dtype, VariableLengthUTF8):
            raise ValueError("item_metadata must use variable-length UTF-8")
        if self._store.zarr_format == 2:
            filters = array_metadata.filters or ()
            has_crc32c = any(
                isinstance(codec, NumcodecsCRC32C) for codec in filters
            )
        else:
            has_crc32c = type(self)._codecs_have_crc32c(array_metadata.codecs)
        if not has_crc32c:
            raise ValueError(
                f"Recording {self.name!r} item_metadata chunks must use CRC32C"
            )
        self._validate_item_metadata_fill_value(item_metadata)

        if entries:
            self._validate_item_metadata_entries(on_entry=on_entry)

    def _validate_item_metadata_entries(
        self,
        *,
        start_item: int = 0,
        max_text_bytes: int | None = None,
        on_entry: Callable[[int, JSONObject], None] | None = None,
    ) -> bool:
        """Validate stored per-item JSON entries in item order.

        Entries are read one physical chunk at a time, which bounds memory by
        one decoded chunk and avoids one read per item on remote stores. Call
        this only after the storage descriptors have been validated.

        This operation raises `ValueError` if an entry that was checked is not
        a valid metadata bundle.

        Args:
            start_item: First item position to check.
            max_text_bytes: Greatest total UTF-8 size of the entries to decode,
                or ``None`` for no limit.
            on_entry: Optional check called with each item position and its
                decoded entry. It may raise `ValueError`.

        Returns:
            True if every entry was validated, or False if the entries hold
            more than `max_text_bytes` bytes of text. In that case the entries
            after the limit are not checked.
        """
        if not self.has_item_metadata:
            return True
        text_bytes = 0
        for start, encoded_entries in self._item_metadata_chunks(
            self._item_metadata_array, start_item=start_item
        ):
            for offset, raw in enumerate(encoded_entries):
                if max_text_bytes is not None:
                    text = str(raw)
                    text_bytes += (
                        len(text)
                        if text.isascii()
                        else len(text.encode("utf-8", "surrogatepass"))
                    )
                    if text_bytes > max_text_bytes:
                        return False
                entry = type(self)._decode_item_metadata_entry(
                    raw,
                    item_index=start + offset,
                )
                if on_entry is not None:
                    on_entry(start + offset, entry)
        return True

    @staticmethod
    def _item_metadata_chunks(
        array: Array[Any], *, start_item: int = 0
    ) -> Generator[tuple[int, npt.NDArray[np.object_]], None, None]:
        """Read encoded item entries in physical chunk order.

        Args:
            array: Aligned one-dimensional item metadata array.
            start_item: First item position to read.

        Yields:
            Absolute first item position and encoded entries in each slice.
        """
        chunk_length = max(int(array.chunks[0]), 1)
        item_count = int(array.shape[0])
        first_chunk = start_item // chunk_length * chunk_length
        for chunk_start in range(first_chunk, item_count, chunk_length):
            start = max(chunk_start, start_item)
            stop = min(chunk_start + chunk_length, item_count)
            yield start, np.asarray(array[start:stop], dtype=object)

    def _validate_channel_metadata_groups(self) -> None:
        """Validate channel count metadata and channel subgroups.

        Raises:
            ValueError: If the stored channel count or subgroup names do not
                match the declared sample axes.
        """
        if "channels" not in self._raw_group.group_keys():
            raise ValueError(
                f"Recording {self.name!r} is missing required 'channels' group"
            )

        field = f"{self.ZARR_EXTENSION_NAMESPACE}:num-channels"
        declared = self.global_metadata.get(field)
        if (
            isinstance(declared, bool)
            or not isinstance(declared, int)
            or declared <= 0
        ):
            raise ValueError(
                f"Recording {self.name!r} has invalid {field!r} metadata: "
                f"{declared!r}"
            )
        if declared != self.num_channels:
            raise ValueError(
                f"Recording {self.name!r} {field!r} value {declared} does "
                f"not match channel axis length {self.num_channels}"
            )

        # The declared count can be far larger than the store, so the names are
        # compared without building the expected set.
        expected = self.num_channels if "channel" in self.sample_axes else 0
        actual_groups = sorted(self._channels_group.group_keys())
        if len(actual_groups) != expected or not all(
            _is_channel_group_name(name, expected) for name in actual_groups
        ):
            expected_text = (
                f"channels '0' to {str(expected - 1)!r}"
                if expected
                else "no channel groups"
            )
            raise ValueError(
                f"Recording {self.name!r} channel groups "
                f"{_name_preview(actual_groups)} do not match {expected_text}"
            )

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

    def _validate_sample_checksum(self) -> None:
        """Validate checksum metadata against the sample codec pipeline.

        Raises:
            ValueError: If checksum metadata is invalid or disagrees with the
                sample array codecs.
        """
        field = f"{self.ZARR_EXTENSION_NAMESPACE}:checksum"
        declared = self.global_metadata.get(field)
        if declared is not None and declared != "crc32c":
            raise ValueError(
                f"Recording {self.name!r} has unsupported {field!r} "
                f"metadata: {declared!r}"
            )
        if self._store.zarr_format == 2:
            filters = cast(
                Sequence[object],
                getattr(self.samples.metadata, "filters", ()) or (),
            )
            has_crc32c = any(
                isinstance(codec, NumcodecsCRC32C) for codec in filters
            )
        else:
            codecs = cast(
                Sequence[object],
                getattr(self.samples.metadata, "codecs", ()),
            )
            has_crc32c = type(self)._codecs_have_crc32c(codecs)
        actual: ChecksumName | None = "crc32c" if has_crc32c else None
        if declared != actual:
            raise ValueError(
                f"Recording {self.name!r} {field!r} value {declared!r} "
                f"does not match sample codec checksum {actual!r}"
            )

    def __enter__(self) -> SigMFRecording:
        """Enter a recording context manager.

        Returns:
            This recording wrapper.
        """
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Exit a recording context manager.

        Args:
            exc_type: Exception type, if an exception was raised.
            exc: Exception instance, if an exception was raised.
            tb: Traceback object, if an exception was raised.
        """
        return None

    def __len__(self) -> int:
        """Return the number of batch items or one unbatched recording.

        Returns:
            Number of logical items in the recording.
        """
        return int(self.samples.shape[0]) if self.batched else 1

    def __repr__(self) -> str:
        """Return a concise debug representation.

        Returns:
            Debug representation string.
        """
        return (
            f"{type(self).__name__}("
            f"name={self.name!r}, "
            f"item_count={len(self)}, "
            f"sample_count={self.sample_count}, "
            f"sample_shape={self.sample_shape}, "
            f"sample_dtype={self.sample_dtype!r})"
        )

    def __getattr__(self, name: str) -> object:
        """Enable dynamic access to core global metadata fields.

        For example, `recording.sample_rate` maps to the `core:sample_rate`
        field in the recording's global metadata.

        Args:
            name: Attribute name to resolve.

        Returns:
            Metadata field value.

        Raises:
            SigMFAccessError: If the dynamic SigMF field is known but absent.
            AttributeError: If the name is not a supported dynamic attribute.
        """
        for key in SigMFFile.VALID_GLOBAL_KEYS:
            if key.startswith("core:") and key[5:] == name:
                field_value = self.get_global_field(key)
                if field_value is None:
                    raise SigMFAccessError(
                        f"Core field '{key}' does not exist in global metadata"
                    )
                return field_value

        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )

    def __setattr__(self, name: str, value: object) -> None:
        """Enable dynamic setting of core global metadata fields.

        Args:
            name: Attribute name to set.
            value: Attribute value.
        """
        if name.startswith("_") or hasattr(type(self), name):
            super().__setattr__(name, value)
            return

        for key in SigMFFile.VALID_GLOBAL_KEYS:
            if key.startswith("core:") and key[5:] == name:
                self.set_global_field(key, value)
                return

        super().__setattr__(name, value)

    @property
    def name(self) -> str:
        """Recording identifier relative to the `recordings/` group.

        Returns:
            Recording name.
        """
        return self._recording_name

    @property
    def _raw_group(self) -> Group:
        """Writable recording group used by managed implementation code.

        Returns:
            Backing Zarr group.
        """
        return without_consolidated_metadata(
            cast(Group, self._store._recordings_group[self._recording_name])
        )

    @property
    def group(self) -> ReadOnlyGroup:
        """Read-only recording group under the parent store.

        Returns:
            Read-only Zarr group view for the recording.
        """
        return ReadOnlyGroup(self._raw_group)

    @property
    def _samples_array(self) -> Array[Any]:
        """Writable sample array used by managed mutation paths.

        Returns:
            Backing Zarr sample array.
        """
        return cast(Array[Any], self._raw_group["samples"])

    @property
    def samples(self) -> ReadOnlyArray:
        """Chunked sample array for the recording.

        Returns:
            Read-only Zarr sample array view.
        """
        return ReadOnlyArray(self._samples_array)

    @property
    def extensions(self) -> ReadOnlyGroup:
        """Optional extension-specific groups for this recording.

        Returns:
            Read-only recording extensions group.
        """
        return ReadOnlyGroup(self._extensions_group)

    @property
    def _extensions_group(self) -> Group:
        """Writable extension group used by managed mutation paths.

        This operation raises `ValueError` if `extensions` is not a group.

        Returns:
            Backing extensions group.
        """
        return self._required_child_group("extensions")

    @property
    def _indexes_group(self) -> Group:
        """Writable index group used by managed mutation paths.

        This operation raises `ValueError` if `indexes` is not a group.

        Returns:
            Backing Zarr indexes group.
        """
        return self._required_child_group("indexes")

    def _required_child_group(self, name: str) -> Group:
        """Return a required child group of this recording.

        This operation raises `KeyError` if the child is absent.

        Args:
            name: Child group name.

        Returns:
            Backing child group.

        Raises:
            ValueError: If the child is an array rather than a group.
        """
        member = self._raw_group[name]
        if not isinstance(member, Group):
            raise ValueError(
                f"Recording {self.name!r} {name!r} must be a group"
            )
        return without_consolidated_metadata(member)

    @property
    def indexes(self) -> ReadOnlyGroup:
        """Axis-aligned metadata indexes for this recording.

        Returns:
            Read-only recording indexes group.
        """
        return ReadOnlyGroup(self._indexes_group)

    @property
    def _channels_group(self) -> Group:
        """Writable channel group used by managed implementation code.

        Returns:
            Backing channels group.
        """
        return without_consolidated_metadata(
            cast(Group, self._raw_group["channels"])
        )

    @property
    def channels(self) -> ReadOnlyGroup:
        """Channel-specific metadata groups for this recording.

        Returns:
            Recording channels group. It is empty when no explicit channel axis
            is declared.
        """
        return ReadOnlyGroup(self._channels_group)

    @property
    def sample_shape(self) -> tuple[int, ...]:
        """Per-sample tensor shape.

        This is the stored logical sample shape. When the recording is batched,
        it excludes the leading batch axis.

        Returns:
            Per-sample tensor shape.
        """
        return self._stored_sample_shape()

    @property
    def sample_axes(self) -> tuple[str, ...]:
        """Axis names for one logical sample item.

        This operation raises `ValueError` if the stored axis metadata is
        invalid.

        Returns:
            Sample-axis names corresponding to `sample_shape`.
        """
        return type(self)._normalize_sample_axes(
            self.sample_shape,
            sample_axes=self._stored_sample_axes(),
        )

    @property
    def runtime_axes(self) -> tuple[str, ...]:
        """Axis names for the actual sample array.

        Returns:
            Runtime axis names, including leading `item` for batched
            recordings.
        """
        if self.batched:
            return ("item", *self.sample_axes)
        return self.sample_axes

    def axis_index(self, axis_name: str) -> int:
        """Return the runtime index for a named sample axis.

        Args:
            axis_name: Axis name to locate.

        Returns:
            Axis index in the actual `samples` array.

        Raises:
            ValueError: If the axis is not present.
        """
        try:
            return self.runtime_axes.index(axis_name)
        except ValueError as exc:
            raise ValueError(
                f"Recording {self.name!r} has no axis {axis_name!r}"
            ) from exc

    @property
    def sample_count(self) -> int:
        """Number of samples along the SigMF time axis.

        Returns:
            Size of the `time` axis in the actual sample array.
        """
        return int(self.samples.shape[self.axis_index("time")])

    @property
    def num_channels(self) -> int:
        """Number of simultaneous sample channels.

        Returns:
            Explicit channel-axis length, or one when no channel axis is
            declared.
        """
        if "channel" not in self.sample_axes:
            return 1
        return int(self.samples.shape[self.axis_index("channel")])

    @property
    def batched(self) -> bool:
        """Whether the stored sample array includes a batch axis.

        Returns:
            True when the sample array has a leading batch axis.

        Raises:
            ValueError: If the sample array rank is inconsistent with
                `sigmf-zarr:sample-shape`.
        """
        stored_sample_shape = self._stored_sample_shape()
        sample_ndim = len(self.samples.shape)
        sample_shape_ndim = len(stored_sample_shape)

        if sample_ndim == sample_shape_ndim:
            return False
        if sample_ndim == sample_shape_ndim + 1:
            return True
        raise ValueError(
            f"Recording {self.name!r} sample array rank {sample_ndim} "
            "is inconsistent with stored "
            f"{self.ZARR_EXTENSION_NAMESPACE}:sample-shape "
            f"{stored_sample_shape!r}"
        )

    @property
    def sample_dtype(self) -> str:
        """Element dtype of the sample array.

        Returns:
            Sample array dtype string.
        """
        return str(self.samples.dtype)

    @property
    def zarr_format(self) -> ZarrFormat:
        """Physical Zarr format used by the parent store.

        Returns:
            Zarr format number, either 2 or 3.
        """
        return self._store.zarr_format

    @property
    def sample_checksum(self) -> ChecksumName | None:
        """Chunk-level checksum protecting the sample array.

        Returns:
            Checksum name, or `None` when checksums are disabled.
        """
        return cast(
            ChecksumName | None,
            self.global_metadata.get(
                f"{self.ZARR_EXTENSION_NAMESPACE}:checksum"
            ),
        )

    @property
    def integrity(self) -> JSONObject:
        """SigMF-Zarr-native integrity metadata for this recording.

        Returns:
            Integrity object containing any current internal hashes.
        """
        value = self._raw_group.attrs.get(INTEGRITY_ATTR, {})
        return cast(JSONObject, value) if isinstance(value, dict) else {}

    @property
    def sample_sha512(self) -> str | None:
        """Internal hash of the logical sample array.

        Returns:
            Declared sample SHA-512 digest, or ``None`` when absent.
        """
        value = self.integrity.get(self._INTEGRITY_SAMPLE_FIELD)
        return value if isinstance(value, str) else None

    @property
    def metadata_sha512(self) -> str | None:
        """Internal hash of the recording's logical metadata.

        Returns:
            Declared metadata SHA-512 digest, or ``None`` when absent.
        """
        value = self.integrity.get(self._INTEGRITY_METADATA_FIELD)
        return value if isinstance(value, str) else None

    def _set_integrity_hash(self, field: str, value: str) -> None:
        """Store one internal integrity hash.

        Args:
            field: Integrity object field to set.
            value: Lowercase SHA-512 digest.
        """
        integrity = dict(self.integrity)
        integrity.update(
            {
                "algorithm": INTEGRITY_ALGORITHM,
                "version": INTEGRITY_VERSION,
                field: value,
            }
        )
        self._raw_group.attrs[INTEGRITY_ATTR] = integrity

    def _invalidate_integrity(
        self,
        *,
        metadata: bool = False,
        samples: bool = False,
    ) -> None:
        """Remove internal hashes affected by a managed mutation.

        Args:
            metadata: Whether logical metadata changed.
            samples: Whether logical sample values changed.
        """
        if metadata:
            invalidate_store = getattr(
                self._store,
                "_invalidate_metadata_integrity",
                None,
            )
            if callable(invalidate_store):
                invalidate_store()
        group = getattr(self, "group", None)
        if group is None:
            return
        integrity = dict(self.integrity)
        if metadata:
            integrity.pop(self._INTEGRITY_METADATA_FIELD, None)
        if samples:
            integrity.pop(self._INTEGRITY_SAMPLE_FIELD, None)
        hash_fields = {
            self._INTEGRITY_METADATA_FIELD,
            self._INTEGRITY_SAMPLE_FIELD,
        }
        if not hash_fields.intersection(integrity):
            if INTEGRITY_ATTR in self._raw_group.attrs:
                del self._raw_group.attrs[INTEGRITY_ATTR]
            return
        self._raw_group.attrs[INTEGRITY_ATTR] = integrity

    @contextmanager
    def _mutation(
        self,
        *,
        metadata: bool = False,
        samples: bool = False,
    ) -> Generator[None, None, None]:
        """Invalidate affected hashes before a managed mutation.

        Args:
            metadata: Whether logical metadata may change.
            samples: Whether logical sample values may change.

        Yields:
            Control to the mutation body after invalidation.
        """
        # Invalidate before yielding so an exception can never leave a stale
        # hash that still claims to describe partially mutated content.
        self._invalidate_integrity(metadata=metadata, samples=samples)
        if samples:
            self.clear_sha512()
        yield

    def _invalidate_axis_indexes(self, axis: str) -> None:
        """Mark every index aligned with an axis as invalid.

        Args:
            axis: Runtime axis whose length or positions changed.
        """
        self._invalidate_integrity(metadata=True)
        for _, index in members(self._indexes_group, max_depth=None):
            if not isinstance(index, Array):
                continue
            if index.attrs.get("axis") != axis:
                continue
            mark_index_invalid(index, f"axis {axis!r} changed")

    def _validate_mutated_index(
        self, index_name: str, index: Array[Any]
    ) -> None:
        """Validate and mark one successfully mutated index as current.

        Args:
            index_name: Recording-level index name.
            index: Mutated backing Zarr array.

        Raises:
            ValueError: If the array is not one-dimensional, its axis is
                invalid, its length does not match the indexed axis, or a
                required descriptor is missing or malformed.
        """
        error = self._index_structure_error(index_name, index)
        if error is not None:
            raise ValueError(error)
        clear_index_markers(index)

    def _index_structure_error(
        self,
        index_name: str,
        index: Array[Any],
    ) -> str | None:
        """Return a structural error for one recording index.

        Args:
            index_name: Recording-level index name.
            index: Backing Zarr index array.

        Returns:
            Error message, or ``None`` when the index is structurally valid.
        """
        if index.ndim != 1:
            return (
                f"Index {index_name!r} must be one-dimensional, got "
                f"shape {index.shape}"
            )
        for key in ("field", "kind"):
            value = index.attrs.get(key)
            if not isinstance(value, str) or not value:
                return (
                    f"Index {index_name!r} requires a nonempty string {key!r}"
                )
        axis = index.attrs.get("axis")
        if not isinstance(axis, str) or axis not in self.runtime_axes:
            return f"Index {index_name!r} has invalid axis {axis!r}"
        axis_length = int(self._samples_array.shape[self.axis_index(axis)])
        index_length = int(index.shape[0])
        if index_length != axis_length:
            return (
                f"Index {index_name!r} length {index_length} does not match "
                f"axis {axis!r} length {axis_length}"
            )
        return None

    def _invalid_index_reason(self) -> str | None:
        """Return the reason that any recording index is invalid.

        Returns:
            Error message for the first invalid index, or ``None``.
        """
        for index_name, index in sorted(
            members(self._indexes_group, max_depth=None)
        ):
            if not isinstance(index, Array):
                continue
            marker_error = index_marker_error(index_name, index.attrs)
            if marker_error is not None:
                return marker_error
            error = self._index_structure_error(index_name, index)
            if error is not None:
                return error
        return None

    @contextmanager
    def mutate_samples(self) -> Generator[Array[Any], None, None]:
        """Provide writable sample access with conservative invalidation.

        The context is intended for value updates that do not resize or
        otherwise reconfigure the sample array. Use :meth:`set_samples` or
        :meth:`append_samples` for shape changes so aligned metadata can be
        maintained.

        Yields:
            Writable backing Zarr sample array.

        Raises:
            ValueError: If an item metadata bundle is invalid or the mutation
                changes the sample array shape. After a shape change, the
                original shape is restored. Values outside a shrunken extent
                may be lost, and the sample hashes remain absent.
        """
        samples = self._samples_array
        original_shape = tuple(int(size) for size in samples.shape)
        try:
            # Restore the shape only after any failed or interrupted write
            # finishes, so a late write cannot undo the restoration.
            with _settled_on_failure():
                with self._item_digest_invalidation(samples=True):
                    pass
                yield samples
        finally:
            # Restore the shape even when the caller raises. The stored sample
            # shape and aligned metadata describe the original length.
            current_shape = tuple(int(size) for size in samples.shape)
            if current_shape != original_shape:
                samples.resize(original_shape)
        if current_shape != original_shape:
            raise ValueError(
                "mutate_samples() cannot resize the sample array. Use "
                "set_samples() or append_samples()"
            )

    @contextmanager
    def _item_digest_invalidation(
        self, *, samples: bool = False, encoding_field: str | None = None
    ) -> Generator[None, None, None]:
        """Clear item digests and roll back any failure before publication.

        Args:
            samples: Whether arbitrary item sample values may change.
            encoding_field: Changed shared encoding field, if any. Items with a
                local override retain their digest.

        Yields:
            Control after hash invalidation so a shared encoding change can use
            the same rollback boundary.

        Raises:
            BaseException: If the protected operation fails. The original
                exception propagates after cleanup.
        """
        if not self.has_item_metadata:
            with self._mutation(metadata=True, samples=samples):
                yield
            return
        array = self._item_metadata_array
        with retained_backup_directory(Path(tempfile.gettempdir())) as backup:
            chunks_path = backup / "item-metadata.jsonl"
            attrs_path = backup / "parent-attributes.json"
            try:
                with chunks_path.open("w", encoding="ascii") as journal:
                    self._stage_item_digest_removal(
                        array, journal, encoding_field=encoding_field
                    )
                recording_attrs = self._raw_group.attrs.asdict()
                root_attrs = self._store._refresh_root().attrs.asdict()
                attrs_path.write_text(
                    json.dumps(
                        {self._raw_group.path: recording_attrs, "": root_attrs}
                    ),
                    encoding="ascii",
                )
            except BaseException:
                # No storage writes occurred during preflight.
                chunks_path.unlink(missing_ok=True)
                attrs_path.unlink(missing_ok=True)
                raise

            attempted = 0
            try:
                with (
                    _settled_on_failure(),
                    self._mutation(metadata=True, samples=samples),
                    chunks_path.open(encoding="ascii") as journal,
                ):
                    for line in journal:
                        start, _, replacement = json.loads(line)
                        attempted += 1
                        array[start : start + len(replacement)] = replacement
                    yield
            except BaseException:
                # Include the failed chunk. A backend can write it and then
                # report an error, or finish the write after an interrupt.
                with (
                    _settled_on_failure(),
                    chunks_path.open(encoding="ascii") as journal,
                ):
                    for _ in range(attempted):
                        start, original, _ = json.loads(next(journal))
                        array[start : start + len(original)] = original
                    recording = self._raw_group
                    root = self._store._refresh_root()
                    if recording.attrs.asdict() != recording_attrs:
                        recording.attrs.put(recording_attrs)
                    if root.attrs.asdict() != root_attrs:
                        root.attrs.put(root_attrs)
                chunks_path.unlink()
                attrs_path.unlink()
                raise

    def _stage_item_digest_removal(
        self, array: Array[Any], journal: TextIO, *, encoding_field: str | None
    ) -> None:
        """Validate every chunk and save originals and planned replacements.

        Args:
            array: Aligned per-item metadata array.
            journal: Local JSON Lines file for chunks that will change.
            encoding_field: Changed shared encoding field, if any.
        """
        for start, entries in self._item_metadata_chunks(array):
            original = [str(raw) for raw in entries]
            replacement = original.copy()
            for offset, raw in enumerate(original):
                entry = self._decode_item_metadata_entry(
                    raw, item_index=start + offset
                )
                global_info = cast(JSONObject, entry.get("global", {}))
                if SHA512_KEY in global_info and (
                    encoding_field is None or encoding_field not in global_info
                ):
                    del global_info[SHA512_KEY]
                    replacement[offset] = self._serialize_item_metadata_entry(
                        entry
                    )
            if original != replacement:
                json.dump((start, original, replacement), journal)
                journal.write("\n")

    @contextmanager
    def mutate_extensions(self) -> Generator[Group, None, None]:
        """Provide writable access to extension-owned structured data.

        Internal recording and store metadata hashes are invalidated before
        access is granted. Extension code remains responsible for preserving
        the schema of its own arrays and groups.

        Yields:
            Writable backing extensions group.
        """
        with self._mutation(metadata=True):
            yield self._extensions_group

    @contextmanager
    def mutate_index(
        self,
        index_name: str,
    ) -> Generator[Array[Any], None, None]:
        """Provide writable access to one recording-level index.

        The index is marked invalid before writable access is granted. A
        successful context exit validates its shape and alignment and marks it
        current again. If the body raises, the index remains invalid.

        This operation raises `KeyError` if no index array has this name.

        This operation raises `ValueError` if `index_name` is malformed or the
        mutated index is structurally invalid.

        Args:
            index_name: Recording-level index name.

        Yields:
            Writable backing Zarr index array.
        """
        index = _require_array(self._indexes_group, index_name, kind="Index")
        self._invalidate_integrity(metadata=True)
        mark_index_invalid(index)
        yield index
        # Reaching this line means the caller exited normally. Validation
        # removes the fail-safe invalid marker only after alignment is proven.
        self._validate_mutated_index(index_name, index)

    def calculate_sample_sha512(self) -> str:
        """Calculate the internal hash of the logical sample array.

        Slabs follow the growth axis, which is `item` for a batched recording
        and `time` otherwise, so each sample chunk is read once.

        Returns:
            Lowercase SHA-512 hexadecimal digest.
        """
        return calculate_array_sha512(
            self._samples_array, axis=self.axis_index(self._growth_axis)
        )

    @property
    def _growth_axis(self) -> str:
        """Runtime axis extended by appends.

        Returns:
            `item` for a batched recording, otherwise `time`.
        """
        return "item" if self.batched else "time"

    def calculate_metadata_sha512(self) -> str:
        """Calculate the internal hash of logical recording metadata.

        The sample array descriptor is included, but its values are covered by
        :meth:`calculate_sample_sha512` and omitted here.

        Returns:
            Lowercase SHA-512 hexadecimal digest.
        """
        # Sample values have a separate digest. Including them here would make
        # every sample mutation require two full-array hashes.
        return calculate_group_metadata_sha512(
            self._raw_group,
            exclude_array_values=frozenset({"samples"}),
        )

    def calculate_source_metadata_sha512(self) -> str:
        """Hash recording metadata while excluding recording indexes.

        Sample values have a separate hash. Selected input indexes must be
        hashed separately. Excluding indexes lets an output index retain its
        input binding without including itself in that binding. The global
        `core:sha512` field is also excluded. It is a digest of the sample
        values, so `update_sha512()` does not change this hash.

        Returns:
            Lowercase SHA-512 hexadecimal digest.
        """
        payload = group_metadata_payload(
            self._raw_group,
            exclude_array_values=frozenset({"samples"}),
            exclude_groups=frozenset({"indexes"}),
        )
        attrs = cast(dict[str, object], payload["attrs"])
        shared = attrs.get("global")
        if isinstance(shared, dict):
            attrs["global"] = {
                key: value
                for key, value in shared.items()
                if key != SHA512_KEY
            }
        return calculate_payload_sha512(payload, domain=METADATA_DOMAIN)

    def update_integrity(self) -> JSONObject:
        """Calculate and store current internal sample and metadata hashes.

        Returns:
            Updated integrity metadata object.

        Raises:
            ValueError: If a recording index prevents the integrity update.
        """
        invalid_index = self._invalid_index_reason()
        if invalid_index is not None:
            raise ValueError(
                f"Cannot update recording integrity: {invalid_index}"
            )
        sample_hash = self.calculate_sample_sha512()
        self._set_integrity_hash(self._INTEGRITY_SAMPLE_FIELD, sample_hash)
        metadata_hash = self.calculate_metadata_sha512()
        self._set_integrity_hash(
            self._INTEGRITY_METADATA_FIELD,
            metadata_hash,
        )
        return self.integrity

    def verify_integrity(self) -> bool:
        """Verify both internal recording hashes.

        Returns:
            True only when both hashes are present and match current content.
        """
        return (
            integrity_is_supported(self.integrity)
            and self._invalid_index_reason() is None
            and self.sample_sha512 is not None
            and self.metadata_sha512 is not None
            and self.sample_sha512 == self.calculate_sample_sha512()
            and self.metadata_sha512 == self.calculate_metadata_sha512()
        )

    @property
    def sha512(self) -> str | None:
        """Whole-recording standard SigMF dataset digest.

        Returns:
            Declared ``core:sha512`` value, or ``None`` when absent or not a
            string.
        """
        value = self.global_metadata.get(SHA512_KEY)
        return value if isinstance(value, str) else None

    @property
    def has_item_metadata(self) -> bool:
        """Whether this batched recording has per-item metadata.

        Returns:
            True when the optional `item_metadata` array is present.
        """
        return "item_metadata" in self._raw_group.array_keys()

    @property
    def _item_metadata_array(self) -> Array[Any]:
        """Writable item metadata array used by managed mutation paths.

        Returns:
            Backing item metadata array.

        Raises:
            KeyError: If no per-item metadata array is present.
        """
        if not self.has_item_metadata:
            raise KeyError("item_metadata")
        return cast(Array[Any], self._raw_group["item_metadata"])

    @property
    def item_metadata_array(self) -> ReadOnlyArray:
        """Encoded per-item metadata array.

        This operation raises `KeyError` if no per-item metadata array is
        present.

        Returns:
            One-dimensional variable-length UTF-8 JSON string array.
        """
        return ReadOnlyArray(self._item_metadata_array)

    @contextmanager
    def mutate_item_metadata(self) -> Generator[Array[Any], None, None]:
        """Provide validated writable access to per-item metadata.

        The context is intended for value updates that do not resize the array.
        Use :meth:`set_item_metadata` or :meth:`append_samples` for length
        changes so the item axis stays aligned.

        This operation raises `KeyError` if the recording has no item metadata
        array.

        Yields:
            Writable backing item metadata array.

        Raises:
            ValueError: If the mutation changes the array shape, or the
                resulting entries or their projected SigMF metadata are
                invalid. Written values remain even when validation fails, and
                metadata hashes remain absent. After a shape change, the
                original shape is restored. Entries outside a shrunken extent
                are lost and become empty metadata objects.
        """
        array = self._item_metadata_array
        original_shape = tuple(int(size) for size in array.shape)
        try:
            # Restore the shape only after any failed or interrupted write
            # finishes, so a late write cannot undo the restoration.
            with _settled_on_failure(), self._mutation(metadata=True):
                yield array
        finally:
            # Restore the shape even when the caller raises. The item axis
            # length and aligned indexes describe the original length.
            current_shape = tuple(int(size) for size in array.shape)
            if current_shape != original_shape:
                array.resize(original_shape)
                kept = min(current_shape[0], original_shape[0])
                if kept < original_shape[0]:
                    # Zarr may delete chunks outside the shrunken extent, and
                    # the fill value is not JSON. Store empty bundles instead.
                    array[kept:] = np.full(
                        original_shape[0] - kept, "{}", dtype=object
                    )
        if current_shape != original_shape:
            raise ValueError(
                "mutate_item_metadata() cannot resize the item metadata "
                "array. Use set_item_metadata() or append_samples()"
            )
        shared = cast(JSONObject, self.metadata())
        sample_count = self.sample_count

        def check(item: int, entry: JSONObject) -> None:
            _check_projected_item_metadata(
                shared, item, entry, sample_count=sample_count
            )

        self._validate_item_metadata_array(on_entry=check)

    @property
    def global_metadata(self) -> JSONObject:
        """SigMF-like global metadata object for the recording.

        Returns:
            Recording global metadata.
        """
        return cast(JSONObject, self._raw_group.attrs.get("global", {}))

    def get_global_field(
        self, key: str, default: JSONValue | None = None
    ) -> JSONValue | None:
        """Return one field from the recording's global metadata.

        Args:
            key: Metadata field key.
            default: Value returned when the key is absent.

        Returns:
            Metadata field value or `default`.
        """
        return self.global_metadata.get(key, default)

    def set_global_field(self, key: str, value: object) -> None:
        """Set one field in the recording's global metadata.

        Storage fields in the `sigmf-zarr` namespace describe the sample array
        layout. The recording maintains them, so callers cannot set them here.
        Changes to `core:extensions` retain the canonical SigMF-Zarr
        declaration.

        Args:
            key: Metadata field key.
            value: JSON-compatible value to store.

        Raises:
            ValueError: If the key is empty, contains a lone surrogate, or
                names a managed `sigmf-zarr` storage field, the value is not
                finite JSON, or the field violates the SigMF schema that
                `validate_store()` applies.
        """
        # Untyped callers can pass any value.
        if not isinstance(key, str) or not key:  # type: ignore[redundant-expr]
            raise ValueError("Global metadata keys must be non-empty strings")
        # Opening the recording rejects a key with no UTF-8 encoding, so the
        # key needs the same check as the value.
        json_value(key, name="global metadata key")
        if key.startswith(f"{self.ZARR_EXTENSION_NAMESPACE}:"):
            raise ValueError(
                f"Global metadata field {key!r} is managed by the recording "
                "and cannot be set directly"
            )
        if key == "core:extensions":
            normalized_value = cast(
                JSONValue, type(self)._normalize_extension_declarations(value)
            )
        else:
            normalized_value = json_value(
                value, name=f"global metadata {key!r}"
            )
        _check_sigmf_schema(
            {key: normalized_value}, [], name=f"global metadata {key!r}"
        )
        if key == SHA512_KEY:
            _check_sha512_digest(normalized_value)
        if key == "core:offset":
            self._check_offset_change(normalized_value)
        metadata = dict(self.global_metadata)
        encoding_field = key in self._SHA512_ENCODING_FIELDS
        mutation = (
            self._item_digest_invalidation(encoding_field=key)
            if encoding_field and metadata.get(key) != normalized_value
            else self._mutation(metadata=True)
        )
        with mutation:
            if encoding_field:
                metadata.pop(SHA512_KEY, None)
            metadata[key] = normalized_value
            self._raw_group.attrs["global"] = metadata

    def _check_offset_change(self, offset: JSONValue) -> None:
        """Check the stored spans against a new `core:offset`.

        For batched recordings, check the schema and spans of each projected
        item. For unbatched recordings, check the stored spans.

        Args:
            offset: Proposed `core:offset`.

        Raises:
            ValueError: If the stored captures or annotations no longer lie
                within the samples at the new offset.
        """
        metadata = {**self.global_metadata, "core:offset": offset}
        try:
            if self.batched:
                _validate_batched_shared_spans(metadata, self.captures)
                shared = cast(JSONObject, self.metadata())
                shared["global"] = metadata
                self._check_stored_item_projections(shared, start=0)
            else:
                _validate_sample_metadata(
                    metadata,
                    self.captures,
                    self.annotations,
                    sample_count=self.sample_count,
                )
        except ValueError as exc:
            raise ValueError(
                f"Invalid global metadata 'core:offset': {exc}"
            ) from exc

    def _check_stored_item_projections(
        self, shared: JSONObject, *, start: int
    ) -> None:
        """Check affected existing items against proposed shared metadata.

        This operation raises `ValueError` if an affected item fails projected
        validation.

        Args:
            shared: Proposed recording metadata.
            start: First affected item position.
        """
        sample_count = self.sample_count
        if not self.has_item_metadata:
            _check_shared_item_metadata(
                shared, start=start, stop=len(self), sample_count=sample_count
            )
            return

        def check(item: int, entry: JSONObject) -> None:
            _check_projected_item_metadata(
                shared, item, entry, sample_count=sample_count
            )

        self._validate_item_metadata_entries(start_item=start, on_entry=check)

    def clear_sha512(self) -> None:
        """Remove ``core:sha512`` after unmanaged sample data changes."""
        metadata = dict(self.global_metadata)
        if metadata.pop(SHA512_KEY, None) is not None:
            self._invalidate_integrity(metadata=True)
            self._raw_group.attrs["global"] = metadata

    def calculate_sha512(self) -> str:
        """Calculate SHA-512 over the standard SigMF dataset byte stream.

        This operation raises `ValueError` if the recording cannot be encoded
        as standard SigMF.

        Returns:
            Lowercase SHA-512 hexadecimal digest.
        """
        from sigmf_zarr.sigmf import calculate_sha512

        return calculate_sha512(self)

    def update_sha512(self) -> str:
        """Calculate and store ``core:sha512`` for the current samples.

        This operation raises `ValueError` if the recording cannot be encoded
        as standard SigMF.

        Returns:
            Stored lowercase SHA-512 hexadecimal digest.
        """
        value = self.calculate_sha512()
        self.set_global_field(SHA512_KEY, value)
        return value

    def verify_sha512(self) -> bool:
        """Verify the current samples against declared ``core:sha512``.

        This operation raises `ValueError` if the recording cannot be encoded
        as standard SigMF.

        Returns:
            True only when a valid declared digest is present and matches.
        """
        from sigmf_zarr.sigmf import verify_sha512

        return verify_sha512(self)

    @property
    def captures(self) -> list[JSONObject]:
        """SigMF-like captures array for the recording.

        Returns:
            Capture metadata list.
        """
        return cast(
            list[JSONObject], self._raw_group.attrs.get("captures", [])
        )

    @property
    def annotations(self) -> list[JSONObject]:
        """SigMF-like annotations array for the recording.

        Returns:
            Annotation metadata list.
        """
        return cast(
            list[JSONObject], self._raw_group.attrs.get("annotations", [])
        )

    def metadata(self) -> dict[str, Any]:
        """Return all recording attributes as a plain dictionary.

        Returns:
            Recording attributes copied into a dictionary.
        """
        return dict(self._raw_group.attrs)

    @classmethod
    def _normalize_item_metadata_entry(
        cls,
        value: JSONObject | None,
        *,
        name: str,
    ) -> JSONObject:
        """Validate and copy one per-item metadata bundle.

        Args:
            value: Metadata bundle or `None` for no item-specific metadata.
            name: Human-readable value name for errors.

        Returns:
            Normalized metadata bundle.

        Raises:
            ValueError: If the bundle has unknown keys, malformed SigMF
                sections, storage-level overrides, a `core:offset` or capture
                `core:sample_start` that is not an integer from 0 to 2**63 - 1,
                or non-JSON values.
        """
        if value is None:
            return {}
        entry = json_object(value, name=name)
        allowed_keys = {"global", "captures", "annotations"}
        unknown_keys = set(entry) - allowed_keys
        if unknown_keys:
            raise ValueError(
                f"{name} has unsupported keys {sorted(unknown_keys)!r}"
            )
        _check_reserved_signal_fields(
            entry,
            namespace=cls.ZARR_EXTENSION_NAMESPACE,
            name=name,
        )

        normalized: JSONObject = {}
        if "global" in entry:
            item_global = json_object(
                entry["global"],
                name=f"{name} global metadata",
            )
            forbidden = [
                key
                for key in item_global
                if key == "core:extensions"
                or key.startswith(f"{cls.ZARR_EXTENSION_NAMESPACE}:")
            ]
            if forbidden:
                raise ValueError(
                    f"{name} global metadata cannot override storage "
                    f"fields {sorted(forbidden)!r}"
                )
            _check_sample_index(
                item_global.get("core:offset", 0),
                name=f"{name} global metadata core:offset",
            )
            if SHA512_KEY in item_global:
                _check_sha512_digest(item_global[SHA512_KEY])
            normalized["global"] = dict(item_global)
        if "captures" in entry:
            captures = json_object_list(
                entry["captures"],
                name=f"{name} captures",
            )
            for index, capture in enumerate(captures):
                cls._validate_capture_start(
                    capture, name=f"{name} captures[{index}]"
                )
                _check_sample_index(
                    capture["core:sample_start"],
                    name=f"{name} captures[{index}] core:sample_start",
                )
            normalized["captures"] = cast(JSONValue, captures)
        if "annotations" in entry:
            normalized["annotations"] = cast(
                JSONValue,
                json_object_list(
                    entry["annotations"],
                    name=f"{name} annotations",
                ),
            )
        return normalized

    @staticmethod
    def _encode_item_metadata_entry(
        entry: JSONObject,
        *,
        shared: JSONObject,
        item_index: int,
        sample_count: int,
    ) -> str:
        """Check a normalized bundle against the proposed state and encode it.

        This operation raises `ValueError` if the projected metadata is
        invalid.

        Args:
            entry: Normalized metadata bundle.
            shared: Proposed shared recording metadata.
            item_index: Absolute position along the item axis.
            sample_count: Proposed time length of the item.

        Returns:
            Canonical compact JSON object string.
        """
        _check_projected_item_metadata(
            shared, item_index, entry, sample_count=sample_count
        )
        return SigMFRecording._serialize_item_metadata_entry(entry)

    @staticmethod
    def _serialize_item_metadata_entry(entry: JSONObject) -> str:
        """Encode a normalized item bundle in canonical storage form.

        Args:
            entry: Normalized metadata bundle.

        Returns:
            Compact JSON object string with sorted keys.
        """
        return json.dumps(
            entry,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    def _encode_item_metadata(
        self, values: Sequence[JSONObject | None], *, start: int
    ) -> list[str]:
        """Encode bundles for a contiguous range of existing items.

        This operation raises `ValueError` if a bundle or its projected
        metadata is invalid.

        Args:
            values: Item metadata bundles.
            start: First item position.

        Returns:
            Compact JSON object strings in item order.
        """
        shared = cast(JSONObject, self.metadata())
        sample_count = self.sample_count
        return [
            self._encode_item_metadata_entry(
                self._normalize_item_metadata_entry(
                    value, name=f"item_metadata[{item}]"
                ),
                shared=shared,
                item_index=item,
                sample_count=sample_count,
            )
            for item, value in enumerate(values, start=start)
        ]

    @classmethod
    def _decode_item_metadata_entry(
        cls,
        raw: object,
        *,
        item_index: int,
    ) -> JSONObject:
        """Decode and validate one stored per-item metadata bundle.

        Args:
            raw: Encoded JSON value read from the Zarr array.
            item_index: Item-axis index used in validation errors.

        Returns:
            Validated item metadata bundle.

        Raises:
            ValueError: If the stored value is not a valid metadata bundle.
        """
        name = f"stored item_metadata[{item_index}]"
        try:
            decoded = json.loads(str(raw))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name} is not valid JSON") from exc
        except RecursionError as exc:
            raise ValueError(f"{name} is nested too deeply") from exc
        return cls._normalize_item_metadata_entry(
            json_object(decoded, name=name),
            name=name,
        )

    def _create_item_metadata_array(
        self,
        encoded: npt.NDArray[np.object_],
        *,
        overwrite: bool,
    ) -> Array[Any]:
        """Create the checksummed per-item metadata array.

        This operation raises `ValueError` if the array already exists and
        overwrite is false.

        Args:
            encoded: Canonical JSON strings in item order.
            overwrite: Whether an existing array may be replaced.

        Returns:
            Writable backing item metadata array.
        """
        _check_array_target(
            self._raw_group, "item_metadata", kind="Array", overwrite=overwrite
        )
        with replacement_transaction(
            self._raw_group,
            "item_metadata",
            overwrite=overwrite,
            parents=(self._store._refresh_root(), self._raw_group),
        ):
            self._invalidate_integrity(metadata=True)
            group = self._raw_group
            if "item_metadata" in group:
                del group["item_metadata"]

            # Appends grow this array, so its chunk length must not follow the
            # first write. Matching the sample objects along the item axis
            # keeps one-item appends from writing one object per item.
            samples = self._samples_array
            sample_items = int((samples.shards or samples.chunks)[0])
            chunks = self._store.default_index_chunks(
                max(len(encoded), sample_items)
            )
            # Both formats store UTF-8 JSON strings through different
            # serializer and codec APIs.
            if self._store.zarr_format == 2:
                array = group.create_array(
                    "item_metadata",
                    shape=encoded.shape,
                    dtype=cast(Any, VariableLengthUTF8()),
                    chunks=chunks,
                    compressor=NumcodecsZstd(),
                    filters=[NumcodecsVLenUTF8(), NumcodecsCRC32C()],
                )
            else:
                array = group.create_array(
                    "item_metadata",
                    shape=encoded.shape,
                    dtype=cast(Any, VariableLengthUTF8()),
                    chunks=chunks,
                    serializer=VLenUTF8Codec(),
                    compressors=(ZstdCodec(), Crc32cCodec()),
                )
            array[:] = encoded
            return array

    def set_item_metadata(
        self,
        values: Sequence[JSONObject | None],
        *,
        overwrite: bool = False,
    ) -> ReadOnlyArray:
        """Create or replace metadata bundles aligned with the item axis.

        Args:
            values: One metadata bundle per batch item. `None` represents no
                item-specific overrides.
            overwrite: Whether to replace an existing metadata array.

        Returns:
            Encoded `item_metadata` Zarr array.

        Raises:
            ValueError: If the recording is unbatched, the value count does not
                match the item count, or a bundle is invalid.
        """
        if not self.batched:
            raise ValueError(
                "item_metadata is only supported for batched recordings"
            )
        if len(values) != len(self):
            raise ValueError(
                f"Expected metadata for {len(self)} items, got {len(values)}"
            )
        encoded = np.asarray(
            self._encode_item_metadata(values, start=0),
            dtype=object,
        )
        array = self._create_item_metadata_array(
            encoded,
            overwrite=overwrite,
        )
        return ReadOnlyArray(array)

    def set_item_metadata_entry(
        self,
        item_index: int | np.integer[Any],
        value: JSONObject | None,
    ) -> None:
        """Set one validated per-item metadata bundle.

        An absent metadata array is created with empty bundles for every other
        item.

        This operation raises `IndexError` if the item index is out of range.

        This operation raises `TypeError` if the item index is not an integer
        or is Boolean.

        Args:
            item_index: Item-axis index. Negative indexes and NumPy integers
                are supported.
            value: Metadata bundle or `None` for an empty bundle.

        Raises:
            ValueError: If the recording is unbatched or the bundle is invalid.
        """
        if not self.batched:
            raise ValueError(
                "item_metadata is only supported for batched recordings"
            )
        normalized_index = self._item_position(item_index)
        (encoded,) = self._encode_item_metadata(
            (value,), start=normalized_index
        )
        if not self.has_item_metadata:
            entries = np.full(len(self), "{}", dtype=object)
            entries[normalized_index] = encoded
            self._create_item_metadata_array(entries, overwrite=False)
            return
        self._invalidate_integrity(metadata=True)
        self._item_metadata_array[normalized_index] = encoded

    def set_item_metadata_slice(
        self,
        selection: slice,
        values: Sequence[JSONObject | None],
    ) -> None:
        """Set a contiguous slice of validated item metadata bundles.

        An absent metadata array is created with empty bundles outside the
        selected range.

        Args:
            selection: Contiguous item-axis slice with step 1.
            values: One metadata bundle for each selected item.

        Raises:
            TypeError: If the selection is not a slice or has non-integer
                bounds.
            ValueError: If the recording is unbatched, the slice is not
                contiguous, the value count is wrong, or a bundle is invalid.
        """
        if not self.batched:
            raise ValueError(
                "item_metadata is only supported for batched recordings"
            )
        # Untyped callers can pass any value.
        if not isinstance(selection, slice):
            raise TypeError("Item metadata selection must be a slice")
        start, stop, step = selection.indices(len(self))
        if step != 1:
            raise ValueError("item metadata slices must use a step of 1")
        count = len(range(start, stop))
        if len(values) != count:
            raise ValueError(
                f"Expected metadata for {count} selected items, "
                f"got {len(values)}"
            )
        encoded = np.asarray(
            self._encode_item_metadata(values, start=start), dtype=object
        )
        if not len(encoded):
            return
        normalized_selection = slice(start, stop)
        if not self.has_item_metadata:
            entries = np.full(len(self), "{}", dtype=object)
            entries[normalized_selection] = encoded
            self._create_item_metadata_array(entries, overwrite=False)
            return
        self._invalidate_integrity(metadata=True)
        self._item_metadata_array[normalized_selection] = encoded

    def clear_item_metadata(self) -> None:
        """Remove optional per-item metadata from this recording.

        This operation raises `ValueError` if the remaining shared metadata
        projects to invalid SigMF metadata for any item.
        """
        present = self.has_item_metadata
        if present:
            _check_shared_item_metadata(
                self.metadata(),
                start=0,
                stop=len(self),
                sample_count=self.sample_count,
            )
        self._invalidate_integrity(metadata=True)
        if present:
            del self._raw_group["item_metadata"]

    def _item_position(self, item_index: object) -> int:
        """Check and normalize one item-axis position before any access.

        Args:
            item_index: Requested position. Negative positions count from the
                end.

        Returns:
            Nonnegative item position.

        Raises:
            TypeError: If the position is not an integer or is Boolean.
            IndexError: If the position is out of range.
        """
        # A Boolean is an integer in Python, but it would silently select item
        # 0 or 1.
        if not is_integer_scalar(item_index):
            raise TypeError("Item positions must be non-Boolean integers")
        length = len(self)
        if not -length <= item_index < length:
            raise IndexError(item_index)
        return int(item_index) % length

    def get_item_metadata(
        self, item_index: int | np.integer[Any]
    ) -> JSONObject:
        """Return one item-specific metadata bundle.

        This operation raises `IndexError` if the item index is out of range.

        This operation raises `TypeError` if the item index is not an integer
        or is Boolean.

        This operation raises `ValueError` if stored item metadata is
        malformed.

        Args:
            item_index: Item-axis index. Negative indexes and NumPy integers
                are supported.

        Returns:
            Decoded item-specific metadata. Returns an empty object when no
            `item_metadata` array exists.
        """
        normalized_index = self._item_position(item_index)
        if not self.has_item_metadata:
            return {}
        return type(self)._decode_item_metadata_entry(
            self._item_metadata_array[normalized_index],
            item_index=normalized_index,
        )

    def signal(self, item_index: int | None = None) -> SignalView:
        """Resolve one signal's layout, captures, and bounded sample access.

        This operation raises `ValueError` if the selection or metadata
        coordinates are invalid.

        Args:
            item_index: Nonnegative item for a batch, otherwise None.

        Returns:
            Signal view with detached metadata in absolute sample coordinates.
        """
        from sigmf_zarr.signals import SignalView

        return SignalView(self, item_index)

    def resolved_item_metadata(self, item_index: int) -> JSONObject:
        """Resolve shared recording metadata for one batch item.

        Item `global` fields shallowly override shared global fields. Item
        captures and annotations are appended to their shared counterparts.

        Args:
            item_index: Item-axis index.

        Returns:
            Object containing resolved `global`, `captures`, and `annotations`.
        """
        return self.resolved_item_metadata_batch([item_index])[0]

    def resolved_item_metadata_batch(
        self, item_indices: Sequence[int]
    ) -> list[JSONObject]:
        """Resolve selected item JSON with one batched array selection.

        This operation raises `IndexError` if a position is out of range.

        This operation raises `TypeError` if a position is not an integer or is
        Boolean.

        Args:
            item_indices: Original item positions. Order and duplicates are
                preserved. Negative positions count from the end.

        Returns:
            Independent resolved metadata objects. Shared global fields are
            shallowly overridden by item fields. Captures and annotations are
            appended. Indexes are not consulted. Memory scales with the
            requested entries, so callers should use bounded batches.

        Raises:
            ValueError: If selected item JSON is malformed or nested too
                deeply.
        """
        positions = [self._item_position(item) for item in item_indices]
        if not positions:
            return []
        result: list[JSONObject] = []
        for item, metadata in self._resolved_item_metadata_views(positions):
            # Views share nested objects. Detach each result so editing one
            # item cannot alter another, including duplicates. Shared
            # attributes are checked on open, but another handle can replace
            # them afterward.
            try:
                result.append(deepcopy(metadata))
            except RecursionError as exc:
                raise ValueError(
                    f"Resolved metadata for item {item} is nested too deeply"
                ) from exc
        return result

    def _resolved_item_metadata_views(
        self, positions: Sequence[int]
    ) -> Generator[tuple[int, JSONObject], None, None]:
        """Resolve item JSON lazily without copying shared metadata.

        This operation raises `ValueError` if selected item JSON is malformed
        or nested too deeply.

        Args:
            positions: Nonnegative item positions within the item axis.

        Yields:
            Each position and its resolved metadata. Results share nested
            objects with each other and with the stored shared metadata, so
            callers must not modify them. Only one item's JSON is decoded at a
            time.
        """
        # One orthogonal read preserves requested order and repeats without a
        # backend round trip per item. Missing local metadata acts as an empty
        # override, so shared metadata still resolves for every selected item.
        encoded = (
            _read_index_selection(self.item_metadata_array, positions)
            if self.has_item_metadata
            else ["{}"] * len(positions)
        )
        shared = self.metadata()
        for item, raw in zip(positions, encoded, strict=True):
            entry = type(self)._decode_item_metadata_entry(
                raw, item_index=item
            )
            yield item, _resolve_item_entry(shared, entry)

    def channel_metadata(
        self, channel_index: int | np.integer[Any]
    ) -> JSONObject:
        """Return metadata for one explicit sample channel.

        This operation raises `TypeError` if the channel index is Boolean or
        not an integer.

        This operation raises `ValueError` if the recording has no explicit
        channel axis.

        This operation raises `IndexError` if the channel index is out of
        range.

        Args:
            channel_index: Zero-based channel index. NumPy integers are
                accepted.

        Returns:
            Channel metadata object.
        """
        channel = self._channel_group(channel_index)
        return cast(JSONObject, dict(channel.attrs))

    def _channel_group(self, channel_index: int | np.integer[Any]) -> Group:
        """Return the group of one explicit sample channel.

        Args:
            channel_index: Zero-based channel index. NumPy integers are
                accepted.

        Returns:
            Backing channel group.

        Raises:
            TypeError: If the channel index is Boolean or not an integer.
            ValueError: If the recording has no explicit channel axis.
            IndexError: If the channel index is out of range.
        """
        # Untyped callers can pass any value. A Boolean or float would
        # otherwise name a group such as "True" or "1.0".
        if not is_integer_scalar(channel_index):
            raise TypeError(
                "Channel index must be an integer, got "
                f"{type(channel_index).__name__}"
            )
        position = int(channel_index)
        if "channel" not in self.sample_axes:
            raise ValueError(
                f"Recording {self.name!r} has no explicit channel axis"
            )
        if position < 0 or position >= self.num_channels:
            raise IndexError(channel_index)
        return cast(Group, self._channels_group[str(position)])

    def set_channel_metadata(
        self,
        channel_index: int | np.integer[Any],
        metadata: JSONObject,
    ) -> None:
        """Replace metadata for one explicit sample channel.

        This operation raises `TypeError` if the channel index is Boolean or
        not an integer.

        This operation raises `ValueError` if the recording has no channel axis
        or metadata is not JSON serializable.

        This operation raises `IndexError` if the channel index is out of
        range.

        Args:
            channel_index: Zero-based channel index.
            metadata: JSON-compatible channel metadata object.
        """
        channel = self._channel_group(channel_index)
        copied = json_object(
            dict(metadata),
            name=f"channel {channel_index} metadata",
        )
        self._invalidate_integrity(metadata=True)
        # One write replaces every attribute, so a failure cannot leave the
        # channel with only some of its old or new attributes.
        channel.attrs.put(cast(dict[str, Any], copied))

    def _shared_capture(
        self,
        capture: JSONObject | None,
        *,
        sample_start: int,
    ) -> JSONObject | None:
        """Prepare an appended shared capture before storage changes.

        The capture must pass the checks that `validate_store()` applies to
        recording captures, so an append cannot store a capture that validation
        rejects.

        Args:
            capture: Optional capture metadata to append.
            sample_start: Default `core:sample_start` value.

        Returns:
            Detached capture with an explicit start, or `None` without a
            capture.

        Raises:
            ValueError: If the start is not a nonnegative integer, precedes the
                start of the last stored capture, or the capture violates the
                SigMF schema.
        """
        if capture is None:
            return None
        entry = dict(capture)
        entry.setdefault("core:sample_start", sample_start)
        self._validate_capture_start(entry, name="capture")
        start = cast(int, entry["core:sample_start"])
        captures = self.captures
        if captures:
            previous = captures[-1].get("core:sample_start")
            # A malformed stored start is reported by validation, not here.
            if type(previous) is int and start < previous:
                raise ValueError(
                    f"capture core:sample_start {start} precedes the last "
                    f"stored capture start {previous}"
                )
        _check_sigmf_schema({}, [entry], name="capture")
        return entry

    def _append_capture(self, capture: JSONObject | None) -> None:
        """Append one optional capture prepared by `_shared_capture()`.

        Args:
            capture: Optional prepared capture metadata to append.
        """
        if capture is None:
            return
        self._invalidate_integrity(metadata=True)
        self._raw_group.attrs["captures"] = [*self.captures, capture]

    @staticmethod
    def _validate_capture_start(entry: JSONObject, *, name: str) -> None:
        """Require a nonnegative integer capture start.

        Args:
            entry: Capture record to check.
            name: Capture name for validation errors.

        Raises:
            ValueError: If `core:sample_start` is missing, negative, Boolean,
                or not an integer.
        """
        start = entry.get("core:sample_start")
        if type(start) is not int or start < 0:
            raise ValueError(
                f"{name} must have a nonnegative integer core:sample_start"
            )

    @classmethod
    def _normalize_append_captures(
        cls,
        captures: Sequence[JSONObject],
        *,
        offset: JSONValue,
        name: str,
    ) -> list[JSONValue]:
        """Validate one item's captures and default its initial sample start.

        Args:
            captures: Capture records for one appended item.
            offset: Resolved `core:offset` for the item, or zero.
            name: Capture-list name for validation errors.

        Returns:
            Detached capture records with explicit time-sample starts.

        Raises:
            ValueError: If captures are malformed or a sample start is missing,
                negative, or not an integer.
        """
        # Untyped callers can pass any value.
        if not isinstance(  # type: ignore[redundant-expr]
            captures, Sequence
        ) or isinstance(captures, str | bytes):  # type: ignore[unreachable]
            raise ValueError(f"Expected {name} to be a sequence of captures")
        entries = json_object_list(list(captures), name=name)
        result: list[JSONValue] = []
        for index, entry in enumerate(entries):
            if index == 0:
                entry.setdefault("core:sample_start", offset)
            cls._validate_capture_start(entry, name=f"{name}[{index}]")
            result.append(entry)
        return result

    def _encode_append_metadata(
        self,
        start: int,
        stop: int,
        *,
        shared: JSONObject,
        item_metadata: Sequence[JSONObject | None] | None,
        item_captures: Sequence[Sequence[JSONObject] | None] | None,
    ) -> list[str] | None:
        """Prepare aligned item metadata before an append changes storage.

        Args:
            start: First appended item position.
            stop: Exclusive end of the appended items.
            shared: Proposed shared recording metadata.
            item_metadata: Optional metadata bundles for the appended items.
            item_captures: Optional capture lists for the appended items.

        Returns:
            Encoded bundles, or `None` when neither argument is supplied.

        Raises:
            ValueError: If counts differ, metadata is invalid, or both
                arguments supply captures for the same item.
        """
        # Untyped callers can pass any value.
        if item_captures is not None and (
            not isinstance(  # type: ignore[redundant-expr]
                item_captures, Sequence
            )
            or isinstance(item_captures, str | bytes)  # type: ignore[unreachable]
        ):
            raise ValueError("Expected item_captures to be a sequence")
        count = stop - start
        for name, values in (
            ("metadata", item_metadata),
            ("captures", item_captures),
        ):
            if values is not None and len(values) != count:
                raise ValueError(
                    f"Expected {name} for {count} appended items, "
                    f"got {len(values)}"
                )
        sample_count = self.sample_count
        if item_metadata is None and item_captures is None:
            _check_shared_item_metadata(
                shared, start=start, stop=stop, sample_count=sample_count
            )
            return None

        shared_global = cast(JSONObject, shared["global"])
        shared_offset = shared_global.get("core:offset", 0)
        encoded = []
        for index, item in enumerate(range(start, stop)):
            entry = self._normalize_item_metadata_entry(
                None if item_metadata is None else item_metadata[index],
                name=f"item_metadata[{item}]",
            )
            captures = None if item_captures is None else item_captures[index]
            if captures is not None:
                if "captures" in entry:
                    raise ValueError(
                        f"Captures supplied in both item_captures[{index}] "
                        f"and item_metadata[{index}]"
                    )
                item_global = cast(JSONObject, entry.get("global", {}))
                entry["captures"] = self._normalize_append_captures(
                    captures,
                    offset=item_global.get("core:offset", shared_offset),
                    name=f"item_captures[{index}]",
                )
                entry = self._normalize_item_metadata_entry(
                    entry, name=f"item_metadata[{item}]"
                )
            encoded.append(
                self._encode_item_metadata_entry(
                    entry,
                    shared=shared,
                    item_index=item,
                    sample_count=sample_count,
                )
            )
        return encoded

    @contextmanager
    def _length_change_rollback(
        self, *, values_replaced: bool = False
    ) -> Generator[None, None, None]:
        """Restore consistent lengths and attributes if a resize fails.

        Appends and `set_samples()` resize the sample array, resize item
        metadata, and update attributes in separate writes. An exception
        between them would leave lengths that disagree and an unopenable
        recording. On failure, arrays return to their original lengths, and
        index markers and recording and store attributes are restored. Process
        crashes are not covered.

        Args:
            values_replaced: Whether the operation may overwrite existing
                sample values. If so, rollback keeps the sample hashes and
                `core:sha512` absent, because restored lengths do not restore
                overwritten values.

        Yields:
            Control to the resizing operation.

        Raises:
            BaseException: If the protected operation fails. The original
                exception propagates after cleanup.
        """
        samples = self._samples_array
        sample_shape = tuple(int(size) for size in samples.shape)
        item_length = (
            int(self._item_metadata_array.shape[0])
            if self.has_item_metadata
            else None
        )
        recording_attrs = self._raw_group.attrs.asdict()
        root_attrs = self._store._refresh_root().attrs.asdict()
        index_attrs = {
            name: index.attrs.asdict()
            for name, index in members(self._indexes_group, max_depth=None)
            if isinstance(index, Array)
        }
        try:
            # Zarr can still be writing resized metadata or chunks after a
            # failure or interrupt. Restore only after those writes finish,
            # so a late write cannot undo the restoration.
            with _settled_on_failure():
                yield
        except BaseException:
            # Truncation discards only appended positions. Earlier values are
            # unchanged unless the operation replaced them.
            self._samples_array.resize(sample_shape)
            if item_length is not None:
                self._item_metadata_array.resize((item_length,))
            elif self.has_item_metadata:
                del self._raw_group["item_metadata"]
            for name, attrs in index_attrs.items():
                self._indexes_group[name].attrs.put(attrs)
            if values_replaced:
                recording_attrs.pop(INTEGRITY_ATTR, None)
                global_metadata = dict(
                    cast(JSONObject, recording_attrs.get("global", {}))
                )
                global_metadata.pop(SHA512_KEY, None)
                recording_attrs["global"] = global_metadata
                root_attrs.pop(INTEGRITY_ATTR, None)
            self._raw_group.attrs.put(recording_attrs)
            self._store._refresh_root().attrs.put(root_attrs)
            raise

    def _append_batched_samples(
        self,
        sample_array: npt.NDArray[Any],
        *,
        capture: JSONObject | None,
        item_metadata: Sequence[JSONObject | None] | None,
        item_captures: Sequence[Sequence[JSONObject] | None] | None,
    ) -> None:
        """Append one batch of samples to a batched recording.

        Args:
            sample_array: Batch of samples with shape `(N, *sample_shape)`.
            capture: Optional capture metadata for the appended batch.
            item_metadata: Optional metadata bundle for each appended item.
            item_captures: Optional capture list for each appended item.

        Raises:
            ValueError: If rank differs from the sample array rank, the
                per-item sample shape does not match, or `capture` is supplied
                with zero items.
        """
        if sample_array.ndim != self.samples.ndim:
            raise ValueError(
                f"Expected samples with ndim {self.samples.ndim}, got "
                f"{sample_array.ndim}"
            )
        tail_shape = tuple(int(dim) for dim in sample_array.shape[1:])
        if tail_shape != self.sample_shape:
            raise ValueError(
                f"Expected sample shape {self.sample_shape}, got {tail_shape}"
            )

        append_count = int(sample_array.shape[0])
        if append_count == 0 and capture is not None:
            raise ValueError(
                "A capture must describe at least one item, but the "
                "append has no items"
            )
        start = len(self)
        stop = start + append_count
        shared = cast(JSONObject, self.metadata())
        shared_capture = self._shared_capture(capture, sample_start=start)
        if shared_capture is not None:
            shared["captures"] = [*self.captures, shared_capture]
            capture_start = cast(int, shared_capture["core:sample_start"])
            if capture_start < start:
                self._check_stored_item_projections(
                    shared, start=capture_start
                )
        encoded_item_metadata = self._encode_append_metadata(
            start,
            stop,
            shared=shared,
            item_metadata=item_metadata,
            item_captures=item_captures,
        )
        if append_count == 0:
            # Nothing changes, so every hash remains current.
            return

        sample_shape = self.sample_shape
        with self._length_change_rollback():
            # Existing item indexes no longer align after the axis grows.
            self._invalidate_axis_indexes("item")
            with self._mutation(metadata=True, samples=True):
                samples = self._samples_array
                samples.resize((stop, *sample_shape))
                samples[start:stop] = sample_array

            if self.has_item_metadata:
                values = encoded_item_metadata or ["{}"] * append_count
                self._item_metadata_array.resize((stop,))
                self._item_metadata_array[start:stop] = np.asarray(
                    values,
                    dtype=object,
                )
            elif encoded_item_metadata is not None:
                self._create_item_metadata_array(
                    np.asarray(
                        ["{}"] * start + encoded_item_metadata, dtype=object
                    ),
                    overwrite=False,
                )
            self._append_capture(shared_capture)

    def _reject_stale_capture_count(
        self,
        operation: str,
        *,
        capture: JSONObject | None = None,
        remedy: str = "",
    ) -> None:
        """Reject a length change that would stale the last capture count.

        Args:
            operation: Operation name that starts the error message.
            capture: Capture that the operation appends, which describes the
                new samples and so keeps the count current.
            remedy: Sentence appended to the error message, naming what the
                caller can do instead.

        Raises:
            ValueError: If `capture` is `None` and the last capture has an
                explicit `core:sample_count`, because the count would no longer
                end at the last sample.
        """
        captures = self.captures
        if (
            capture is None
            and captures
            and "core:sample_count" in captures[-1]
        ):
            raise ValueError(
                f"{operation} would leave the last capture's "
                f"core:sample_count short of the last sample.{remedy}"
            )

    def _append_unbatched_samples(
        self,
        sample_array: npt.NDArray[Any],
        *,
        capture: JSONObject | None,
    ) -> None:
        """Append samples along the explicit time axis.

        Args:
            sample_array: Samples to append along the `time` axis.
            capture: Optional capture metadata for the appended time segment.

        Raises:
            ValueError: If rank differs from the sample array rank, any
                non-time axis changes size, `capture` is supplied with zero
                samples, or the last stored capture has an explicit
                `core:sample_count` and `capture` is `None`.
        """
        if sample_array.ndim != self.samples.ndim:
            raise ValueError(
                f"Expected samples with ndim {self.samples.ndim}, got "
                f"{sample_array.ndim}"
            )

        for axis_name in self.sample_axes:
            if axis_name == "time":
                continue
            axis = self.axis_index(axis_name)
            if sample_array.shape[axis] != self.samples.shape[axis]:
                raise ValueError(
                    f"Expected {axis_name!r} axis length "
                    f"{self.samples.shape[axis]}, got "
                    f"{sample_array.shape[axis]}"
                )

        time_axis = self.axis_index("time")
        start = self.sample_count
        capture_start = start
        if capture is not None and "core:sample_start" not in capture:
            offset = self.global_metadata.get("core:offset", 0)
            if type(offset) is not int or offset < 0:
                raise ValueError("core:offset must be a nonnegative integer")
            capture_start += offset
        stop = start + int(sample_array.shape[time_axis])
        if stop == start:
            if capture is not None:
                raise ValueError(
                    "A capture must describe at least one sample, but the "
                    "append has no samples"
                )
            # Nothing changes, so every hash remains current.
            return
        self._reject_stale_capture_count(
            "An append",
            capture=capture,
            remedy=" Pass capture= to describe the appended samples.",
        )
        shape = [int(dim) for dim in self._samples_array.shape]
        shape[time_axis] = stop
        shared_capture = self._shared_capture(
            capture, sample_start=capture_start
        )
        shared = cast(JSONObject, self.metadata())
        if shared_capture is not None:
            shared["captures"] = [*self.captures, shared_capture]
        _check_signal_metadata(
            shared, name="append metadata", sample_count=stop
        )
        with self._length_change_rollback():
            # A longer time axis invalidates every time-aligned index.
            self._invalidate_axis_indexes("time")
            with self._mutation(metadata=True, samples=True):
                samples = self._samples_array
                samples.resize(tuple(shape))

                key: list[slice] = [slice(None)] * samples.ndim
                key[time_axis] = slice(start, stop)
                samples[tuple(key)] = sample_array

            metadata = dict(self.global_metadata)
            metadata[f"{self.ZARR_EXTENSION_NAMESPACE}:sample-shape"] = [
                int(dim) for dim in shape
            ]
            self._raw_group.attrs["global"] = metadata
            self._append_capture(shared_capture)

    def append_samples(
        self,
        samples: npt.ArrayLike,
        *,
        capture: JSONObject | None = None,
        item_metadata: Sequence[JSONObject | None] | None = None,
        item_captures: Sequence[Sequence[JSONObject] | None] | None = None,
    ) -> None:
        """Append samples to a recording.

        Batched recordings append along the leading `item` axis. Unbatched
        recordings append along the explicit `time` axis. An append of zero
        items or samples validates its arguments and changes nothing. It must
        not supply `capture`, because a capture describes at least one sample.
        Before writing, batched appends check the projected metadata of all new
        items and any existing items affected by a new shared capture.
        Unbatched appends check metadata against the proposed time length.

        Args:
            samples: Samples to append.
            capture: Optional shared capture metadata. When provided,
                `core:sample_start` defaults to the old item index for batched
                recordings. For unbatched recordings, it defaults to
                `core:offset`, or zero when absent, plus the old time sample
                count.
            item_metadata: Optional metadata bundle for each appended item.
                Only valid for batched recordings.
            item_captures: One capture list or `None` per appended item. Only
                valid for batched recordings. Each list is stored in that
                item's metadata. The first capture defaults to the item's
                resolved `core:offset`, or zero. Later captures must provide
                `core:sample_start`. Starts are nonnegative integer time-sample
                coordinates within the item's source. Timestamps are never
                broadcast or inferred. An item must not supply captures through
                both this argument and `item_metadata`. Input metadata is
                copied and validated before storage changes.

        Raises:
            ValueError: If rank differs from the sample array rank or any fixed
                axis changes size, the samples are not numeric or cannot be
                stored in the sample dtype without changing a value, metadata
                is invalid, or `capture` is supplied with zero items or
                samples. An unbatched recording whose last capture has an
                explicit `core:sample_count` also requires `capture`, because
                the count would otherwise end before the last sample.
        """
        # Conversion and metadata validation must finish before any shape,
        # index validity, or integrity state changes.
        sample_array = _exact_samples(samples, self._samples_array.dtype)
        if capture is not None:
            capture = json_object(capture, name="capture metadata")
        if self.batched:
            self._append_batched_samples(
                sample_array,
                capture=capture,
                item_metadata=item_metadata,
                item_captures=item_captures,
            )
            return
        if item_metadata is not None or item_captures is not None:
            raise ValueError(
                "item_metadata and item_captures are only supported "
                "for batched recordings"
            )
        self._append_unbatched_samples(sample_array, capture=capture)

    def set_samples(self, samples: npt.ArrayLike) -> None:
        """Set the full sample array for an unbatched recording.

        A time length change checks existing metadata against the proposed time
        length before writing.

        Args:
            samples: Full sample array to write.

        Raises:
            ValueError: If the recording is batched, rank differs from the
                sample array rank, any non-time axis changes size, the time
                axis is empty, the samples are not numeric or cannot be stored
                in the sample dtype without changing a value, or the time
                length changes while the last capture has an explicit
                `core:sample_count` or the existing metadata would be invalid
                at the proposed length.
        """
        if self.batched:
            raise ValueError(
                "set_samples is only supported for unbatched recordings"
            )
        sample_array = np.asarray(samples)
        if sample_array.ndim != self.samples.ndim:
            raise ValueError(
                f"Expected samples with ndim {self.samples.ndim}, got "
                f"{sample_array.ndim}"
            )

        for axis_name in self.sample_axes:
            if axis_name == "time":
                continue
            axis = self.axis_index(axis_name)
            if sample_array.shape[axis] != self.samples.shape[axis]:
                raise ValueError(
                    f"Expected {axis_name!r} axis length "
                    f"{self.samples.shape[axis]}, got "
                    f"{sample_array.shape[axis]}"
                )

        sample_shape = tuple(int(dim) for dim in sample_array.shape)
        old_time_length = int(
            self._samples_array.shape[self.axis_index("time")]
        )
        new_time_length = int(sample_shape[self.axis_index("time")])
        if new_time_length == 0:
            raise ValueError("The time axis must contain at least one sample")
        if new_time_length != old_time_length:
            self._reject_stale_capture_count("Changing the time length")
            _check_signal_metadata(
                cast(JSONObject, self.metadata()),
                name="recording metadata",
                sample_count=new_time_length,
            )
        sample_array = _exact_samples(sample_array, self._samples_array.dtype)
        with self._length_change_rollback(values_replaced=True):
            if new_time_length != old_time_length:
                self._invalidate_axis_indexes("time")
            with self._mutation(metadata=True, samples=True):
                samples_array = self._samples_array
                samples_array.resize(sample_shape)
                samples_array[:] = sample_array

            metadata = dict(self.global_metadata)
            metadata[f"{self.ZARR_EXTENSION_NAMESPACE}:sample-shape"] = [
                int(dim) for dim in sample_shape
            ]
            self._raw_group.attrs["global"] = metadata

    def info(self) -> str:
        """Return a human-readable summary of one recording.

        Returns:
            Multiline recording summary.
        """
        sample_shape = tuple(int(dim) for dim in self.samples.shape)
        sample_chunks = tuple(int(dim) for dim in self.samples.chunks)
        index_names = sorted(
            name
            for name, member in self.indexes.members(max_depth=None)
            if isinstance(member, ReadOnlyArray)
        )
        lines = [
            f"{type(self).__name__}(",
            f"  name={self.name!r},",
            f"  zarr_format={self.zarr_format!r},",
            f"  item_count={len(self)},",
            f"  sample_count={self.sample_count},",
            f"  batched={self.batched!r},",
            f"  samples_shape={sample_shape},",
            f"  samples_chunks={sample_chunks},",
            f"  sample_axes={self.sample_axes!r},",
            f"  sample_dtype={self.sample_dtype!r},",
            f"  sample_checksum={self.sample_checksum!r},",
            f"  sha512={self.sha512!r},",
            f"  sample_sha512={self.sample_sha512!r},",
            f"  metadata_sha512={self.metadata_sha512!r},",
            f"  num_channels={self.num_channels},",
            f"  has_item_metadata={self.has_item_metadata!r},",
            f"  global_keys={sorted(self.global_metadata.keys())},",
            f"  num_captures={len(self.captures)},",
            f"  num_annotations={len(self.annotations)},",
            f"  extensions={sorted(self.extensions.group_keys())},",
            f"  indexes={index_names},",
            ")",
        ]
        return "\n".join(lines)

    def _create_array(
        self,
        group: Group,
        name: str,
        data: npt.ArrayLike,
        *,
        overwrite: bool,
        chunks: tuple[int, ...] | None = None,
        shards: ShardsLike | None = None,
        compressors: CompressorsLike = "auto",
        compressor: CompressorLike = "auto",
        serializer: SerializerLike = "auto",
        attributes: JSONObject | None = None,
    ) -> Array[Any]:
        """Create one managed array, optionally at a nested path.

        This operation raises `ValueError` if `name` is malformed, `data` has a
        structured or void dtype, the target exists and `overwrite` is false,
        `overwrite` targets a group, or an encoding option is not available in
        the store's format.

        Args:
            group: Parent group in which to create the array.
            name: Array name or nested relative path under `group`.
            data: Array-like values used to initialize the new array.
            overwrite: Whether an existing array may be replaced.
            chunks: Optional chunk shape.
            shards: Optional shard shape passed through to Zarr.
            compressors: Optional compressors configuration.
            compressor: Optional single-compressor configuration.
            serializer: Optional serializer configuration.
            attributes: Validated attributes written before committing.

        Returns:
            Created Zarr array.
        """
        _check_array_target(group, name, kind="Array", overwrite=overwrite)
        chunks = _python_dimensions(chunks)
        shards = _python_dimensions(shards)
        values = np.asarray(data)
        # Reject the dtype and encoding options before invalidating any hash.
        _check_array_dtype(values.dtype)
        self._store._resolve_encoding(
            shards=shards,
            compressors=compressors,
            compressor=compressor,
            serializer=serializer,
        )
        with replacement_transaction(
            group,
            name,
            overwrite=overwrite,
            parents=(self._store._refresh_root(), self._raw_group),
        ):
            self._invalidate_integrity(metadata=True)
            array = self._store.create_array(
                group,
                name,
                values,
                overwrite=overwrite,
                chunks=chunks,
                shards=shards,
                compressors=compressors,
                compressor=compressor,
                serializer=serializer,
            )
            if attributes is not None:
                array.attrs.update(attributes)
            return array

    def add_extension_array(
        self,
        name: str,
        data: npt.ArrayLike,
        *,
        overwrite: bool = False,
        chunks: tuple[int, ...] | None = None,
        shards: ShardsLike | None = None,
        compressors: CompressorsLike = "auto",
        compressor: CompressorLike = "auto",
        serializer: SerializerLike = "auto",
    ) -> ReadOnlyArray:
        """Create an extension-owned array with integrity invalidation.

        The array may have any rank, including zero. Compressors follow the
        rules of :meth:`SigMFZarrStore.create_array`.

        This operation raises `ValueError` if `name` is empty, starts or ends
        with `/`, or has an empty, `.`, or `..` segment, `data` has a
        structured or void dtype, the target exists and `overwrite` is false,
        `overwrite` targets a group, or an encoding option is not available in
        the store's format.

        Args:
            name: Array name or nested relative path under `extensions/`.
            data: Array-like values used to initialize the new array.
            overwrite: Whether an existing array may be replaced.
            chunks: Optional chunk shape. When omitted, a one-dimensional array
                uses chunks of at most 4096 values, and an array of any other
                rank uses Zarr's automatic chunk shape.
            shards: Optional Zarr format 3 shard shape.
            compressors: Optional compressor or compressor pipeline. Zarr
                format 2 accepts at most one compressor.
            compressor: Optional single compressor. Specify at most one of
                `compressors` and `compressor`.
            serializer: Optional Zarr format 3 serializer.

        Returns:
            Read-only view of the created array.
        """
        _check_array_target(
            self._extensions_group,
            name,
            kind="Extension array",
            overwrite=overwrite,
        )
        array = self._create_array(
            self._extensions_group,
            name,
            data,
            overwrite=overwrite,
            chunks=chunks,
            shards=shards,
            compressors=compressors,
            compressor=compressor,
            serializer=serializer,
        )
        return ReadOnlyArray(array)

    def add_index(
        self,
        index_name: str,
        values: npt.ArrayLike,
        *,
        axis: str,
        field: str,
        kind: str = "metadata",
        unit: str | None = None,
        labels: list[JSONValue] | tuple[JSONValue, ...] | None = None,
        attributes: Mapping[str, JSONValue] | None = None,
        overwrite: bool = False,
        chunks: tuple[int] | None = None,
    ) -> ReadOnlyArray:
        """Create or replace one recording-level metadata index.

        Index arrays are dense one-dimensional metadata arrays aligned with one
        runtime sample axis such as `item`, `time`, or `channel`.

        Args:
            index_name: Index array name.
            values: One-dimensional index values.
            axis: Runtime sample axis indexed by the values.
            field: Metadata field represented by the index.
            kind: Index kind. Defaults to `metadata`.
            unit: Optional value unit.
            labels: Optional labels or lookup values for integer indexes.
            attributes: Additional descriptive JSON attributes. Must not
                override base index attributes or managed mutation markers.
            overwrite: Whether an existing index may be replaced.
            chunks: Optional chunk shape.

        Returns:
            Created index array.

        Raises:
            ValueError: If `index_name` is malformed, values are not
                one-dimensional or are an object array with a value that is not
                a string, the axis is not present, the index length does not
                match the axis length, a required descriptor is malformed,
                `unit` is not a string, additional attributes are invalid or
                reserved, or `overwrite` targets a group.
        """
        _check_array_target(
            self._indexes_group, index_name, kind="Index", overwrite=overwrite
        )
        for key, value in (("field", field), ("kind", kind)):
            # Untyped callers can pass any value.
            if not isinstance(value, str) or not value:  # type: ignore[redundant-expr]
                raise ValueError(f"Index {key} must be a nonempty string")
        if unit is not None and not isinstance(unit, str):
            raise ValueError("Index unit must be a string")
        extra = json_object(dict(attributes or {}), name="index attributes")
        reserved = {
            "axis",
            "field",
            "kind",
            "unit",
            "labels",
            INDEX_VALID_FIELD,
            INDEX_INVALID_REASON_FIELD,
        }
        if conflicts := reserved.intersection(extra):
            raise ValueError(
                f"Cannot override index attributes: {sorted(conflicts)}"
            )
        value_array = np.asarray(values)
        if value_array.ndim != 1:
            raise ValueError(
                f"Index {index_name!r} must be one-dimensional, got "
                f"shape {value_array.shape}"
            )
        axis_length = int(self.samples.shape[self.axis_index(axis)])
        if len(value_array) != axis_length:
            raise ValueError(
                f"Index {index_name!r} length {len(value_array)} does not "
                f"match axis {axis!r} length {axis_length}"
            )

        attrs: JSONObject = {
            **extra,
            "axis": axis,
            "field": field,
            "kind": kind,
        }
        if unit is not None:
            attrs["unit"] = unit
        if labels is not None:
            attrs["labels"] = list(labels)
        index = self._create_array(
            self._indexes_group,
            index_name,
            value_array,
            overwrite=overwrite,
            attributes=json_object(attrs, name="index attributes"),
            chunks=(
                chunks or self._store.default_index_chunks(len(value_array))
            ),
        )
        return ReadOnlyArray(index)

    def index(self, index_name: str) -> ReadOnlyArray:
        """Return one recording-level metadata index.

        This operation raises `KeyError` if no index array has this name.

        Args:
            index_name: Index array name.

        Returns:
            Read-only recording-level index array.

        Raises:
            ValueError: If `index_name` is malformed, or the index is
                structurally invalid or was invalidated by an axis mutation.
        """
        index = _require_array(self._indexes_group, index_name, kind="Index")
        marker_error = index_marker_error(index_name, index.attrs)
        if marker_error is not None:
            raise ValueError(
                f"{marker_error}. Repair it with mutate_index() or replace "
                "it with add_index()"
            )
        error = self._index_structure_error(index_name, index)
        if error is not None:
            raise ValueError(error)
        return ReadOnlyArray(index)

    def find_indexes(
        self, field: str, *, axis: str | None = None
    ) -> tuple[str, ...]:
        """Find every index describing a field without reading its values.

        Args:
            field: Exact metadata field key to match.
            axis: Optional runtime axis to match.

        Returns:
            Sorted names relative to `indexes/`, including nested names.
            Results may include invalid indexes. No default is selected.
        """
        return tuple(
            sorted(
                name
                for name, member in members(
                    self._indexes_group, max_depth=None
                )
                if isinstance(member, Array)
                and member.attrs.get("field") == field
                and (axis is None or member.attrs.get("axis") == axis)
            )
        )

    def decode_index(
        self,
        index_name: str,
        *,
        selection: int | slice | Sequence[int],
    ) -> npt.NDArray[np.object_]:
        """Decode selected category IDs through an index's labels table.

        Ordinary index access continues to return raw values. JSON metadata is
        neither read nor modified by this explicit decoding operation.

        This operation raises `KeyError` if the index does not exist.

        This operation raises `ValueError` if index data or labels are invalid,
        or a slice step is zero.

        This operation raises `TypeError` if selection positions are not
        integers or are Boolean.

        This operation raises `IndexError` if a selected position is outside
        the index.

        Args:
            index_name: Index name relative to `indexes/`.
            selection: Integer position, slice, or integer positions to read.

        Returns:
            One-dimensional object array of JSON lookup values. Order and
            duplicates are preserved, and mutable values are independent. An
            integer selection returns an array of length one.
        """
        array = self.index(index_name)
        values = _read_index_selection(array, selection)
        labels = validate_categorical_values(
            values, labels=array.attrs.get("labels")
        )
        result = np.empty(len(values), dtype=object)
        for position, category in enumerate(values):
            result[position] = deepcopy(labels[int(category)])
        return result

    def add_split(
        self,
        index_name: str,
        assignments: npt.ArrayLike,
        *,
        labels: Sequence[str],
        split_type: SplitType = "custom",
        method: SplitMethod = "custom",
        group_index: str | None = None,
        group_sources: JSONObject | None = None,
        input_binding: JSONObject | None = None,
        seed: int | None = None,
        description: str | None = None,
        generator: str | None = None,
        overwrite: bool = False,
        chunks: tuple[int] | None = None,
    ) -> SplitIndex:
        """Store explicit split assignments after validating group isolation.

        This operation does not generate assignments. Method and seed describe
        their provenance. Later source edits do not refresh or invalidate them.

        This operation raises `KeyError` if the grouping index is absent.

        Args:
            index_name: Unique recording-level split index name.
            assignments: One partition ID or label string per item.
            labels: Ordered, unique, nonempty partition names. Every partition
                must contain at least one item, with at least two partitions.
            split_type: Interpretation of the partitions.
            method: Method used to produce the supplied assignments.
            group_index: Optional item-aligned integer or string group IDs.
                Each identity must occur in only one partition.
            group_sources: Optional constituent field and identity descriptor.
                Reused sources must occur in only one partition.
            input_binding: Optional explicit input hashes from capture_inputs.
                Verify this binding separately after source changes.
            seed: Optional nonnegative generator seed.
            description: Optional human-readable split purpose.
            generator: Optional generator name and version.
            overwrite: Whether to replace an existing named index.
            chunks: Optional assignment chunk shape.

        Returns:
            Read-only view of the newly created split.

        Raises:
            ValueError: If `index_name` is malformed, descriptors, assignments,
                or group isolation are invalid, the index exists without
                overwrite permission, or `overwrite` targets a group.
        """
        _check_array_target(
            self._indexes_group, index_name, kind="Split", overwrite=overwrite
        )
        if isinstance(labels, str | bytes):
            raise ValueError("Split labels must be a sequence of names")
        if group_index == index_name:
            raise ValueError("A split cannot use itself as its grouping index")
        if group_sources is not None and (
            group_sources.get("fallback_index") == index_name
        ):
            raise ValueError("A split cannot use itself as a source index")
        attributes: JSONObject = {"split_type": split_type, "method": method}
        for key, value in (
            ("group_index", group_index),
            ("group_sources", group_sources),
            ("inputs", input_binding),
            ("seed", seed),
            ("description", description),
            ("generator", generator),
        ):
            if value is not None:
                attributes[key] = value
        descriptors = json_object(
            {
                **attributes,
                "axis": "item",
                "field": "sigmf-zarr:split",
                "kind": "split",
                "labels": list(labels),
            },
            name="split descriptors",
        )
        vocabulary = _split_labels(descriptors)
        values = _encode_assignments(assignments, vocabulary)
        _validate_assignments(self, values, descriptors)
        self.add_index(
            index_name,
            values,
            axis="item",
            field="sigmf-zarr:split",
            kind="split",
            labels=list(vocabulary),
            attributes=attributes,
            overwrite=overwrite,
            chunks=chunks,
        )
        return self.split(index_name)

    def split(self, index_name: str) -> SplitIndex:
        """Open one explicitly named split without checking source groups.

        This operation raises `KeyError` if no index array has this name.

        This operation raises `ValueError` if `index_name` is malformed, or
        index structure or split descriptors are invalid.

        Args:
            index_name: Recording-relative index name.

        Returns:
            Read-only split view with assignments, labels, and provenance.
        """
        _validate_array_name(index_name, kind="Split")
        return SplitIndex(self, index_name)

    def validate_split(self, index_name: str) -> None:
        """Check a split against its declared source groups without mutation.

        This operation raises `KeyError` if the split or grouping index is
        absent.

        This operation raises `ValueError` if assignments, descriptors, or
        group isolation fail.

        Args:
            index_name: Recording-relative split index name.
        """
        self.split(index_name).validate()
