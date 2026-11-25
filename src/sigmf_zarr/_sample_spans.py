"""Shared checks of sample indexes in captures and annotations."""

from __future__ import annotations

from collections.abc import Sequence

from sigmf_zarr.json import JSONObject, JSONValue


def _metadata_integer(value: JSONValue, *, field: str, label: str) -> int:
    """Validate one metadata field as an integer.

    Args:
        value: Metadata value to validate.
        field: Metadata field name.
        label: Human-readable metadata entry label.

    Returns:
        Metadata value as an integer.

    Raises:
        ValueError: If `value` is not an integer.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} field {field!r} must be an integer")
    return value


def _validate_sample_span(
    entry: JSONObject,
    *,
    sample_count: int,
    label: str,
    sample_offset: int = 0,
) -> int | None:
    """Validate one metadata entry against a sample count.

    Args:
        entry: Capture or annotation metadata entry.
        sample_count: Number of samples.
        label: Human-readable metadata entry label.
        sample_offset: Absolute index of the first sample.

    Returns:
        End sample for entries with `core:sample_count`, otherwise `None`.

    Raises:
        ValueError: If the entry has an invalid or out-of-bounds sample span.
    """
    sample_start = entry.get("core:sample_start")
    if sample_start is None:
        return None

    start = _metadata_integer(
        sample_start,
        field="core:sample_start",
        label=label,
    )
    sample_end = sample_offset + sample_count
    if start < sample_offset or start > sample_end:
        raise ValueError(
            f"{label} starts at sample {start}, outside sample range "
            f"{sample_offset}..{sample_end}"
        )

    sample_length = entry.get("core:sample_count")
    if sample_length is None:
        return None

    length = _metadata_integer(
        sample_length,
        field="core:sample_count",
        label=label,
    )
    if length < 0:
        raise ValueError(f"{label} has negative core:sample_count {length}")

    end = start + length
    if end > sample_end:
        raise ValueError(
            f"{label} ends at sample {end}, beyond sample end {sample_end}"
        )
    return end


def _validate_batched_shared_spans(
    global_info: JSONObject, captures: Sequence[JSONObject]
) -> None:
    """Validate the shared metadata of a batched recording.

    Shared capture starts index items, not time samples, so they are not
    compared with the time length. Each item projects them onto its own time
    axis.

    Args:
        global_info: Shared global metadata with an optional `core:offset`.
        captures: Shared capture entries.

    Raises:
        ValueError: If `core:offset` is not a nonnegative integer, a capture
            start is not a nonnegative integer, or a capture count is not an
            integer.
    """
    offset = _metadata_integer(
        global_info.get("core:offset", 0),
        field="core:offset",
        label="global metadata",
    )
    if offset < 0:
        raise ValueError("core:offset must be nonnegative")
    for index, capture in enumerate(captures):
        label = f"capture {index}"
        start = _metadata_integer(
            capture.get("core:sample_start"),
            field="core:sample_start",
            label=label,
        )
        if start < 0:
            raise ValueError(f"{label} has negative core:sample_start")
        if "core:sample_count" in capture:
            _metadata_integer(
                capture["core:sample_count"],
                field="core:sample_count",
                label=label,
            )


def _validate_sample_metadata(
    global_info: JSONObject,
    captures: Sequence[JSONObject],
    annotations: Sequence[JSONObject],
    *,
    sample_count: int,
    remedy: str = "",
) -> None:
    """Validate sample-indexed metadata against a sample count.

    Import and default export both apply this check, so that every imported
    recording can be exported.

    Args:
        global_info: Global metadata with an optional `core:offset`.
        captures: Capture entries.
        annotations: Annotation entries.
        sample_count: Number of samples that the metadata describes.
        remedy: Text appended to the message for a stale capture count.

    Raises:
        ValueError: If a sample index or count is not an integer, a span lies
            outside the samples, or the last capture's `core:sample_count` does
            not end at the last sample.
    """
    sample_offset = _metadata_integer(
        global_info.get("core:offset", 0),
        field="core:offset",
        label="global metadata",
    )
    if sample_offset < 0:
        raise ValueError("core:offset must be nonnegative")
    sample_end = sample_offset + sample_count
    last_capture_end: int | None = None

    for index, capture in enumerate(captures):
        end = _validate_sample_span(
            capture,
            sample_count=sample_count,
            label=f"capture {index}",
            sample_offset=sample_offset,
        )
        if index == len(captures) - 1:
            last_capture_end = end

    for index, annotation in enumerate(annotations):
        _validate_sample_span(
            annotation,
            sample_count=sample_count,
            label=f"annotation {index}",
            sample_offset=sample_offset,
        )

    if last_capture_end is not None and last_capture_end != sample_end:
        raise ValueError(
            "Capture metadata describes "
            f"{last_capture_end - sample_offset} samples, "
            f"but the recording contains {sample_count} samples.{remedy}"
        )
