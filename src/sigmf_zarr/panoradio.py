"""Import Panoradio HF NumPy samples and CSV tags into SigMF-Zarr."""

from __future__ import annotations

import csv
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sigmf_zarr._import_limits import check_item_bytes

_INDEX_PATTERN = re.compile(r"[0-9]+")
"""ASCII decimal sample index."""

_SNR_PATTERN = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)
"""ASCII decimal number, optionally with a fraction and an exponent."""


def _load_panoradio_samples(path: Path) -> np.memmap:
    """Map a Panoradio sample array without loading its full contents.

    This operation raises `OSError` if the source file cannot be read.

    Args:
        path: Source NumPy file.

    Returns:
        Read-only complex sample array with shape `(N, T)`.

    Raises:
        ValueError: If the file is not a non-empty, two-dimensional NumPy
            complex64 or complex128 array, or one item exceeds the per-item
            byte limit.
    """
    samples = np.load(path, mmap_mode="r", allow_pickle=False)
    if isinstance(samples, np.lib.npyio.NpzFile):
        samples.close()
        raise ValueError("Panoradio samples must be a .npy array, not .npz")
    if not isinstance(samples, np.memmap):
        raise ValueError(
            "Panoradio samples must be a memory-mapped .npy array"
        )
    if (
        samples.ndim != 2
        or any(size <= 0 for size in samples.shape)
        or samples.dtype.kind != "c"
        or samples.dtype.itemsize not in (8, 16)
    ):
        raise ValueError(
            "Panoradio samples must be a non-empty complex64 or complex128 "
            f"array with shape (N, T), got {samples.shape} and {samples.dtype}"
        )
    check_item_bytes(
        int(samples.shape[1]) * samples.dtype.itemsize,
        source="Panoradio sample array",
    )
    return samples


def _tag_values(row: dict[str, str]) -> tuple[int, str, int]:
    """Validate and decode one Panoradio tag row.

    Args:
        row: CSV fields keyed by their normalized column names.

    Returns:
        Sample index, transmission-mode name, and SNR in decibels.

    Raises:
        ValueError: If the index, mode, or SNR is invalid.
    """
    # Python's int and Decimal also accept underscores and non-ASCII digits,
    # which are not CSV numbers. Match plain ASCII text first.
    index_text = row["idx"].strip()
    if not _INDEX_PATTERN.fullmatch(index_text):
        raise ValueError("idx must be a non-negative decimal integer")
    index = int(index_text)
    mode = row["mode"].strip()
    if not mode:
        raise ValueError("mode must be non-empty")
    snr_text = row["snr"].strip()
    if not _SNR_PATTERN.fullmatch(snr_text):
        raise ValueError("snr must be a decimal number")
    # Check integrality in decimal arithmetic so binary floating-point rounding
    # cannot turn a fractional CSV value into an accepted integer.
    try:
        snr = Decimal(snr_text)
    except InvalidOperation as exc:
        raise ValueError("snr must be numeric") from exc
    limits = np.iinfo(np.int16)
    if (
        not snr.is_finite()
        or snr != snr.to_integral_value()
        or not limits.min <= snr <= limits.max
    ):
        raise ValueError("snr must be an integral int16 value in dB")
    return index, mode, int(snr)


def _load_panoradio_tags(
    path: Path,
    item_count: int,
) -> tuple[list[str], npt.NDArray[np.int32], npt.NDArray[np.int16]]:
    """Read CSV tags and align them with the source sample indexes.

    This operation raises `OSError` if the tags file cannot be read.

    Args:
        path: Source tags file with `idx`, `mode`, and `snr` columns.
        item_count: Number of sample vectors in the NumPy file.

    Returns:
        Sorted mode vocabulary, per-item mode IDs, and per-item SNR values.

    Raises:
        ValueError: If the header or tags are invalid, or sample indexes are
            duplicated, missing, or outside the sample array.
    """
    # CSV rows need not follow sample order. Place tags by idx, using the
    # rejected empty mode as a sentinel for missing and duplicate entries.
    modes = [""] * item_count
    snr_db = np.empty(item_count, dtype=np.int16)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, skipinitialspace=True, strict=True)
        try:
            columns = [value.strip() for value in next(reader, [])]
            if len(columns) != 3 or set(columns) != {"idx", "mode", "snr"}:
                raise ValueError(
                    "Panoradio tags must have idx, mode, snr columns"
                )
            for values in reader:
                if not values:
                    continue
                if len(values) != 3:
                    raise ValueError("each tag row must contain three fields")
                index, mode, snr = _tag_values(
                    dict(zip(columns, values, strict=True))
                )
                if not 0 <= index < item_count:
                    raise ValueError(f"sample index {index} is out of range")
                if modes[index]:
                    raise ValueError(f"duplicate sample index {index}")
                modes[index] = mode
                snr_db[index] = snr
        except (ValueError, csv.Error) as exc:
            raise ValueError(
                f"Invalid Panoradio tag at line {reader.line_num}: {exc}"
            ) from exc
    if "" in modes:
        raise ValueError("Panoradio tags are missing sample indexes")
    classes = sorted(set(modes))
    class_ids = {mode: index for index, mode in enumerate(classes)}
    mode_id = np.fromiter(
        (class_ids[mode] for mode in modes), dtype=np.int32, count=item_count
    )
    return classes, mode_id, snr_db


__all__ = []
