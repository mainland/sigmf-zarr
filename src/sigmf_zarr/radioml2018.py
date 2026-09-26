"""Import RadioML 2018 HDF5 datasets into SigMF-Zarr."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt

from sigmf_zarr._hdf5 import (
    HDF5RowReader,
)
from sigmf_zarr._import_limits import (
    batch_items,
    check_item_bytes,
)

RADIOML2018_MODULATION_CLASSES: tuple[str, ...] = (
    "OOK",
    "4ASK",
    "8ASK",
    "BPSK",
    "QPSK",
    "8PSK",
    "16PSK",
    "32PSK",
    "16APSK",
    "32APSK",
    "64APSK",
    "128APSK",
    "16QAM",
    "32QAM",
    "64QAM",
    "128QAM",
    "256QAM",
    "AM-SSB-WC",
    "AM-SSB-SC",
    "AM-DSB-WC",
    "AM-DSB-SC",
    "FM",
    "GMSK",
    "OQPSK",
)
"""Corrected one-hot order from the RadioML 2018.01A ``classes-fixed.json``.

The file is included in pinxau1000's Kaggle mirror of DeepSig's dataset:
https://www.kaggle.com/datasets/pinxau1000/radioml2018
"""


def _sample_shape(samples: h5py.Dataset) -> tuple[tuple[int, int], bool]:
    """Validate the sample tensor and resolve its I/Q layout.

    Args:
        samples: HDF5 sample dataset.

    Returns:
        SigMF-Zarr sample shape and whether I/Q is the last HDF5 axis.

    Raises:
        ValueError: If the sample tensor has no I/Q axis of length two.
    """
    if samples.ndim != 3:
        raise ValueError(
            "RadioML 2018 samples must have shape (N, T, 2) or (N, 2, T), "
            f"got {samples.shape}"
        )
    # Prefer the published (N, T, 2) layout when both trailing axes have length
    # two. Shape alone cannot distinguish the conventions in that case.
    if samples.shape[2] == 2:
        return (2, int(samples.shape[1])), True
    if samples.shape[1] == 2:
        return (2, int(samples.shape[2])), False
    raise ValueError(
        "RadioML 2018 samples must have an I/Q axis of length 2, "
        f"got {samples.shape}"
    )


def _modulation_ids(
    labels: npt.NDArray[Any],
    *,
    num_classes: int,
) -> npt.NDArray[np.int16]:
    """Decode one RadioML 2018 one-hot label batch.

    Args:
        labels: One-hot label matrix.
        num_classes: Expected class count.

    Returns:
        Integer modulation identifiers.

    Raises:
        ValueError: If labels are not one-hot encoded.
    """
    values = np.asarray(labels)
    if values.ndim != 2 or values.shape[1] != num_classes:
        raise ValueError(
            "RadioML 2018 labels must have shape (N, C) with "
            f"C={num_classes}, got {values.shape}"
        )
    if not np.issubdtype(values.dtype, np.number):
        raise ValueError("RadioML 2018 labels must be numeric")
    if not np.all(np.isfinite(values)) or not np.all(values >= 0):
        raise ValueError("RadioML 2018 labels must be finite and non-negative")
    if not np.allclose(values.sum(axis=1), 1.0):
        raise ValueError("RadioML 2018 labels must be one-hot encoded")
    # The sum check alone would accept fractional distributions such as [0.5,
    # 0.5, 0, ...]. Require exactly one nonzero column as well.
    if not np.all(np.count_nonzero(values, axis=1) == 1):
        raise ValueError("RadioML 2018 labels must contain one active class")
    return np.asarray(np.argmax(values, axis=1), dtype=np.int16)


def _snr_values(snr: npt.NDArray[Any]) -> npt.NDArray[np.int16]:
    """Normalize one RadioML 2018 SNR batch.

    Args:
        snr: SNR values with shape `(N,)` or `(N, 1)`.

    Returns:
        One-dimensional integer SNR values.

    Raises:
        ValueError: If values are not integral `int16` values.
    """
    values = np.asarray(snr)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise ValueError(
            "RadioML 2018 SNR labels must have shape (N,) or (N, 1), "
            f"got {values.shape}"
        )
    try:
        numeric = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("RadioML 2018 SNR labels must be numeric") from exc
    # Rounding is only an integrality check. Reject fractional or out-of-range
    # SNR values before casting, which would otherwise truncate or wrap them.
    rounded = np.rint(numeric)
    limits = np.iinfo(np.int16)
    if (
        not np.all(np.isfinite(numeric))
        or not np.array_equal(numeric, rounded)
        or np.any(rounded < limits.min)
        or np.any(rounded > limits.max)
    ):
        raise ValueError(
            "RadioML 2018 SNR labels must be integral int16 values"
        )
    return np.asarray(rounded, dtype=np.int16)


def _source_layout(
    samples: h5py.Dataset,
    labels: h5py.Dataset,
    snr: h5py.Dataset,
    *,
    num_classes: int,
) -> tuple[tuple[int, int], bool, int]:
    """Validate aligned RadioML 2018 source array shapes.

    Args:
        samples: Source sample tensor.
        labels: Source one-hot label matrix.
        snr: Source SNR array.
        num_classes: Expected number of one-hot columns.

    Returns:
        Per-item sample shape, whether I/Q is last, and the item count.

    Raises:
        ValueError: If the source arrays are empty or misaligned, label or SNR
            values are not scalar numbers, or one row of any array exceeds the
            per-item byte limit.
    """
    sample_shape, iq_last = _sample_shape(samples)
    check_item_bytes(
        math.prod(sample_shape) * samples.dtype.itemsize,
        source="RadioML 2018 sample dataset",
    )
    for dataset, label in ((labels, "label"), (snr, "SNR")):
        # An HDF5 array or compound type can hide any number of values in one
        # element. Check element types before reading any label data.
        if dataset.dtype.subdtype is not None or dataset.dtype.kind not in {
            "i",
            "u",
            "f",
        }:
            raise ValueError(
                f"RadioML 2018 {label} values must be scalar integers or "
                f"floating-point numbers, got HDF5 type {dataset.dtype}"
            )
        check_item_bytes(
            math.prod(dataset.shape[1:]) * dataset.dtype.itemsize,
            source=f"RadioML 2018 {label} dataset",
        )
    item_count = int(samples.shape[0])
    if item_count <= 0:
        raise ValueError("RadioML 2018 sample dataset must be non-empty")
    if labels.shape != (item_count, num_classes):
        raise ValueError(
            "RadioML 2018 sample and label shapes are incompatible: "
            f"{samples.shape} and {labels.shape}"
        )
    if snr.shape not in {(item_count,), (item_count, 1)}:
        raise ValueError(
            "RadioML 2018 sample and SNR shapes are incompatible: "
            f"{samples.shape} and {snr.shape}"
        )
    return sample_shape, iq_last, item_count


def _read_label_arrays(
    labels: HDF5RowReader,
    snr: HDF5RowReader,
    *,
    row_bytes: int,
    item_count: int,
    num_classes: int,
    batch_size: int,
) -> tuple[npt.NDArray[np.int16], npt.NDArray[np.int16]]:
    """Read and validate RadioML 2018 labels in bounded batches.

    Args:
        labels: Reader for the source one-hot label matrix.
        snr: Reader for the source SNR array.
        row_bytes: Combined size of one label row and one SNR row.
        item_count: Number of aligned items.
        num_classes: Expected number of one-hot columns.
        batch_size: Maximum number of items per HDF5 read.

    Returns:
        Modulation-class IDs and SNR values.

    Raises:
        ValueError: If labels are invalid, or the declared item count is too
            large to hold the label arrays in memory.
    """
    # Labels are small enough to retain in memory. Samples are streamed later
    # because they dominate the source file size.
    try:
        mod_class_id = np.empty((item_count,), dtype=np.int16)
        snr_db = np.empty((item_count,), dtype=np.int16)
    except MemoryError as exc:
        raise ValueError(
            f"RadioML 2018 input declares {item_count} items, too many to "
            "hold their labels in memory"
        ) from exc
    step = batch_items(row_bytes, batch_size)
    for start in range(0, item_count, step):
        stop = min(start + step, item_count)
        mod_class_id[start:stop] = _modulation_ids(
            labels.read(start, stop),
            num_classes=num_classes,
        )
        snr_db[start:stop] = _snr_values(snr.read(start, stop))
    return mod_class_id, snr_db


def load_modulation_classes(path: Path | None) -> tuple[str, ...]:
    """Load an explicit RadioML 2018 class order.

    A file with a `.json` suffix, or whose text begins with `[`, must hold a
    JSON string array. Text that begins with `classes` must be a Python-style
    assignment. Any other text names one class per non-empty line.

    Args:
        path: Optional JSON, Python-assignment, or line-delimited class file.

    Returns:
        Modulation classes in one-hot column order.

    Raises:
        ValueError: If the class file is invalid.
    """
    if path is None:
        return RADIOML2018_MODULATION_CLASSES
    text = path.read_text(encoding="utf-8")
    # Detect JSON by content as well, so that an array saved under another
    # suffix is not read as lines such as '["OOK",'.
    if path.suffix == ".json" or text.lstrip().startswith("["):
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON RadioML class file {str(path)!r}: {exc}"
            ) from exc
    elif text.lstrip().startswith("classes"):
        # Parse the distributed Python-style file without executing it.
        try:
            module = ast.parse(text, filename=str(path), mode="exec")
            statement = module.body[0] if len(module.body) == 1 else None
            if not (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id == "classes"
            ):
                raise ValueError
            value = ast.literal_eval(statement.value)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(
                "RadioML class assignment must have the form "
                "`classes = ['CLASS', ...]`"
            ) from exc
    else:
        value = [line.strip() for line in text.splitlines() if line.strip()]
    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError("RadioML classes must be a list of strings")
    classes = tuple(value)
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("RadioML class names must be non-empty and unique")
    return classes


__all__ = ["RADIOML2018_MODULATION_CLASSES", "load_modulation_classes"]
