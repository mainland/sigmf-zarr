"""Import RadioML 2016 pickle datasets into SigMF-Zarr."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import numpy.typing as npt

RadioML2016Key = tuple[str, int]
"""RadioML 2016 mapping key of `(modulation_class, snr_db)`."""

RadioML2016Value = npt.NDArray[np.floating[Any]]
"""RadioML 2016 IQ batch with shape `(N, 2, T)`."""

RadioML2016Dict = Mapping[RadioML2016Key, RadioML2016Value]
"""Canonical in-memory RadioML 2016 pickle mapping."""


_SNR_RANGE = range(np.iinfo(np.int16).min, np.iinfo(np.int16).max + 1)
"""SNR values that the `int16` SNR index can hold."""


def as_radioml2016_dict(obj: object) -> RadioML2016Dict:
    """Validate a candidate RadioML 2016 pickle mapping.

    Args:
        obj: Candidate mapping.

    Returns:
        Validated RadioML 2016 mapping.

    Raises:
        TypeError: If the object does not have the expected mapping shape, a
            key is not a pair of a string and a non-Boolean integer, or an
            array is not real numeric data.
    """
    if not isinstance(obj, Mapping):
        raise TypeError(
            "Expected a mapping from (mod_class, snr_db) to IQ arrays."
        )
    if not obj:
        raise TypeError("Expected the RadioML mapping to be non-empty.")

    for key, value in obj.items():
        # A Boolean is an int, but not an SNR.
        if not (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[0], str)
            and isinstance(key[1], int)
            and not isinstance(key[1], bool)
        ):
            raise TypeError(
                "Expected keys of the form (mod_class: str, snr_db: int)."
            )
        if (
            not isinstance(value, np.ndarray)
            or value.ndim != 3
            or value.shape[1] != 2
        ):
            shape = getattr(value, "shape", None)
            raise TypeError(
                "Expected values to be 3D NumPy arrays with shape "
                f"(N, 2, T), got shape {shape}"
            )
        # Object arrays would hold arbitrary Python values, and complex or
        # structured values have no lossless float32 sample representation. A
        # dtype with a subarray or flags can hide object references behind a
        # numeric kind.
        dtype = value.dtype
        if (
            dtype.kind not in "iuf"
            or dtype.fields is not None
            or dtype.subdtype is not None
            or dtype.hasobject
            or dtype.flags
        ):
            raise TypeError(
                f"Expected real numeric IQ arrays, got dtype {value.dtype}"
            )
    return cast(RadioML2016Dict, obj)


def _check_label_bounds(
    dataset: RadioML2016Dict, mod_classes: list[str]
) -> None:
    """Require class IDs and SNR labels to fit their int16 arrays.

    Args:
        dataset: Mapping whose keys carry SNR labels.
        mod_classes: Distinct sorted modulation names.

    Raises:
        ValueError: If a class ID or SNR label exceeds the int16 range.
    """
    if len(mod_classes) > np.iinfo(np.int16).max + 1:
        raise ValueError("RadioML modulation IDs must fit in int16")
    if any(snr_value not in _SNR_RANGE for _, snr_value in dataset):
        raise ValueError("RadioML SNR labels must fit in int16")


def flatten_radioml2016_dataset(
    dataset: RadioML2016Dict,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.int16],
    npt.NDArray[np.int16],
    list[str],
]:
    """Flatten a RadioML 2016 mapping into aligned arrays.

    Args:
        dataset: Mapping keyed by `(modulation_class, snr_db)`.

    Returns:
        IQ samples, modulation IDs, SNR labels, and modulation names.

    Raises:
        ValueError: If a label cannot fit in int16 or a batch has an
            incompatible shape.
    """
    # Pickle mappings preserve no portable class-ID convention. Sorting makes
    # both item order and the generated label table deterministic.
    mod_classes = sorted({mod_class for mod_class, _ in dataset})
    _check_label_bounds(dataset, mod_classes)
    mod_class_to_id = {
        mod_class: index for index, mod_class in enumerate(mod_classes)
    }
    iq_batches: list[npt.NDArray[np.float32]] = []
    mod_labels: list[npt.NDArray[np.int16]] = []
    snr_labels: list[npt.NDArray[np.int16]] = []

    for mod_class, snr_value in sorted(dataset):
        batch = np.asarray(dataset[(mod_class, snr_value)], dtype=np.float32)
        if batch.ndim != 3 or batch.shape[1] != 2:
            raise ValueError(
                "Expected shape (N, 2, T) for "
                f"({mod_class}, {snr_value}), got {batch.shape}"
            )
        count = int(batch.shape[0])
        iq_batches.append(batch)
        mod_labels.append(
            np.full(
                (count,),
                mod_class_to_id[mod_class],
                dtype=np.int16,
            )
        )
        snr_labels.append(np.full((count,), snr_value, dtype=np.int16))

    return (
        np.concatenate(iq_batches, axis=0),
        np.concatenate(mod_labels, axis=0),
        np.concatenate(snr_labels, axis=0),
        mod_classes,
    )


__all__ = [
    "RadioML2016Dict",
    "RadioML2016Key",
    "RadioML2016Value",
    "as_radioml2016_dict",
    "flatten_radioml2016_dataset",
]
