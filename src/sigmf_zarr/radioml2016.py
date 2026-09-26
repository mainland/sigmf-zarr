"""Import RadioML 2016 pickle datasets into SigMF-Zarr."""

from __future__ import annotations

import io
import math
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


_MAX_TUPLE_DEPTH = 2
"""Maximum tuple nesting, as in `(1, (N, 2, T), dtype, False, data)`."""

_MAX_TUPLE_LENGTH = 32
"""Maximum tuple length, which also bounds the number of array dimensions."""


_MAX_LABEL_LENGTH = 256
"""Maximum length of a modulation label in characters."""

_SNR_RANGE = range(np.iinfo(np.int16).min, np.iinfo(np.int16).max + 1)
"""SNR values that the `int16` SNR index can hold."""


class _Global:
    """Inert placeholder for a global that NumPy array pickles name."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        """Create a placeholder.

        Args:
            name: Qualified global name for error messages.
        """
        self.name = name


class _Tuple:
    """Tuple built by a pickle, with its nesting depth."""

    __slots__ = ("depth", "items")
    depth: int
    """Nesting depth of the encoded tuple."""
    items: tuple[object, ...]
    """Elements of the encoded tuple."""

    def __init__(self, items: tuple[object, ...]) -> None:
        """Validate the items and record the nesting depth.

        Args:
            items: Tuple items.

        Raises:
            ValueError: If the tuple is too long or too deep, or holds a value
                that NumPy array pickles do not put in tuples.
        """
        if len(items) > _MAX_TUPLE_LENGTH:
            raise ValueError(
                f"a tuple has more than {_MAX_TUPLE_LENGTH} items"
            )
        depth = 1
        for item in items:
            if isinstance(item, _Tuple):
                depth = max(depth, item.depth + 1)
            elif not isinstance(item, _TUPLE_ITEM_TYPES):
                raise ValueError(f"a tuple cannot hold {_describe(item)}")
        if depth > _MAX_TUPLE_DEPTH:
            raise ValueError(
                f"tuples are nested more than {_MAX_TUPLE_DEPTH} levels deep"
            )
        self.items = items
        self.depth = depth


class _DTypeSpec:
    """Validated description of a plain real numeric dtype."""

    __slots__ = ("byteorder", "code")

    def __init__(self, code: str) -> None:
        """Create a dtype description that still needs its byte order.

        Args:
            code: Type code from `_PLAIN_DTYPE_CODES`.
        """
        self.code = code
        self.byteorder: str | None = None

    def dtype(self) -> np.dtype[Any]:
        """Return the described dtype.

        Returns:
            New NumPy dtype.

        Raises:
            ValueError: If the pickle never set the byte order.
        """
        if self.byteorder is None:
            raise ValueError(f"dtype {self.code!r} has no recorded state")
        return np.dtype(self.byteorder + self.code)


class _ArraySpec:
    """Array placeholder that receives its data from a `BUILD` opcode."""

    __slots__ = ("array",)

    def __init__(self) -> None:
        """Create an array placeholder without data."""
        self.array: npt.NDArray[Any] | None = None


class _Dict:
    """Dictionary built by a pickle."""

    __slots__ = ("entries",)

    def __init__(self) -> None:
        """Create an empty dictionary."""
        self.entries: dict[RadioML2016Key, _ArraySpec] = {}


_SCALAR_TYPES = (type(None), bool, int, str, bytes)
_TUPLE_ITEM_TYPES = (*_SCALAR_TYPES, bytearray, _Global, _DTypeSpec)


def _describe(value: object) -> str:
    """Name the kind of a pickle value for error messages.

    Args:
        value: Value built by the pickle.

    Returns:
        Short description.
    """
    if isinstance(value, _Global):
        return f"global {value.name}"
    names = {
        _Tuple: "a tuple",
        _DTypeSpec: "a dtype",
        _ArraySpec: "an array",
        _Dict: "a dictionary",
    }
    return names.get(type(value), f"a {type(value).__name__}")


class _RestrictedUnpickler:
    """Read numeric values from a RadioML byte stream."""

    def __init__(
        self, handle: io.BufferedIOBase, size: int, encoding: str
    ) -> None:
        """Prepare to read a pickle.

        Args:
            handle: Binary file positioned at the start of the pickle.
            size: File size in bytes.
            encoding: Encoding of Python 2 strings.
        """
        self._size = size
        self._array_bytes = 0

    @staticmethod
    def _key(key: object) -> RadioML2016Key:
        """Convert a pickled dictionary key.

        Args:
            key: Key built by the pickle.

        Returns:
            Modulation label and SNR.

        Raises:
            ValueError: If the key is not a pair of a string of at most
                `_MAX_LABEL_LENGTH` characters and a non-Boolean integer in the
                `int16` range.
        """
        if isinstance(key, _Tuple) and len(key.items) == 2:
            label, snr = key.items
            if (
                type(label) is str
                and len(label) <= _MAX_LABEL_LENGTH
                and type(snr) is int
                and snr in _SNR_RANGE
            ):
                return label, snr
        raise ValueError(
            "a dictionary key must be a (modulation, snr) pair of a string "
            f"of at most {_MAX_LABEL_LENGTH} characters and an int16 integer"
        )

    def _array(
        self, shape: object, dtype: object, fortran: bool, data: object
    ) -> npt.NDArray[Any]:
        """Build an array from validated data.

        Args:
            shape: Pickled shape.
            dtype: Pickled dtype.
            fortran: Whether the data is in Fortran order.
            data: Pickled array bytes, or a string of their Latin-1 code
                points.

        Returns:
            Writable array that uses a copy of the data, or the data itself if
            it is a buffer.

        Raises:
            ValueError: If the shape, dtype, or data is invalid, or the arrays
                would hold more data than the file.
        """
        if not (
            isinstance(shape, _Tuple)
            and all(type(size) is int and size >= 0 for size in shape.items)
        ):
            raise ValueError("an array shape is not a tuple of sizes")
        if not isinstance(dtype, _DTypeSpec):
            raise ValueError(f"an array dtype is {_describe(dtype)}")
        if not isinstance(data, str | bytes | bytearray):
            raise ValueError(f"array data is {_describe(data)}")
        array_dtype = dtype.dtype()
        sizes = cast(tuple[int, ...], shape.items)
        nbytes = math.prod(sizes) * array_dtype.itemsize
        if len(data) != nbytes:
            raise ValueError(
                f"array data has {len(data)} bytes, but shape {sizes} "
                f"and dtype {array_dtype} need {nbytes}"
            )
        # Data can be shared through the memo, so check before allocating.
        if nbytes > self._size - self._array_bytes:
            raise ValueError("arrays hold more data than the file")
        self._array_bytes += nbytes
        if isinstance(data, str):
            data = bytearray(data, "latin1")
        elif isinstance(data, bytes):
            data = bytearray(data)
        array: npt.NDArray[Any] = np.frombuffer(data, dtype=array_dtype)
        return array.reshape(sizes, order="F" if fortran else "C")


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
