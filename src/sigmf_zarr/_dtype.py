"""Kinds and logical byte order of stored sample dtypes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeGuard

import numpy as np
import numpy.typing as npt


def is_integer_scalar(value: object) -> TypeGuard[int | np.integer[Any]]:
    """Return whether a scalar represents a non-Boolean integer.

    Args:
        value: Python or NumPy scalar.

    Returns:
        True for Python integers and NumPy signed or unsigned integers.
    """
    if isinstance(value, np.integer):
        # NumPy time deltas are also integer subclasses.
        return value.dtype.kind in "iu"
    return isinstance(value, int) and not isinstance(value, bool)


def logical_sample_dtype(dtype: npt.DTypeLike) -> np.dtype[Any]:
    """Return a sample dtype in the SigMF-Zarr logical byte order.

    SigMF-Zarr records `sigmf-zarr:dtype` and creates sample arrays in
    little-endian byte order. A source in another byte order therefore produces
    the same metadata in both Zarr formats and on every host. Dtypes without a
    byte order, such as one-byte types, are unchanged.

    This operation raises `TypeError` if `dtype` does not describe a NumPy
    dtype.

    Args:
        dtype: Requested or source sample dtype.

    Returns:
        Little-endian or byte-order-free form of `dtype`.
    """
    return np.dtype(dtype).newbyteorder("<")


def is_logical_sample_dtype(dtype: npt.DTypeLike) -> bool:
    """Return whether a sample dtype uses the logical byte order.

    This operation raises `TypeError` if `dtype` does not describe a NumPy
    dtype.

    Args:
        dtype: Declared or stored sample dtype.

    Returns:
        Whether `dtype` is little-endian or has no byte order.
    """
    resolved = np.dtype(dtype)
    return resolved == resolved.newbyteorder("<")


SAMPLE_DTYPE_KINDS = "biufc"
"""NumPy kinds of sample dtypes: Boolean, integer, floating point, complex."""


def is_numeric_sample_dtype(dtype: npt.DTypeLike) -> bool:
    """Return whether a dtype is one that sample arrays may use.

    Text, bytes, date-time, time-delta, object, void, and structured dtypes
    have no numeric sample values, so no sample write could fill them.

    This operation raises `TypeError` if `dtype` does not describe a NumPy
    dtype.

    Args:
        dtype: Declared or requested sample dtype.

    Returns:
        Whether `dtype` is a Boolean, integer, floating-point, or complex
        dtype.
    """
    return np.dtype(dtype).kind in SAMPLE_DTYPE_KINDS


def has_complex_iq_planes(
    dtype: npt.DTypeLike, sample_axes: Sequence[str]
) -> bool:
    """Return whether separate I/Q planes contain complex components.

    Args:
        dtype: Sample element dtype.
        sample_axes: Semantic axes of the sample array.

    Returns:
        True when complex elements occur on an explicit I/Q axis.
    """
    return "iq" in sample_axes and np.dtype(dtype).kind == "c"


def equal_sample_values(
    original: npt.NDArray[Any], restored: npt.NDArray[Any]
) -> bool:
    """Compare samples after conversion back to their original dtype.

    Args:
        original: Samples before conversion.
        restored: Round-trip values in the same dtype.

    Returns:
        True if each real and imaginary component matches, counting two NaNs in
        the same component as equal.
    """
    if np.iscomplexobj(original):
        # Complex equal_nan comparisons can hide a changed finite component
        # when the other component is NaN.
        return np.array_equal(
            original.real, restored.real, equal_nan=True
        ) and np.array_equal(original.imag, restored.imag, equal_nan=True)
    return np.array_equal(original, restored, equal_nan=True)


def _complex_from_iq(
    real: npt.ArrayLike,
    imag: npt.ArrayLike,
) -> npt.NDArray[Any]:
    """Combine separate I/Q components in their NumPy result dtype.

    Args:
        real: In-phase components.
        imag: Quadrature components.

    Returns:
        Complex array with independently assigned real and imaginary parts.

    Raises:
        ValueError: If the component arrays have different shapes or either is
            complex.
    """
    real_array = np.asarray(real)
    imag_array = np.asarray(imag)
    if np.iscomplexobj(real_array) or np.iscomplexobj(imag_array):
        raise ValueError("I/Q components must be real, not complex")
    if real_array.shape != imag_array.shape:
        raise ValueError(
            "I and Q components must have the same shape, got "
            f"{real_array.shape} and {imag_array.shape}"
        )
    complex_dtype = np.result_type(
        real_array.dtype,
        imag_array.dtype,
        np.complex64,
    )
    # Constructing with real + 1j * imag may promote or narrow intermediates.
    # Assign the components directly into the selected complex dtype.
    result = np.empty(real_array.shape, dtype=complex_dtype)
    result.real = real_array
    result.imag = imag_array
    return result
