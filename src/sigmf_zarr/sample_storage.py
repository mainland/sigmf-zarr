"""Validate explicit sample grids before replacing an import destination."""

from __future__ import annotations

from sigmf_zarr._dtype import is_integer_scalar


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
