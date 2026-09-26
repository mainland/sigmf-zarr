"""Tests for reusable RadioML helpers."""

from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import sigmf_zarr.radioml2016 as radioml2016


def test_flatten_radioml_dataset_returns_aligned_arrays() -> None:
    """Flattening should preserve sorted key order and aligned labels."""
    dataset = {
        ("BPSK", 0): np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32),
        ("AM-DSB", 10): np.array(
            [
                [[5.0, 6.0], [7.0, 8.0]],
                [[9.0, 10.0], [11.0, 12.0]],
            ],
            dtype=np.float32,
        ),
    }

    iq, mod_class_id, snr_db, mod_classes = (
        radioml2016.flatten_radioml2016_dataset(dataset)
    )

    assert iq.shape == (3, 2, 2)
    np.testing.assert_array_equal(
        mod_class_id,
        np.array([0, 0, 1], dtype=np.int16),
    )
    assert mod_classes == ["AM-DSB", "BPSK"]
    np.testing.assert_array_equal(
        snr_db,
        np.array([10, 10, 0], dtype=np.int16),
    )


@pytest.mark.parametrize("snr_db", [-32769, 32768])
def test_flatten_radioml2016_rejects_unrepresentable_snr(snr_db: int) -> None:
    """Reject an SNR outside the returned int16 label type.

    Args:
        snr_db: Out-of-range SNR label.
    """
    dataset = radioml2016.as_radioml2016_dict(
        {("BPSK", snr_db): np.zeros((1, 2, 1), dtype=np.float32)}
    )
    with pytest.raises(ValueError, match="SNR labels must fit in int16"):
        radioml2016.flatten_radioml2016_dataset(dataset)


def test_flatten_radioml2016_rejects_unrepresentable_class_id() -> None:
    """Reject more classes than the returned int16 IDs can represent."""
    samples = np.zeros((1, 2, 1), dtype=np.float32)
    dataset = radioml2016.as_radioml2016_dict(
        {(f"M{index}", 0): samples for index in range(32769)}
    )
    with pytest.raises(ValueError, match="modulation IDs must fit in int16"):
        radioml2016.flatten_radioml2016_dataset(dataset)


@pytest.mark.parametrize(
    "values",
    [
        np.empty((1, 2, 4), dtype=object),
        np.ones((1, 2, 4), dtype=np.complex64),
        np.zeros((1, 2, 4), dtype=[("i", "f4")]),
    ],
)
def test_radioml2016_mapping_requires_real_numeric_arrays(
    values: npt.NDArray[Any],
) -> None:
    """Object, complex, and structured arrays must be rejected.

    Args:
        values: Array with an unsupported dtype.
    """
    with pytest.raises(TypeError, match="real numeric"):
        radioml2016.as_radioml2016_dict({("BPSK", 0): values})


class _CraftedDTypeArray(np.ndarray[Any, Any]):
    """Array that reports a substitute dtype, as an unpickled dtype could."""

    crafted: SimpleNamespace
    """Dtype state supplied by the test."""

    @property
    def dtype(self) -> Any:
        """Return the substitute dtype.

        Returns:
            Object with dtype attributes.
        """
        return self.crafted


@pytest.mark.parametrize(
    "attributes",
    [
        {"subdtype": (np.dtype("O"), (1,))},
        {"hasobject": True},
        {"flags": 1},
    ],
)
def test_radioml2016_mapping_rejects_hidden_object_dtypes(
    attributes: dict[str, object],
) -> None:
    """A numeric kind must not hide subarrays, objects, or flags.

    Args:
        attributes: Dtype attributes that differ from plain `float32`.
    """
    values = np.zeros((1, 2, 4), dtype=np.float32).view(_CraftedDTypeArray)
    plain = {
        "kind": "f",
        "fields": None,
        "subdtype": None,
        "hasobject": False,
        "flags": 0,
    }
    values.crafted = SimpleNamespace(**(plain | attributes))
    with pytest.raises(TypeError, match="real numeric"):
        radioml2016.as_radioml2016_dict({("BPSK", 0): values})
    values.crafted = SimpleNamespace(**plain)
    assert radioml2016.as_radioml2016_dict({("BPSK", 0): values})


def test_numeric_buffer_keeps_byte_order_and_shape() -> None:
    """Restore numeric values from the declared byte order and dimensions."""
    values = np.arange(8, dtype=">i2").reshape(2, 4)
    raw = values.tobytes()
    reader = radioml2016._RestrictedUnpickler(
        io.BytesIO(raw), len(raw), "latin1"
    )
    dtype = radioml2016._DTypeSpec("i2")
    dtype.byteorder = ">"
    actual = reader._array(radioml2016._Tuple((2, 4)), dtype, False, raw)
    assert actual.dtype == values.dtype
    np.testing.assert_array_equal(actual, values)


def test_numeric_fields_advance_the_source_position() -> None:
    """Decode adjacent little-endian fields without losing their boundaries."""
    raw = bytes((2, 1, 7, 0))
    reader = radioml2016._RestrictedUnpickler(
        io.BytesIO(raw), len(raw), "latin1"
    )
    assert reader._uint(2) == 258
    assert reader._uint(2) == 7
