"""Export preserves values or rejects an incompatible declared encoding."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from sigmf_zarr.sigmf import export_sigmf
from sigmf_zarr.store import SigMFZarrStore, ZarrFormat


def test_exact_integer_encoding_from_float_components(tmp_path: Path) -> None:
    """Allow a different memory dtype when values are exactly representable.

    Args:
        tmp_path: Temporary directory.
    """
    values = np.array([-128.0, -0.0, 127.0])
    with SigMFZarrStore.create(tmp_path / "source.zarr") as store:
        recording = store.recordings.create(
            "rec",
            sample_dtype="f8",
            sample_shape=(3,),
            sample_axes=("time",),
            global_metadata={"core:datatype": "ri8"},
        )
        with recording.mutate_samples() as destination:
            destination[:] = values
        output = export_sigmf(store, "rec", tmp_path / "out")
        assert output.with_suffix(".sigmf-data").read_bytes() == bytes(
            [128, 0, 127]
        )


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    ("datatype", "integer_dtype", "iq_axis"),
    [("cf64_be", "i8", 0), ("cf32_le", "u8", 1)],
)
def test_integer_iq_export_checks_original_components(
    tmp_path: Path,
    zarr_format: ZarrFormat,
    datatype: str,
    integer_dtype: str,
    iq_axis: int,
) -> None:
    """Both I/Q components must survive conversion to the declared encoding.

    Args:
        tmp_path: Temporary recording and export directory.
        zarr_format: Physical store format.
        datatype: Declared standard SigMF datatype.
        integer_dtype: Stored I/Q plane dtype.
        iq_axis: Axis of the stored I/Q components.
    """
    exact = 2**53
    pair = np.array([[exact, exact]], dtype=integer_dtype)
    axes = ("iq", "time") if iq_axis == 0 else ("time", "iq")
    with SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    ) as store:
        values = np.moveaxis(pair, 1, iq_axis)
        recording = store.recordings.create(
            "rec",
            sample_shape=values.shape,
            sample_axes=axes,
            sample_dtype=values.dtype,
            global_metadata={"core:datatype": datatype},
        )
        recording.set_samples(values)
        output = export_sigmf(store, "rec", tmp_path / "exact")
        wire_dtype = ">f8" if datatype == "cf64_be" else "<f4"
        assert (
            output.with_suffix(".sigmf-data").read_bytes()
            == pair.astype(wire_dtype).tobytes()
        )

        for component in (0, 1):
            pair[0, component] += 1
            recording.set_samples(values)
            with pytest.raises(ValueError, match="losslessly"):
                recording.calculate_sha512()
            with pytest.raises(ValueError, match="losslessly"):
                export_sigmf(store, "rec", tmp_path / "inexact")
            assert not (tmp_path / "inexact.sigmf-data").exists()
            pair[0, component] -= 1


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("datatype", ["ru8", "ri16_be", "cu8", "ci16_be"])
def test_boolean_samples_export_as_integer_components(
    tmp_path: Path, zarr_format: ZarrFormat, datatype: str
) -> None:
    """Encode logical Boolean values independently of their backing bytes.

    Args:
        tmp_path: Temporary store and SigMF output directory.
        zarr_format: Physical format of the source store.
        datatype: Requested integer wire encoding.
    """
    planes = np.array([[0, 1, 255], [17, 0, 1]], dtype="u1").view("?")
    axes: tuple[str, ...]
    if datatype.startswith("c"):
        values, axes = planes, ("iq", "time")
        components = [0, 1, 1, 0, 1, 1]
    else:
        values, axes = planes[0], ("time",)
        components = [0, 1, 1]
    expected = np.array(
        components, dtype=">i2" if datatype.endswith("_be") else "u1"
    ).tobytes()
    with SigMFZarrStore.create(
        tmp_path / "source.zarr", zarr_format=zarr_format
    ) as store:
        recording = store.recordings.create(
            "rec",
            sample_shape=values.shape,
            sample_axes=axes,
            sample_dtype=values.dtype,
            global_metadata={"core:datatype": datatype},
        )
        recording.set_samples(values)
        assert (
            recording.calculate_sha512()
            == hashlib.sha512(expected).hexdigest()
        )
        output = export_sigmf(store, "rec", tmp_path / "boolean")
        assert output.with_suffix(".sigmf-data").read_bytes() == expected
