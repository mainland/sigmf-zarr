"""Tests for Chad Spooner's CSPB dataset importer."""

from __future__ import annotations

import struct
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from sigmf_zarr.cspb import _read_zip_member, load_cspb_truth


def _complex_tim_bytes(
    samples: np.ndarray,
    *,
    byte_order: str = "<",
) -> bytes:
    """Encode complex test samples as ``.tim``.

    Args:
        samples: One-dimensional complex values.
        byte_order: ``struct`` and NumPy byte-order prefix.

    Returns:
        Encoded ``.tim`` bytes.
    """
    values = np.asarray(samples, dtype=np.complex64)
    components = np.empty((values.size * 2,), dtype=f"{byte_order}f4")
    components[0::2] = values.real
    components[1::2] = values.imag
    return (
        struct.pack(f"{byte_order}ii", 2, values.size) + components.tobytes()
    )


def test_load_cspb_ml_truth_file(tmp_path: Path) -> None:
    """The nine-field challenge layout should expose all scalar values.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    path = tmp_path / "signal_record.txt"
    path.write_text(
        "1 bpsk 11 -7.4433467080e-04 9.8977795076e-01 "
        "10 9 7.8834556169e+00 0.0\n",
        encoding="utf-8",
    )

    truth = load_cspb_truth(path)
    record = truth.records[1]
    signal = record.signals[0]

    assert truth.format == "cspb-ml"
    assert signal.modulation == "BPSK"
    assert signal.base_symbol_period == 11
    assert signal.upsample_factor == 10
    assert signal.downsample_factor == 9
    assert signal.symbol_rate == (1 / 11) * (9 / 10)
    assert signal.carrier_offset == -7.4433467080e-04
    assert signal.excess_bandwidth == 9.8977795076e-01
    assert signal.inband_snr_db == 7.8834556169
    assert signal.noise_spectral_density_db == 0.0


@pytest.mark.parametrize(
    ("base_symbol_period", "upsample_factor"),
    [("1e-320", 1), ("1e308", 9_000_000_000_000_000_000)],
    ids=["overflow", "underflow"],
)
def test_load_cspb_truth_requires_finite_positive_derived_symbol_rate(
    tmp_path: Path, base_symbol_period: str, upsample_factor: int
) -> None:
    """Reject rates that overflow or underflow with valid source fields.

    Args:
        tmp_path: Pytest temporary path fixture.
        base_symbol_period: Positive finite base period.
        upsample_factor: Positive upsampling factor.
    """
    path = tmp_path / "truth.txt"
    path.write_text(
        f"1 bpsk {base_symbol_period} 0 .35 {upsample_factor} 1 7.5 0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"Truth line 1.*symbol rate"):
        load_cspb_truth(path)


def test_load_psk_mixtures_single_and_two_signal_truth(tmp_path: Path) -> None:
    """PSK Mixtures rows should decode component modulation metadata.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    path = tmp_path / "PM_truth.txt"
    path.write_text(
        "Index_1 1 1 .25 -.1 3 1 10.0\n"
        "Index_2 2 2 .25 -.1 0 1 10.0\n"
        "Index_60001 1 2 .25 -.1 3 1 10.0 .2 .1 4 2 5.0\n",
        encoding="utf-8",
    )

    truth = load_cspb_truth(path)

    assert truth.format == "psk-mixtures"
    assert truth.records[1].signals[0].modulation == "8PSK"
    assert truth.records[1].signals[0].source_signal_index == 1
    assert truth.records[2].signals[0].modulation == "UNKNOWN-1-0"
    assert tuple(
        signal.modulation for signal in truth.records[60001].signals
    ) == ("8PSK", "16QAM")
    assert tuple(
        signal.source_signal_index for signal in truth.records[60001].signals
    ) == (1, 2)


def test_read_selected_tim_member(tmp_path: Path) -> None:
    """Return the bytes of the selected archive member.

    Args:
        tmp_path: Temporary archive directory.
    """
    path = tmp_path / "batch.zip"
    payload = _complex_tim_bytes(np.array([1 + 2j], dtype=np.complex64))
    with ZipFile(path, "w") as archive:
        archive.writestr("signal.tim", payload)
        archive.writestr("other.tim", b"second")
    with ZipFile(path) as archive:
        assert _read_zip_member(archive, "signal.tim") == payload


@pytest.mark.parametrize(
    "row",
    [
        "0_1 bpsk 11 -.001 .35 1 1 7.5 0.0",
        "\u0661 bpsk 11 -.001 .35 1 1 7.5 0.0",
        "1 bpsk 11 -.001 .35 1_0 1 7.5 0.0",
        "1 bpsk 1_1 -.001 .35 1 1 7.5 0.0",
        "1 bpsk \u0661\u0661 -.001 .35 1 1 7.5 0.0",
        "Index_\u0661 1 1 .25 -.1 3 1 10.0",
        "Index_1 0_1 1 .25 -.1 3 1 10.0",
    ],
    ids=[
        "underscore-index",
        "non-ascii-index",
        "underscore-upsample",
        "underscore-float",
        "non-ascii-float",
        "non-ascii-mixture-index",
        "underscore-mixture-index",
    ],
)
def test_load_cspb_truth_requires_ascii_numbers(
    tmp_path: Path,
    row: str,
) -> None:
    """Reject numbers that only Python's own literal syntax accepts.

    Args:
        tmp_path: Pytest temporary directory.
        row: Truth row with one invalid number.
    """
    path = tmp_path / "truth.txt"
    path.write_text(f"{row}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"Truth line 1|Index_N|layout"):
        load_cspb_truth(path)


@pytest.mark.parametrize(
    "row",
    [
        "1 bpsk 11 -.001 .35 99999999999999999999 1 7.5 0.0",
        "1 bpsk 11 -.001 .35 9223372036854775808 1 7.5 0.0",
        "1 bpsk 11 -.001 .35 1 -9223372036854775809 7.5 0.0",
        "Index_1 1 1 .25 -.1 9223372036854775808 1 10.0",
        "Index_9223372036854775808 1 1 .25 -.1 3 1 10.0",
    ],
    ids=["upsample", "upsample-uint64", "downsample", "variant", "index"],
)
def test_load_cspb_truth_requires_int64_integers(
    tmp_path: Path,
    row: str,
) -> None:
    """Reject integer truth values that an `int64` index cannot hold.

    Args:
        tmp_path: Pytest temporary directory.
        row: Truth row with one out-of-range integer.
    """
    path = tmp_path / "truth.txt"
    path.write_text(f"{row}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="int64 range"):
        load_cspb_truth(path)
