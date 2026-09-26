"""Integration and validation tests for Panoradio dataset imports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

from sigmf_zarr.panoradio import _load_panoradio_samples, _load_panoradio_tags


def _write_source(
    directory: Path,
    *,
    dtype: str = "<c8",
) -> tuple[Path, Path, npt.NDArray[np.complexfloating]]:
    """Create samples and shuffled tags without external dataset files.

    Args:
        directory: Directory for the NumPy and CSV files.
        dtype: Complex NumPy dtype, including source byte order.

    Returns:
        Source path, tags path, and source samples in original item order.
    """
    components = np.arange(20, dtype=np.float64).reshape(5, 4)
    samples = (components + 2.0**-35 + 1j * (-components - 2.0**-36)).astype(
        dtype
    )
    source = directory / "Panoradio.small.npy"
    np.save(source, samples)
    tags = directory / "tags.csv"
    tags.write_text(
        "idx, mode, snr\n"
        "3, AM, -32768\n"
        "1, psk31, 0\n"
        "4, USB, 32767\n"
        "0, USB, 12\n"
        "2, AM, -8\n",
        encoding="ascii",
    )
    return source, tags, samples


def test_panoradio_memory_maps_samples_read_only(tmp_path: Path) -> None:
    """Load source samples through a read-only NumPy memory map.

    Args:
        tmp_path: Pytest temporary directory.
    """
    source, _, expected = _write_source(tmp_path)

    samples = _load_panoradio_samples(source)

    assert isinstance(samples, np.memmap)
    assert not samples.flags.writeable
    np.testing.assert_array_equal(samples, expected)


def test_tag_rows_follow_original_positions(tmp_path: Path) -> None:
    """Use each source index when aligning labels and SNR.

    Args:
        tmp_path: Temporary directory for the CSV input.
    """
    path = tmp_path / "tags.csv"
    path.write_text("idx,mode,snr\n1,BPSK,4\n0,QPSK,-2\n")
    labels, modes, snr = _load_panoradio_tags(path, 2)
    assert [labels[value] for value in modes] == ["QPSK", "BPSK"]
    assert snr.tolist() == [-2, 4]
