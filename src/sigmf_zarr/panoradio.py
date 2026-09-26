"""Import Panoradio HF NumPy samples and CSV tags into SigMF-Zarr."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sigmf_zarr._import_limits import check_item_bytes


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


__all__ = []
