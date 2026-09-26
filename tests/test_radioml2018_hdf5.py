"""RadioML 2018 import reads untrusted HDF5 files with bounded memory."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

import sigmf_zarr._hdf5 as hdf5
from sigmf_zarr._import_limits import IMPORT_BATCH_BYTES, batch_items
from sigmf_zarr.radioml2018 import load_modulation_classes


@pytest.mark.parametrize("size", [1, 2, 359, 360, 361, 721, 3_000_001])
@pytest.mark.parametrize("fill", ["random", "ones"])
def test_fletcher32_matches_hdf5(tmp_path: Path, size: int, fill: str) -> None:
    """Compute the checksum that HDF5 stores, for odd and long inputs.

    Args:
        tmp_path: Pytest temporary path fixture.
        size: Chunk size in bytes.
        fill: Chunk contents.
    """
    data = (
        np.random.default_rng(size).integers(0, 256, size, dtype=np.uint8)
        if fill == "random"
        else np.full(size, 0xFF, dtype=np.uint8)
    )
    with h5py.File(tmp_path / "checksum.h5", "w") as source:
        dataset = source.create_dataset(
            "data", data=data, chunks=(size,), fletcher32=True
        )
        _mask, chunk = dataset.id.read_direct_chunk((0,))

    assert hdf5.fletcher32(chunk[:-4]) == int.from_bytes(chunk[-4:], "little")


def test_batch_respects_byte_and_item_limits() -> None:
    """Apply both bounds while allowing at least one item per read."""
    assert batch_items(1, 3) == 3
    assert batch_items(IMPORT_BATCH_BYTES, 3) == 1


def test_modulation_class_order(tmp_path: Path) -> None:
    """Preserve the source class order when reading the label table.

    Args:
        tmp_path: Temporary class list directory.
    """
    names = tmp_path / "classes.json"
    names.write_text('["QPSK", "BPSK"]')
    assert list(load_modulation_classes(names)) == ["QPSK", "BPSK"]


def test_radioml2018_rejects_empty_class_names(tmp_path: Path) -> None:
    """Reject empty class names in a class file.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    classes = ["", "A"]
    classes_path = tmp_path / "classes.json"
    classes_path.write_text(json.dumps(classes), encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty names"):
        load_modulation_classes(classes_path)

    classes = [f"C{index}" for index in range(32769)]
    classes_path = tmp_path / "classes.json"
    classes_path.write_text(json.dumps(classes), encoding="utf-8")
    with pytest.raises(ValueError, match="at most 32768"):
        load_modulation_classes(classes_path)
