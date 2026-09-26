"""Dense tensor loading, independent indexes, and process-owned handles."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sigmf_zarr import SigMFZarrStore

# Core installations must remain usable without the optional dependency.
pytest.importorskip("torch")

from sigmf_zarr.pytorch import (
    RecordingDataset,
)


def test_unsplit_selection_does_not_allocate_per_item(tmp_path: Path) -> None:
    """A large declared item count must not allocate one integer per item.

    Args:
        tmp_path: Temporary directory.
    """
    path = tmp_path / "data.zarr"
    store = SigMFZarrStore.create(path)
    recording = store.recordings.create(
        "rec", batched=True, sample_shape=(2, 1), sample_axes=("iq", "time")
    )
    recording.append_samples(np.ones((1, 2, 1), dtype=np.float32))
    store.close()
    # Declare 2**40 items in a store that holds one. An eager selection would
    # need 8 TiB.
    document = path / "recordings" / "rec" / "samples" / "zarr.json"
    metadata = json.loads(document.read_text())
    metadata["shape"][0] = 2**40
    document.write_text(json.dumps(metadata))
    dataset = RecordingDataset(
        path, recording_name="rec", targets={}, split=None
    )
    assert len(dataset) == 2**40
    assert dataset._source_index(-1) == 2**40 - 1
    with pytest.raises(IndexError):
        dataset._source_index(2**40)


def test_base_import_without_torch() -> None:
    """Keep core import independent of the optional PyTorch module."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import sigmf_zarr; assert 'torch' not in sys.modules",
        ],
        check=True,
    )
