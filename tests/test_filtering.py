"""Filtering semantics and bounded reads over independent snapshots."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pytest

from sigmf_zarr.json import json_object
from sigmf_zarr.store import SigMFRecording, SigMFZarrStore, ZarrFormat


@pytest.fixture(params=[2, 3])
def recording(
    tmp_path: Path, request: pytest.FixtureRequest
) -> SigMFRecording:
    """Create an indexed recording whose JSON deliberately disagrees.

    Args:
        tmp_path: Temporary directory.
        request: Zarr format parameter.

    Returns:
        Five-item test recording.
    """
    store = SigMFZarrStore.create(
        tmp_path / "data.zarr", zarr_format=cast(ZarrFormat, request.param)
    )
    rec = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 8),
        sample_axes=("iq", "time"),
        global_metadata={"test:shared": True},
    )
    rec.append_samples(np.arange(80, dtype=np.float32).reshape(5, 2, 8))
    rec.set_item_metadata(
        [
            {"global": {"test:class": "JSON", "test:keep": i % 2 == 0}}
            for i in range(5)
        ]
    )
    rec.add_index(
        "class",
        [0, 1, 0, 1, 0],
        axis="item",
        field="test:class",
        labels=["BPSK", "QPSK"],
    )
    rec.add_index(
        "quality/snr",
        [-10.0, 0.0, 10.0, 20.0, np.nan],
        axis="item",
        field="test:snr",
    )
    return rec


def test_metadata_batch_preserves_order_and_independence(
    recording: SigMFRecording,
) -> None:
    """Batched resolution preserves duplicates without sharing mutable JSON.

    Args:
        recording: Indexed recording with independent item metadata.
    """
    rec = recording
    values = rec.resolved_item_metadata_batch([2, 0, 0, -3])
    assert values[1] == rec.resolved_item_metadata(0)
    assert values[0] == values[3]
    changed = values[1]["global"]
    assert isinstance(changed, dict)
    changed["test:class"] = "changed"
    unchanged = json_object(values[2]["global"], name="global")
    assert unchanged["test:class"] == "JSON"
    assert rec.resolved_item_metadata_batch([]) == []
    for positions in ([True], [1.5]):
        with pytest.raises(TypeError):
            rec.resolved_item_metadata_batch(positions)  # type: ignore[arg-type]
    with pytest.raises(IndexError):
        rec.resolved_item_metadata_batch([5])
