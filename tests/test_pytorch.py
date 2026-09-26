"""Dense tensor loading, independent indexes, and process-owned handles."""

from __future__ import annotations

import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from sigmf_zarr import SigMFRecording, SigMFZarrStore
from sigmf_zarr.store import ZarrFormat
from tests.chunk_reads import count_chunk_reads

# Core installations must remain usable without the optional dependency.
pytest.importorskip("torch")
import torch

from sigmf_zarr.pytorch import (
    RecordingDataset,
    _tensor_dtype,
)


@pytest.fixture(params=[2, 3])
def source(
    tmp_path: Path, request: pytest.FixtureRequest
) -> tuple[Path, SigMFRecording]:
    """Create chunked samples, independent target indexes, and named splits.

    Args:
        tmp_path: Temporary store directory.
        request: Physical Zarr format parameter.

    Returns:
        Store path and writable source recording.
    """
    path = tmp_path / "data.zarr"
    store = SigMFZarrStore.create(
        path, zarr_format=cast(ZarrFormat, request.param)
    )
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
        sample_axes=("iq", "time"),
        sample_dtype=">f4",
        sample_chunks=(2, 2, 4),
        sample_shards=(4, 2, 4) if request.param == 3 else None,
        global_metadata={"example:shared": "yes"},
    )
    recording.append_samples(np.arange(48, dtype=np.float32).reshape(6, 2, 4))
    recording.add_index(
        "class",
        np.array([0, 1, 0, 1, 0, 1], dtype=np.uint8),
        axis="item",
        field="example:class",
        labels=["A", "B"],
    )
    recording.add_index(
        "snr", np.arange(6, dtype=">i2"), axis="item", field="example:snr"
    )
    recording.add_index(
        "session", [0, 0, 1, 1, 2, 2], axis="item", field="example:session"
    )
    recording.add_split(
        "split",
        [0, 0, 1, 1, 2, 2],
        labels=["train", "validation", "test"],
        group_index="session",
    )
    recording.set_item_metadata([{"global": {"example:class": "JSON"}}] * 6)
    return path, recording


def _dataset(path: str | Path, **kwargs: Any) -> RecordingDataset:
    """Open standard test targets with overridable explicit options.

    Args:
        path: Source store path.
        **kwargs: Constructor overrides.

    Returns:
        Configured dataset.
    """
    options: dict[str, Any] = {
        "recording_name": "rec",
        "targets": {"class": "class", "snr": "snr"},
        "split": None,
    }
    options.update(kwargs)
    return RecordingDataset(path, **options)


def test_remote_fork_guard_without_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fork-started process must not open its own remote dataset.

    The guard is not limited to `DataLoader` workers, so the error must not
    describe it as a loader setting only.

    Args:
        monkeypatch: Process-context overrides.
    """
    monkeypatch.setattr(mp, "parent_process", lambda: object())
    monkeypatch.setattr(mp, "get_start_method", lambda: "fork")
    with pytest.raises(
        RuntimeError,
        match=r"cannot be read in a child process started by fork\. Use the "
        r"'spawn' or 'forkserver' start method",
    ):
        _dataset("s3://example/data.zarr")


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


def test_split_selection_decodes_each_chunk_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A split chunk longer than one read batch must be decoded once.

    Args:
        tmp_path: Temporary directory.
        monkeypatch: Patch fixture.
    """
    path = tmp_path / "data.zarr"
    store = SigMFZarrStore.create(path)
    recording = store.recordings.create(
        "rec", batched=True, sample_shape=(2, 1), sample_axes=("iq", "time")
    )
    items = 140_000
    recording.append_samples(np.zeros((items, 2, 1), dtype=np.float32))
    assignments = np.arange(items) % 2
    recording.add_split(
        "split", assignments, labels=["train", "test"], chunks=(items,)
    )
    store.close()
    reads = count_chunk_reads(monkeypatch)
    dataset = RecordingDataset(
        path, recording_name="rec", targets={}, split=("split", "test")
    )
    assert len(dataset) == items // 2
    assert [n for k, n in reads.items() if "/indexes/split/" in k] == [1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"targets": {"x": "absent"}},
        {"targets": {"": "class"}},
        {"split": ("split", "absent")},
        {"split": ("split", [])},
        {"split": "train"},
        {"item_target_transforms": {"absent": torch.clone}},
        {"storage_options": {"client": object()}},
    ],
)
def test_reject_invalid_configuration(
    source: tuple[Path, SigMFRecording], kwargs: dict[str, Any]
) -> None:
    """Reject unsupported selections before exposing items.

    Args:
        source: Example store and recording.
        kwargs: Malformed constructor options.
    """
    with pytest.raises((ValueError, TypeError, KeyError)):
        _dataset(source[0], **kwargs)


@pytest.mark.parametrize(
    "attributes",
    [
        {"validity": "mask"},
        {"labels": ["A", "A"]},
        {"labels": [1, 2]},
        {"labels": []},
    ],
)
def test_reject_target_descriptors(
    source: tuple[Path, SigMFRecording], attributes: dict[str, Any]
) -> None:
    """Reject nullable and malformed lookup descriptors.

    Validation does not scan index values.

    Args:
        source: Example store and recording.
        attributes: Invalid target attributes.
    """
    path, recording = source
    recording._raw_group["indexes/class"].attrs.update(attributes)
    with pytest.raises(
        ValueError, match=r"Nullable item targets|Target labels"
    ):
        _dataset(path)


def test_unsupported_layout_and_dtype(tmp_path: Path) -> None:
    """Reject continuous recordings and NumPy types without tensor mappings.

    Args:
        tmp_path: Temporary store directory.
    """
    path = tmp_path / "continuous.zarr"
    SigMFZarrStore.create(path).recordings.create("rec", sample_shape=(4,))
    with pytest.raises(ValueError, match="batched"):
        _dataset(path, targets={})
    for dtype in ["U8", "O", "datetime64[ns]", "V8"]:
        with pytest.raises(ValueError, match="Unsupported tensor dtype"):
            _tensor_dtype(np.dtype(dtype))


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
