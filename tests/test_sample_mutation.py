"""Regression tests for sample mutation preflight validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sigmf_zarr.json import JSONObject
from sigmf_zarr.store import SigMFZarrStore, ZarrFormat
from sigmf_zarr.validation import validate_store


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("replacement", [["bad"], []])
def test_rejected_sample_replacement_preserves_recording(
    tmp_path: Path,
    zarr_format: ZarrFormat,
    replacement: list[Any],
) -> None:
    """Rejected replacements must preserve samples, metadata, and hashes.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        replacement: Invalid replacement sample values.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    recording = store.recordings.create(
        "rec",
        sample_shape=(4,),
        sample_axes=("time",),
        global_metadata={"core:datatype": "rf32_le"},
    )
    original = np.arange(4, dtype=np.float32)
    recording.set_samples(original)
    recording.add_index("quality", original, axis="time", field="test:quality")
    store.update_integrity()
    metadata = recording.metadata()

    with pytest.raises(ValueError, match=r"must be numeric|at least one"):
        recording.set_samples(replacement)

    np.testing.assert_array_equal(recording.samples[:], original)
    np.testing.assert_array_equal(recording.index("quality")[:], original)
    assert recording.metadata() == metadata
    assert store.verify_integrity()
    assert store.recordings.open("rec").sample_shape == (4,)


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("section", ["annotations", "captures"])
def test_sample_replacement_rejects_shrink_past_metadata(
    tmp_path: Path, zarr_format: ZarrFormat, section: str
) -> None:
    """Reject a shorter time axis that would exclude sample metadata.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        section: Metadata section with an entry beyond the proposed extent.
    """
    with SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    ) as store:
        recording = store.recordings.create(
            "rec",
            sample_shape=(8,),
            sample_axes=("time",),
            captures=[{"core:sample_start": 7}]
            if section == "captures"
            else [],
            annotations=(
                [{"core:sample_start": 7, "core:sample_count": 1}]
                if section == "annotations"
                else []
            ),
        )
        original = np.arange(8, dtype=np.float32)
        recording.set_samples(original)
        recording.add_index(
            "quality", original, axis="time", field="test:quality"
        )
        store.update_integrity()
        metadata = recording.metadata()
        assert validate_store(store).valid

        entry = "annotation" if section == "annotations" else "capture"
        with pytest.raises(ValueError, match=rf"{entry} 0 starts at sample 7"):
            recording.set_samples(np.zeros(4, dtype=np.float32))

        reopened = store.recordings.open("rec")
        assert reopened.sample_shape == (8,)
        np.testing.assert_array_equal(reopened.samples[:], original)
        np.testing.assert_array_equal(reopened.index("quality")[:], original)
        assert reopened.metadata() == metadata
        assert store.verify_integrity()


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("time_length", [4, 12])
def test_sample_replacement_accepts_valid_time_length(
    tmp_path: Path, zarr_format: ZarrFormat, time_length: int
) -> None:
    """Allow length changes that preserve valid capture and annotation spans.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        time_length: New time length in samples.
    """
    with SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    ) as store:
        captures: list[JSONObject] = [{"core:sample_start": 12}]
        annotations: list[JSONObject] = [
            {"core:sample_start": 12, "core:sample_count": 2}
        ]
        recording = store.recordings.create(
            "rec",
            sample_shape=(8,),
            sample_axes=("time",),
            global_metadata={"core:offset": 10},
            captures=captures,
            annotations=annotations,
        )
        replacement = np.arange(time_length, dtype=np.float32)
        recording.set_samples(replacement)

        reopened = store.recordings.open("rec")
        assert reopened.sample_shape == (time_length,)
        np.testing.assert_array_equal(reopened.samples[:], replacement)
        assert reopened.captures == captures
        assert reopened.annotations == annotations
        assert validate_store(store).valid


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("invalid_field", ["samples", "capture"])
def test_rejected_sample_append_preserves_recording(
    tmp_path: Path,
    zarr_format: ZarrFormat,
    batched: bool,
    invalid_field: str,
) -> None:
    """Invalid append values must be rejected before resizing storage.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        batched: Whether appends extend the item axis.
        invalid_field: Append input containing an invalid value.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    recording = store.recordings.create(
        "rec",
        batched=batched,
        sample_shape=(4,),
        sample_axes=("time",),
        global_metadata={"core:datatype": "rf32_le"},
    )
    original = np.arange(4, dtype=np.float32)
    if batched:
        recording.append_samples(
            original.reshape(1, 4), item_metadata=[{"global": {"test:x": 1}}]
        )
    else:
        recording.set_samples(original)
    recording.add_index(
        "quality",
        np.arange(len(recording) if batched else 4),
        axis="item" if batched else "time",
        field="test:quality",
    )
    store.update_integrity()
    original_samples = recording.samples[:]
    metadata = recording.metadata()
    appended = np.full(
        (1, 4) if batched else (1,),
        "bad" if invalid_field == "samples" else 1.0,
    )
    capture = {"test:value": object()} if invalid_field == "capture" else None

    with pytest.raises(ValueError, match=r"must be numeric|only JSON values"):
        recording.append_samples(appended, capture=capture)  # type: ignore[arg-type]

    np.testing.assert_array_equal(recording.samples[:], original_samples)
    assert recording.metadata() == metadata
    assert store.verify_integrity()
    if batched:
        assert recording.item_metadata_array.shape == (1,)
        assert recording.get_item_metadata(0) == {"global": {"test:x": 1}}


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_rejected_item_metadata_preserves_batch(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Per-item metadata validation must precede sample mutation.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    recording = store.recordings.create("rec", batched=True, sample_shape=(4,))
    recording.append_samples(np.ones((1, 4)), item_metadata=[None])
    store.update_integrity()
    metadata = recording.metadata()

    with pytest.raises(ValueError, match="unsupported keys"):
        recording.append_samples(
            np.zeros((1, 4)), item_metadata=[{"unsupported": True}]
        )

    np.testing.assert_array_equal(recording.samples[:], np.ones((1, 4)))
    assert recording.item_metadata_array.shape == (1,)
    assert recording.metadata() == metadata
    assert store.verify_integrity()
