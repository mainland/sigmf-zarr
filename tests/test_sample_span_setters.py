"""Creation and setters reject metadata that export would refuse."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sigmf_zarr.json import JSONObject
from sigmf_zarr.store import SigMFZarrStore, ZarrFormat
from sigmf_zarr.validation import validate_store
from tests.testdata import plant_metadata


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    ("global_metadata", "captures", "annotations", "message"),
    [
        (
            {},
            [{"core:sample_start": 0.0}],
            [],
            "field 'core:sample_start' must be an integer",
        ),
        (
            {"core:offset": 0.0},
            [],
            [],
            "'core:offset' must be an integer",
        ),
        (
            {},
            [{"core:sample_start": 9}],
            [],
            "capture 0 starts at sample 9, outside sample range 0..8",
        ),
        (
            {},
            [{"core:sample_start": 0, "core:sample_count": 4}],
            [],
            "Capture metadata describes 4 samples",
        ),
        (
            {},
            [],
            [{"core:sample_start": 6, "core:sample_count": 4}],
            "annotation 0 ends at sample 10, beyond sample end 8",
        ),
        (
            {"core:sha512": "a" * 128 + "junk"},
            [],
            [],
            "128 hexadecimal digits",
        ),
    ],
)
def test_creation_rejects_invalid_metadata(
    tmp_path: Path,
    zarr_format: ZarrFormat,
    global_metadata: JSONObject,
    captures: list[JSONObject],
    annotations: list[JSONObject],
    message: str,
) -> None:
    """Reject metadata that validation would report and keep the name free.

    Args:
        tmp_path: Temporary directory.
        zarr_format: Physical Zarr format.
        global_metadata: Global metadata to create with.
        captures: Captures to create with.
        annotations: Annotations to create with.
        message: Expected part of the error message.
    """
    path = tmp_path / "store.zarr"
    with SigMFZarrStore.create(path, zarr_format=zarr_format) as store:
        with pytest.raises(ValueError, match=message):
            store.recordings.create(
                "rec",
                sample_shape=(8,),
                sample_axes=("time",),
                global_metadata=global_metadata,
                captures=captures,
                annotations=annotations,
            )
        assert "rec" not in store.recordings
        store.recordings.create("rec", sample_shape=(8,))
    assert validate_store(path).valid


def test_creation_checks_shared_fields_of_batched_recording(
    tmp_path: Path,
) -> None:
    """Check integer starts of a batched recording but not time bounds.

    Args:
        tmp_path: Temporary directory.
    """
    with SigMFZarrStore.create(tmp_path / "store.zarr") as store:
        with pytest.raises(ValueError, match="must be an integer"):
            store.recordings.create(
                "bad",
                batched=True,
                sample_shape=(8,),
                captures=[{"core:sample_start": 0.0}],
            )
        store.recordings.create(
            "ok",
            batched=True,
            sample_shape=(8,),
            captures=[{"core:sample_start": 0}, {"core:sample_start": 100}],
        )


def test_sha512_must_be_exactly_128_hexadecimal_digits(tmp_path: Path) -> None:
    """Reject a digest followed by text and accept a bare digest.

    Args:
        tmp_path: Temporary directory.
    """
    with SigMFZarrStore.create(tmp_path / "store.zarr") as store:
        recording = store.recordings.create("rec", sample_shape=(4,))
        with pytest.raises(ValueError, match="128 hexadecimal digits"):
            recording.set_global_field("core:sha512", "a" * 128 + "junk")
        assert "core:sha512" not in recording.global_metadata
        recording.set_global_field("core:sha512", "A" * 128)


def test_integrity_writers_work_on_an_invalid_recording(
    tmp_path: Path,
) -> None:
    """Keep `update_sha512` and `clear_sha512` usable for repair.

    Args:
        tmp_path: Temporary directory.
    """
    with SigMFZarrStore.create(tmp_path / "store.zarr") as store:
        recording = store.recordings.create("rec", sample_shape=(4,))
        recording.set_samples(np.zeros(4, dtype=np.float32))
        plant_metadata(recording, captures=[{"core:sample_start": 99}])
        digest = recording.update_sha512()
        assert recording.global_metadata["core:sha512"] == digest
        recording.clear_sha512()
        assert "core:sha512" not in recording.global_metadata


def test_offset_change_rechecks_stored_spans(tmp_path: Path) -> None:
    """Reject an offset that leaves a stored span outside the samples.

    Args:
        tmp_path: Temporary directory.
    """
    with SigMFZarrStore.create(tmp_path / "store.zarr") as store:
        recording = store.recordings.create(
            "rec",
            sample_shape=(8,),
            sample_axes=("time",),
            annotations=[{"core:sample_start": 2, "core:sample_count": 2}],
        )
        with pytest.raises(ValueError, match="annotation 0 starts at sample"):
            recording.set_global_field("core:offset", 4)
        assert "core:offset" not in recording.global_metadata
        recording.set_global_field("core:offset", 2)
        assert recording.global_metadata["core:offset"] == 2


def test_item_metadata_rejects_spans_outside_the_item(tmp_path: Path) -> None:
    """Reject per-item annotations and counts beyond the time length.

    Args:
        tmp_path: Temporary directory.
    """
    with SigMFZarrStore.create(tmp_path / "store.zarr") as store:
        recording = store.recordings.create(
            "rec", batched=True, sample_shape=(8,), sample_axes=("time",)
        )
        recording.append_samples(np.zeros((2, 8), dtype=np.float32))
        with pytest.raises(ValueError, match="annotation 0 ends at sample"):
            recording.set_item_metadata_entry(
                0,
                {
                    "annotations": [
                        {"core:sample_start": 6, "core:sample_count": 4}
                    ]
                },
            )
        with pytest.raises(ValueError, match="capture 0 ends at sample"):
            recording.set_item_metadata_entry(
                1,
                {
                    "captures": [
                        {"core:sample_start": 0, "core:sample_count": 9}
                    ]
                },
            )
        with pytest.raises(ValueError, match="annotation 0 ends at sample"):
            recording.append_samples(
                np.zeros((1, 8), dtype=np.float32),
                item_metadata=[
                    {
                        "annotations": [
                            {"core:sample_start": 0, "core:sample_count": 9}
                        ]
                    }
                ],
            )
        assert len(recording) == 2
        recording.set_item_metadata_entry(
            0,
            {
                "annotations": [
                    {"core:sample_start": 6, "core:sample_count": 2}
                ]
            },
        )
