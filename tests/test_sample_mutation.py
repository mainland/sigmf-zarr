"""Regression tests for sample mutation preflight validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from zarr.core.buffer import Buffer

from sigmf_zarr.json import JSONObject
from sigmf_zarr.store import SigMFZarrStore, ZarrFormat, _recording
from sigmf_zarr.store._transaction import retained_backup_directory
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


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("operation", ["samples", "datatype"])
def test_item_sha512_invalidation(
    tmp_path: Path, zarr_format: ZarrFormat, operation: str
) -> None:
    """Clear digests affected by raw sample writes or a shared encoding change.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        operation: Mutation that may change the exported item bytes.
    """
    samples = np.arange(1, 5, dtype="<f4")
    digest = hashlib.sha512(samples.tobytes()).hexdigest()
    item: JSONObject = {
        "global": {"test:source": "receiver"},
        "captures": [{"core:sample_start": 0}],
        "annotations": [{"core:sample_start": 1, "core:sample_count": 2}],
    }
    local_datatype: JSONObject = {
        "global": {"core:datatype": "rf32_le", "core:sha512": digest}
    }
    undigested: JSONObject = {"global": {"test:source": "other"}}
    with SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    ) as store:
        recording = store.recordings.create(
            "rec",
            batched=True,
            sample_shape=(4,),
            sample_axes=("time",),
            sample_chunks=(1, 4),
            global_metadata={"core:datatype": "rf32_le"},
        )
        # Create one entry first to exercise the chunk boundary on append.
        recording.append_samples(
            samples[np.newaxis],
            item_metadata=[
                {
                    **item,
                    "global": {
                        "test:source": "receiver",
                        "core:sha512": digest,
                    },
                }
            ],
        )
        recording.append_samples(
            np.stack([samples, samples]),
            item_metadata=[local_datatype, undigested],
        )
        assert recording.item_metadata_array.chunks == (1,)
        store.update_integrity()
        assert validate_store(store).valid
        unchanged = recording.item_metadata_array[2]

        if operation == "samples":
            with recording.mutate_samples() as writable:
                assert recording.get_item_metadata(0) == item
                assert recording.get_item_metadata(1) == {
                    "global": {"core:datatype": "rf32_le"}
                }
                writable[0, 0] = 10
            assert recording.sample_sha512 is None
        else:
            recording.set_global_field("core:datatype", "rf32_be")
            assert recording.get_item_metadata(1) == local_datatype
            assert recording.sample_sha512 is not None

        assert recording.get_item_metadata(0) == item
        assert recording.item_metadata_array[2] == unchanged
        assert recording.metadata_sha512 is None
        assert validate_store(store).valid


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    ("operation", "failure"),
    [
        ("samples", "malformed"),
        ("samples", "chunk-write"),
        ("datatype", "malformed"),
        ("datatype", "chunk-write"),
        ("datatype", "attrs-write"),
        ("datatype", "rollback"),
    ],
)
def test_failed_item_digest_invalidation_is_rolled_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    zarr_format: ZarrFormat,
    operation: Literal["samples", "datatype"],
    failure: Literal["malformed", "chunk-write", "attrs-write", "rollback"],
) -> None:
    """A preflight or write error preserves item metadata and digests.

    Args:
        tmp_path: Pytest temporary path fixture.
        monkeypatch: Backend failure injection.
        zarr_format: Physical Zarr format.
        operation: Mutation that requires digest invalidation.
        failure: Invalid metadata or backend error during publication.
    """
    samples = np.arange(1, 5, dtype="<f4")
    digest = hashlib.sha512(samples.tobytes()).hexdigest()
    bundle: JSONObject = {"global": {"core:sha512": digest, "test:x": 1}}
    with SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    ) as store:
        recording = store.recordings.create(
            "rec",
            batched=True,
            sample_shape=(4,),
            sample_axes=("time",),
            sample_chunks=(1, 4),
            global_metadata={"core:datatype": "rf32_le"},
        )
        for _ in range(2):
            recording.append_samples(
                samples[np.newaxis], item_metadata=[bundle]
            )
        store.update_integrity()
        assert validate_store(store).valid

        array = recording._item_metadata_array
        assert array.chunks == (1,)
        if failure == "malformed":
            array[1] = "{"
        original_entries = np.asarray(array[:], dtype=object).tolist()
        original_metadata = recording._raw_group.attrs.asdict()
        original_root = store._refresh_root().attrs.asdict()

        backend = store._group.store
        original_set = backend.set
        writes: list[str] = []
        second_chunk = array.path + ("/c/1" if zarr_format == 3 else "/1")
        attrs_key = recording._raw_group.path + (
            "/zarr.json" if zarr_format == 3 else "/.zattrs"
        )

        async def fail_write(key: str, value: Buffer) -> None:
            """Inject a failure after a matching object reaches storage.

            Args:
                key: Object key.
                value: Encoded object bytes.

            Raises:
                OSError: After the selected metadata write reaches storage.
            """
            await original_set(key, value)
            writes.append(key)
            if key == second_chunk and (
                failure == "rollback"
                or (failure == "chunk-write" and writes.count(key) == 1)
            ):
                raise OSError("second item metadata write failed")
            if (
                failure == "attrs-write"
                and key == attrs_key
                and writes.count(key) == 2
            ):
                raise OSError("shared metadata write failed")

        monkeypatch.setattr(backend, "set", fail_write)
        monkeypatch.setattr(
            _recording,
            "retained_backup_directory",
            lambda _: retained_backup_directory(tmp_path),
            raising=False,
        )
        messages = {
            "malformed": r"stored item_metadata.*valid JSON",
            "chunk-write": "second item metadata write",
            "attrs-write": "shared metadata write",
            "rollback": "Rollback failed",
        }
        error = ValueError if failure == "malformed" else OSError

        def mutate() -> None:
            """Exercise the setter or attempt writable sample access."""
            if operation == "samples":
                with recording.mutate_samples():
                    pytest.fail("Writable samples were exposed")
            else:
                recording.set_global_field("core:datatype", "rf32_be")

        with pytest.raises(error, match=messages[failure]) as caught:
            mutate()

        if failure == "rollback":
            (backup,) = tmp_path.glob(".sigmf-zarr-backup-*")
            assert str(backup) in str(caught.value)
            entries = (backup / "item-metadata.jsonl").read_text(
                encoding="ascii"
            )
            assert [json.loads(line)[1] for line in entries.splitlines()] == [
                [entry] for entry in original_entries
            ]
            attrs = json.loads(
                (backup / "parent-attributes.json").read_text(encoding="ascii")
            )
            assert attrs == {
                recording._raw_group.path: original_metadata,
                "": original_root,
            }
            return

        assert not list(tmp_path.glob(".sigmf-zarr-backup-*"))
        assert np.asarray(array[:], dtype=object).tolist() == original_entries
        assert recording._raw_group.attrs.asdict() == original_metadata
        assert store._refresh_root().attrs.asdict() == original_root
        if failure == "malformed":
            assert writes == []
        else:
            assert writes.count(second_chunk) == 2
            assert validate_store(store, require_integrity=True).valid
