"""Managed writes check metadata against the samples they will describe."""

from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from sigmf_zarr.json import JSONObject
from sigmf_zarr.store import SigMFZarrStore, ZarrFormat
from sigmf_zarr.validation import validate_store


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("argument", ["item_metadata", "item_captures"])
@pytest.mark.parametrize("valid", [True, False])
def test_append_checks_absolute_item_position(
    tmp_path: Path,
    zarr_format: ZarrFormat,
    argument: Literal["item_metadata", "item_captures"],
    valid: bool,
) -> None:
    """An appended item's captures inherit defaults at its absolute index.

    Args:
        tmp_path: Temporary directory.
        zarr_format: Physical Zarr format.
        argument: Argument supplying the appended item's local captures.
        valid: Whether the inherited count fits at the local start.
    """
    path = tmp_path / "store.zarr"
    counts = (8, 4) if valid else (4, 8)
    local: list[JSONObject] = [{"core:sample_start": 4}]
    with SigMFZarrStore.create(path, zarr_format=zarr_format) as store:
        recording = store.recordings.create(
            "rec",
            batched=True,
            sample_shape=(8,),
            sample_axes=("time",),
            captures=[
                {"core:sample_start": item, "core:sample_count": count}
                for item, count in enumerate(counts)
            ],
        )
        initial = np.arange(16, dtype=np.float32).reshape(2, 8)
        recording.append_samples(
            initial,
            item_captures=[local if count == 4 else None for count in counts],
        )
        store.update_integrity()
        before = recording.metadata()

        def append() -> None:
            samples = np.ones((1, 8), dtype=np.float32)
            if argument == "item_metadata":
                recording.append_samples(
                    samples, item_metadata=[{"captures": [*local]}]
                )
            else:
                recording.append_samples(samples, item_captures=[local])

        if valid:
            append()
            assert len(recording) == 3
            assert recording.get_item_metadata(2) == {"captures": local}
        else:
            with pytest.raises(ValueError, match=r"item 2: capture 1 ends"):
                append()
            assert recording.metadata() == before
            assert recording.item_metadata_array.shape == (2,)
            np.testing.assert_array_equal(recording.samples[:], initial)
            assert store.verify_integrity()
        assert validate_store(store).valid


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("argument", ["item_metadata", "item_captures", None])
def test_append_checks_shared_capture_supplied_in_same_call(
    tmp_path: Path,
    zarr_format: ZarrFormat,
    argument: Literal["item_metadata", "item_captures"] | None,
) -> None:
    """Check shared capture counts with and without appended local captures.

    Args:
        tmp_path: Temporary directory.
        zarr_format: Physical Zarr format.
        argument: Argument supplying the appended item's local captures.
    """
    with SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    ) as store:
        recording = store.recordings.create(
            "rec", batched=True, sample_shape=(8,), sample_axes=("time",)
        )
        samples = np.ones((1, 8), dtype=np.float32)

        def append(count: int) -> None:
            capture: JSONObject = {"core:sample_count": count}
            local: JSONObject = {"core:sample_start": 2}
            recording.append_samples(
                samples,
                capture=capture,
                item_metadata=(
                    [{"captures": [local]}]
                    if argument == "item_metadata"
                    else None
                ),
                item_captures=[[local]]
                if argument == "item_captures"
                else None,
            )

        with pytest.raises(ValueError, match=r"item 0: capture .* ends"):
            append(9 if argument is None else 8)
        assert len(recording) == 0
        assert recording.captures == []
        assert not recording.has_item_metadata

        append(8 if argument is None else 6)
        assert len(recording) == 1
        assert validate_store(store).valid


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("existing_local", [True, False])
def test_backdated_capture_checks_existing_items(
    tmp_path: Path, zarr_format: ZarrFormat, existing_local: bool
) -> None:
    """A backdated capture can change metadata for an existing item.

    Args:
        tmp_path: Temporary directory.
        zarr_format: Physical Zarr format.
        existing_local: Whether the recording has local metadata.
    """
    with SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    ) as store:
        recording = store.recordings.create(
            "rec", batched=True, sample_shape=(8,), sample_axes=("time",)
        )
        recording.append_samples(
            np.zeros((2, 8)),
            item_captures=(
                [None, [{"core:sample_start": 2}]] if existing_local else None
            ),
        )
        store.update_integrity()

        samples = np.ones((1, 8))
        with pytest.raises(ValueError, match=r"item 1: capture .* ends"):
            recording.append_samples(
                samples,
                capture={
                    "core:sample_start": 1,
                    "core:sample_count": 8 if existing_local else 9,
                },
                item_captures=[[{"core:sample_count": 8}]],
            )
        assert len(recording) == 2
        assert recording.captures == []
        assert store.verify_integrity()

        recording.append_samples(
            samples, capture={"core:sample_start": 1, "core:frequency": 100}
        )
        assert len(recording) == 3
        assert validate_store(store).valid


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    ("capture", "error"),
    [
        ({"core:sample_start": 100}, "outside sample range"),
        ({"core:sample_count": 5}, "beyond sample end"),
        ({"core:sample_count": 3}, "recording contains 12 samples"),
    ],
)
def test_append_checks_proposed_unbatched_sample_length(
    tmp_path: Path, zarr_format: ZarrFormat, capture: JSONObject, error: str
) -> None:
    """The proposed time extent determines whether a capture fits.

    Args:
        tmp_path: Temporary directory.
        zarr_format: Physical Zarr format.
        capture: Capture whose proposed span is invalid.
        error: Expected validation error text.
    """
    with SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    ) as store:
        recording = store.recordings.create(
            "rec", sample_shape=(8,), sample_axes=("time",)
        )
        original = np.arange(8, dtype=np.float32)
        recording.set_samples(original)
        store.update_integrity()
        with pytest.raises(ValueError, match=error):
            recording.append_samples(np.ones(4), capture=capture)
        np.testing.assert_array_equal(recording.samples[:], original)
        assert recording.captures == []
        assert store.verify_integrity()

        recording.append_samples(np.ones(4), capture={"core:sample_count": 4})
        assert recording.captures == [
            {"core:sample_start": 8, "core:sample_count": 4}
        ]
        assert validate_store(store).valid


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_mutation_exit_checks_projected_schema(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Mutation exit reports an invalid projection and retains raw writes.

    Args:
        tmp_path: Temporary directory.
        zarr_format: Physical Zarr format.
    """
    with SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    ) as store:
        recording = store.recordings.create(
            "rec", batched=True, sample_shape=(8,), sample_axes=("time",)
        )
        recording.append_samples(np.zeros((2, 8)), item_metadata=[None, None])
        store.update_integrity()
        invalid = '{"global":{"core:datatype":"not-a-dtype"}}'
        with (
            pytest.raises(ValueError, match=r"item 1: .*SigMF schema"),
            recording.mutate_item_metadata() as array,
        ):
            array[1] = invalid
        assert recording.item_metadata_array[1] == invalid
        assert recording.metadata_sha512 is None
        assert not validate_store(store).valid

        with recording.mutate_item_metadata() as array:
            array[1] = '{"global":{"core:datatype":"rf32_le"}}'
        assert validate_store(store).valid


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("shared_count", [8, 9])
def test_clear_item_metadata_checks_remaining_shared_spans(
    tmp_path: Path, zarr_format: ZarrFormat, shared_count: int
) -> None:
    """Removing local overrides can expose a shared count that does not fit.

    Args:
        tmp_path: Temporary directory.
        zarr_format: Physical Zarr format.
        shared_count: Shared capture count that removal would expose.
    """
    with SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    ) as store:
        recording = store.recordings.create(
            "rec",
            batched=True,
            sample_shape=(8,),
            sample_axes=("time",),
            captures=[
                {"core:sample_start": 0, "core:sample_count": shared_count}
            ],
        )
        item: JSONObject = {
            "captures": [{"core:sample_start": 0, "core:sample_count": 8}]
        }
        recording.append_samples(np.zeros((1, 8)), item_metadata=[item])
        store.update_integrity()
        assert validate_store(store).valid

        if shared_count == 9:
            with pytest.raises(ValueError, match=r"item 0: capture 0 ends"):
                recording.clear_item_metadata()
            assert recording.get_item_metadata(0) == item
            assert store.verify_integrity()
        else:
            recording.clear_item_metadata()
            assert not recording.has_item_metadata
        assert validate_store(store).valid
