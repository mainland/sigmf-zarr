"""Tests for store-level helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest
import zarr
from numcodecs import CRC32C, LZ4, Blosc, GZip, VLenUTF8, Zstd
from zarr.codecs import (
    BloscCodec,
    Crc32cCodec,
    GzipCodec,
    VLenUTF8Codec,
    ZstdCodec,
)
from zarr.core.array import Array
from zarr.core.group import Group

from sigmf_zarr.json import JSONObject, JSONValue, json_object
from sigmf_zarr.readonly import ReadOnlyArray
from sigmf_zarr.store import SigMFRecording, SigMFZarrStore, ZarrFormat
from sigmf_zarr.validation import validate_store

# The JSON decoder raises `RecursionError` at 100,000 levels on some
# interpreters. Others decode it and reach the library's own depth check.
DEEP_MESSAGE = "nested too deeply|nested at most 128 levels deep"


def test_default_sample_chunks_preserves_existing_default() -> None:
    """Default chunking should stay sample-major without a byte target."""
    chunks = SigMFZarrStore.default_sample_chunks(
        "float32",
        (2, 128),
        5000,
        batched=True,
    )

    assert chunks == (1024, 2, 128)


def test_default_sample_chunks_targets_chunk_bytes_for_batches() -> None:
    """Batch chunking should aim for the requested byte size."""
    chunks = SigMFZarrStore.default_sample_chunks(
        "float32",
        (2, 128),
        5000,
        batched=True,
        target_chunk_bytes=1_048_576,
    )

    assert chunks == (1024, 2, 128)


def test_default_sample_chunks_targets_chunk_bytes_for_unbatched() -> None:
    """Unbatched chunking should divide the final sample axis."""
    chunks = SigMFZarrStore.default_sample_chunks(
        "float32",
        (4096, 512),
        1,
        batched=False,
        target_chunk_bytes=1_048_576,
    )

    assert chunks == (4096, 64)


def test_default_sample_chunks_rejects_non_positive_target() -> None:
    """Chunk byte targets must be positive."""
    with pytest.raises(
        ValueError, match="target_chunk_bytes must be positive"
    ):
        SigMFZarrStore.default_sample_chunks(
            "float32",
            (2, 128),
            1,
            target_chunk_bytes=0,
        )


def test_sample_checksum_follows_compression() -> None:
    """Check the bytes produced by the preceding compressor."""
    from zarr.codecs import Crc32cCodec, ZstdCodec

    from sigmf_zarr.store._recording import SigMFRecording

    codecs = SigMFRecording._sample_compressors(
        "auto", sample_checksum="crc32c"
    )
    assert isinstance(codecs, tuple)
    assert [type(codec) for codec in codecs] == [ZstdCodec, Crc32cCodec]


def test_zarr_extension_declaration_is_optional() -> None:
    """SigMF-Zarr metadata should be advisory to classic SigMF readers."""
    declaration = SigMFRecording._zarr_extension_declaration()

    assert declaration["name"] == "sigmf-zarr"
    assert declaration["optional"] is True


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    "name", ["", ".", "..", "a/b", "a\\b", "/a", "a/", "a\x00b"]
)
@pytest.mark.parametrize("kind", ["recording", "collection"])
def test_resource_names_reject_paths_before_writing(
    tmp_path: Path, zarr_format: ZarrFormat, name: str, kind: str
) -> None:
    """Rejected identifiers must not create intermediate resource groups.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        name: Empty identifier, path, or invalid group name.
        kind: Resource interface to exercise.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    store.update_metadata_integrity()
    original_hash = store.metadata_sha512
    if kind == "recording":
        with pytest.raises(
            ValueError, match="single nonempty Zarr group name"
        ):
            store.recordings.create(name, sample_shape=(1,), overwrite=True)
    else:
        with pytest.raises(
            ValueError, match="single nonempty Zarr group name"
        ):
            store.collections.create(name, overwrite=True)
    assert store.list_recordings() == ()
    assert store.list_collections() == ()
    assert store.metadata_sha512 == original_hash
    assert store.verify_integrity()


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("alias", ["/rec", "rec/", "./rec"])
def test_resource_aliases_cannot_bypass_collection_references(
    tmp_path: Path, zarr_format: ZarrFormat, alias: str
) -> None:
    """Normalized paths must not act as alternate recording identifiers.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        alias: Path that Zarr normalizes to the existing recording name.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    store.recordings.create("rec", sample_shape=(1,))
    store.collections.create("rec", recording_ids=["rec"])
    store.update_integrity()
    assert alias not in store.recordings
    assert alias not in store.collections
    with pytest.raises(KeyError):
        store.recordings.remove(alias)
    assert store.collections["rec"].recording_ids == ("rec",)
    assert store.list_recordings() == ("rec",)
    assert store.verify_integrity()


def test_schema_version_is_initial_draft() -> None:
    """Schema version should remain the initial pre-draft format."""
    assert SigMFZarrStore.SCHEMA_VERSION == 1


def test_create_defaults_to_zarr_format_3(tmp_path: Path) -> None:
    """New stores should use Zarr format 3 unless requested otherwise.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path)

    assert store.zarr_format == 3
    assert (store_path / "zarr.json").is_file()


def test_zarr_format_2_round_trip(tmp_path: Path) -> None:
    """Format-2 stores should preserve the full logical schema.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, zarr_format=2)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
        sample_axes=("iq", "time"),
    )
    samples = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
    recording.append_samples(samples)
    recording.add_index(
        "label",
        ["BPSK", "QPSK", "OOK"],
        axis="item",
        field="example:label",
    )
    recording.set_item_metadata(
        [
            {"global": {"example:item": 0}},
            None,
            {"global": {"example:item": 2}},
        ]
    )

    assert store.zarr_format == 2
    assert (store_path / ".zgroup").is_file()
    assert isinstance(recording.samples.metadata.compressor, Zstd)
    assert any(
        isinstance(codec, CRC32C)
        for codec in recording.samples.metadata.filters or ()
    )
    assert any(
        isinstance(codec, VLenUTF8)
        for codec in recording.index("label").metadata.filters or ()
    )
    assert any(
        isinstance(codec, VLenUTF8)
        for codec in recording.item_metadata_array.metadata.filters or ()
    )
    assert any(
        isinstance(codec, CRC32C)
        for codec in recording.item_metadata_array.metadata.filters or ()
    )

    reopened = SigMFZarrStore.open(store_path)
    reopened_recording = reopened.recordings["rec"]
    assert reopened.zarr_format == 2
    assert reopened_recording.sample_checksum == "crc32c"
    np.testing.assert_array_equal(reopened_recording.samples[:], samples)
    reopened_global = json_object(
        reopened_recording.resolved_item_metadata(2)["global"], name="global"
    )
    assert reopened_global["example:item"] == 2


def test_zarr_format_2_rejects_sharding(tmp_path: Path) -> None:
    """Format-2 stores should reject format-3-only shard settings.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr",
        zarr_format=2,
    )

    with pytest.raises(ValueError, match="requires Zarr format 3"):
        store.recordings.create(
            "rec",
            sample_shape=(2, 4),
            sample_shards=(2, 4),
        )

    assert "rec" not in store.recordings


def test_zarr_format_2_translates_sample_compression(tmp_path: Path) -> None:
    """Format-3 compressor options should map to format-2 numcodecs.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr",
        zarr_format=2,
    )
    recording = store.recordings.create(
        "rec",
        sample_shape=(2, 4),
        sample_compressor=BloscCodec(cname="zstd", clevel=7),
    )

    compressor = recording.samples.metadata.compressor
    assert isinstance(compressor, Blosc)
    assert compressor.cname == "zstd"
    assert compressor.clevel == 7


def test_zarr_format_2_translates_lz4_sample_compression(
    tmp_path: Path,
) -> None:
    """Format-3 LZ4 options should map to a format-2 Blosc codec.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr",
        zarr_format=2,
    )
    recording = store.recordings.create(
        "rec",
        sample_shape=(2, 4),
        sample_compressor=BloscCodec(cname="lz4", clevel=4),
    )

    compressor = recording.samples.metadata.compressor
    assert isinstance(compressor, Blosc)
    assert compressor.cname == "lz4"
    assert compressor.clevel == 4


def test_zarr_format_2_can_disable_sample_checksums(tmp_path: Path) -> None:
    """Format-2 sample arrays should allow checksum filtering to be disabled.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr",
        zarr_format=2,
    )
    recording = store.recordings.create(
        "rec",
        sample_shape=(2, 4),
        sample_checksum=None,
    )

    assert recording.sample_checksum is None
    assert not any(
        isinstance(codec, CRC32C)
        for codec in recording.samples.metadata.filters or ()
    )


def test_zarr_format_2_detects_corrupted_sample_chunk(tmp_path: Path) -> None:
    """Format-2 CRC32C filters should reject corrupted sample bytes.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, zarr_format=2)
    recording = store.recordings.create(
        "rec",
        sample_shape=(2, 4),
        sample_compressor=None,
    )
    recording.set_samples(np.ones((2, 4), dtype=np.float32))
    chunk_path = store_path / "recordings" / "rec" / "samples" / "0.0"
    encoded = bytearray(chunk_path.read_bytes())
    encoded[0] ^= 0xFF
    chunk_path.write_bytes(encoded)

    with pytest.raises(RuntimeError, match="crc32c checksum do not match"):
        _ = recording.samples[:]


def test_recording_batched_is_derived_from_sample_rank(tmp_path: Path) -> None:
    """Recording.batched should be derived from sample rank.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "batched",
        batched=True,
        sample_shape=(2, 128),
    )

    assert recording.batched is True
    assert recording.sample_shape == (2, 128)
    assert recording.sample_axes == ("iq", "time")
    assert recording.runtime_axes == ("item", "iq", "time")
    assert recording.axis_index("time") == 2
    assert recording.sample_count == 128
    assert "extra_metadata" not in dict(recording.group.attrs)
    assert recording.global_metadata["sigmf-zarr:sample-axes"] == [
        "iq",
        "time",
    ]

    reopened = SigMFZarrStore.open(
        tmp_path / "store.zarr",
        mode="r+",
    ).recordings.open("batched")

    assert reopened.batched is True
    assert reopened.sample_shape == (2, 128)
    assert reopened.sample_axes == ("iq", "time")


def test_recording_unbatched_is_derived_from_sample_rank(
    tmp_path: Path,
) -> None:
    """Unbatched recordings should derive from matching sample rank.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "unbatched",
        batched=False,
        sample_shape=(16, 2),
    )

    assert recording.batched is False
    assert recording.sample_shape == (16, 2)
    assert recording.sample_axes == ("time", "iq")
    assert recording.runtime_axes == ("time", "iq")
    assert recording.axis_index("time") == 0
    assert recording.sample_count == 16


def test_recording_can_use_channel_iq_time_axes(tmp_path: Path) -> None:
    """Recordings should support channel/IQ/time axis order.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "array",
        batched=True,
        sample_shape=(4, 2, 128),
        sample_axes=("channel", "iq", "time"),
    )

    assert recording.sample_axes == ("channel", "iq", "time")
    assert recording.runtime_axes == ("item", "channel", "iq", "time")
    assert recording.axis_index("channel") == 1
    assert recording.axis_index("iq") == 2
    assert recording.axis_index("time") == 3
    assert recording.sample_count == 128


def test_recording_stores_channel_metadata(tmp_path: Path) -> None:
    """Channel metadata should align with the explicit channel axis.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, overwrite=True)
    recording = store.recordings.create(
        "array",
        batched=True,
        sample_shape=(2, 2, 8),
        sample_axes=("channel", "iq", "time"),
        channel_metadata=[
            {"antenna:element": 0, "antenna:polarization": "H"},
            {"antenna:element": 1, "antenna:polarization": "V"},
        ],
    )

    assert recording.num_channels == 2
    assert recording.global_metadata["sigmf-zarr:num-channels"] == 2
    assert recording.channel_metadata(0) == {
        "antenna:element": 0,
        "antenna:polarization": "H",
    }
    recording.set_channel_metadata(
        1,
        {"antenna:element": 1, "antenna:gain": 12.5},
    )

    reopened = SigMFZarrStore.open(store_path).recordings.open("array")
    assert reopened.channel_metadata(1) == {
        "antenna:element": 1,
        "antenna:gain": 12.5,
    }


@pytest.mark.parametrize(
    "channel_index",
    [
        True,
        np.True_,
        1.0,
        "1",
        None,
        np.timedelta64(1, "ns"),
        np.timedelta64(1, "D"),
    ],
)
def test_channel_metadata_rejects_noninteger_indexes(
    tmp_path: Path, channel_index: object
) -> None:
    """Channel indexes must be integers, not values that format as names.

    Args:
        tmp_path: Pytest temporary path fixture.
        channel_index: Invalid channel index.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    recording = store.recordings.create(
        "rec", sample_shape=(2, 8), sample_axes=("channel", "time")
    )
    with pytest.raises(TypeError, match="integer"):
        recording.channel_metadata(cast(int, channel_index))
    with pytest.raises(TypeError, match="integer"):
        recording.set_channel_metadata(cast(int, channel_index), {})
    recording.set_channel_metadata(np.int64(1), {"test:value": 1})
    assert recording.channel_metadata(np.int32(1)) == {"test:value": 1}


def test_failed_channel_metadata_write_keeps_old_attributes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replacement must write all channel attributes at once.

    Args:
        tmp_path: Pytest temporary path fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    recording = store.recordings.create(
        "rec",
        sample_shape=(2, 8),
        sample_axes=("channel", "time"),
        channel_metadata=[{"test:value": 0}, {"test:value": 1}],
    )
    update_attributes = Group.update_attributes

    def fail_new_attributes(
        group: Group, new_attributes: dict[str, Any]
    ) -> Group:
        if "test:gain" in new_attributes:
            raise OSError("injected write failure")
        return update_attributes(group, new_attributes)

    monkeypatch.setattr(Group, "update_attributes", fail_new_attributes)
    with pytest.raises(OSError, match="injected"):
        recording.set_channel_metadata(1, {"test:gain": 2.0})
    monkeypatch.undo()
    reopened = SigMFZarrStore.open(tmp_path / "store.zarr").recordings.open(
        "rec"
    )
    assert reopened.channel_metadata(1) == {"test:value": 1}


def test_recording_rejects_mismatched_channel_metadata(tmp_path: Path) -> None:
    """Creation should require one metadata object per channel.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)

    with pytest.raises(ValueError, match="Expected metadata for 2 channels"):
        store.recordings.create(
            "array",
            sample_shape=(2, 2, 8),
            sample_axes=("channel", "iq", "time"),
            channel_metadata=[{"antenna:element": 0}],
        )


def test_recording_samples_use_crc32c_by_default(tmp_path: Path) -> None:
    """Sample chunks should use CRC32C integrity checks by default.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        sample_shape=(2, 8),
    )

    assert recording.sample_checksum == "crc32c"
    assert recording.global_metadata["sigmf-zarr:checksum"] == "crc32c"
    assert SigMFRecording._codecs_have_crc32c(
        recording.samples.metadata.codecs
    )


def test_recording_can_disable_sample_checksums(tmp_path: Path) -> None:
    """Recordings should support explicitly disabling sample checksums.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        sample_shape=(2, 8),
        sample_checksum=None,
    )

    assert recording.sample_checksum is None
    assert not SigMFRecording._codecs_have_crc32c(
        recording.samples.metadata.codecs
    )


def test_recording_detects_corrupted_sample_chunk(tmp_path: Path) -> None:
    """CRC32C should reject corrupted encoded sample bytes.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, overwrite=True)
    recording = store.recordings.create(
        "rec",
        sample_shape=(2, 4),
    )
    recording.set_samples(np.ones((2, 4), dtype=np.float32))
    chunk_path = (
        store_path / "recordings" / "rec" / "samples" / "c" / "0" / "0"
    )
    encoded = bytearray(chunk_path.read_bytes())
    encoded[0] ^= 0xFF
    chunk_path.write_bytes(encoded)

    with pytest.raises(ValueError, match="checksum do not match"):
        _ = recording.samples[:]


def test_sharded_recording_checksums_logical_chunks(tmp_path: Path) -> None:
    """CRC32C should remain inside a sharded sample codec pipeline.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
        sample_chunks=(1, 2, 4),
        sample_shards=(2, 2, 4),
    )

    assert SigMFRecording._codecs_have_crc32c(
        recording.samples.metadata.codecs
    )


def test_set_samples_resizes_unbatched_time_axis(tmp_path: Path) -> None:
    """set_samples should resize only the explicit time axis.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=False,
        sample_shape=(2, 4),
    )
    samples = np.arange(12, dtype=np.float32).reshape(2, 6)

    recording.set_samples(samples)

    assert recording.samples.shape == (2, 6)
    assert recording.sample_shape == (2, 6)
    assert recording.sample_count == 6
    assert recording.global_metadata["sigmf-zarr:sample-shape"] == [2, 6]
    np.testing.assert_array_equal(recording.samples[:], samples)

    reopened = SigMFZarrStore.open(store_path, mode="r+").recordings["rec"]
    assert reopened.sample_shape == (2, 6)
    assert reopened.sample_count == 6
    np.testing.assert_array_equal(reopened.samples[:], samples)


def test_recording_sha512_lifecycle(tmp_path: Path) -> None:
    """Managed mutations should invalidate whole-recording SHA-512 metadata.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=False,
        sample_shape=(4,),
        sample_axes=("time",),
        global_metadata={"core:datatype": "rf32_le"},
    )
    samples = np.arange(4, dtype=np.float32)
    recording.set_samples(samples)
    expected = hashlib.sha512(samples.astype("<f4").tobytes()).hexdigest()

    initial_sha512 = recording.sha512
    assert initial_sha512 is None
    assert recording.calculate_sha512() == expected
    assert recording.verify_sha512() is False
    assert recording.update_sha512() == expected
    updated_sha512 = recording.sha512
    assert updated_sha512 == expected
    assert recording.verify_sha512() is True

    with pytest.raises(TypeError, match="read-only"):
        recording.samples[0] = np.float32(99.0)
    unchanged_sha512 = recording.sha512
    assert unchanged_sha512 == expected

    with recording.mutate_samples() as writable_samples:
        writable_samples[0] = np.float32(99.0)
    assert recording.sha512 is None

    recording.update_sha512()
    recording.append_samples(np.array([5.0], dtype=np.float32))
    assert recording.sha512 is None

    recording.update_sha512()
    recording.set_samples(samples)
    assert recording.sha512 is None


def test_datatype_change_invalidates_recording_sha512(tmp_path: Path) -> None:
    """Changing the output byte encoding should invalidate `core:sha512`.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=False,
        sample_shape=(4,),
        sample_axes=("time",),
        global_metadata={"core:datatype": "rf32_le"},
    )
    recording.update_sha512()

    recording.set_global_field("core:datatype", "rf32_be")

    assert recording.sha512 is None


def test_set_samples_rejects_non_time_axis_resize(tmp_path: Path) -> None:
    """set_samples should reject non-time axis changes.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=False,
        sample_shape=(4, 2, 8),
        sample_axes=("channel", "iq", "time"),
    )

    with pytest.raises(ValueError, match="Expected 'channel' axis length 4"):
        recording.set_samples(np.zeros((5, 2, 8), dtype=np.float32))


def test_set_samples_rejects_rank_changes(tmp_path: Path) -> None:
    """set_samples should reject arrays with different rank.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=False,
        sample_shape=(2, 8),
    )

    with pytest.raises(ValueError, match="Expected samples with ndim 2"):
        recording.set_samples(np.zeros((2, 8, 1), dtype=np.float32))


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        ("int16", np.full(4, 1e6)),
        ("int16", np.array([0.5, 1.0, 2.0, 3.0])),
        ("int16", np.array([np.nan, 1.0, 2.0, 3.0])),
        ("float32", np.full(4, 1 + 2j)),
        ("complex64", np.full(4, complex(np.nan, 1 + 2**-40))),
        ("float32", np.full(4, 2**24 + 1, dtype=np.int64)),
        ("uint8", np.array([-1, 0, 1, 2])),
        ("uint16", np.array([-1, 0, 1, 2], dtype=np.int16)),
        ("uint32", np.array([-1, 0, 1, 2], dtype=np.int16)),
        ("int16", np.array([0, 1, 32768, 65535], dtype=np.uint16)),
        ("uint64", np.array([-1, 0, 1, 2], dtype=np.int64)),
        ("int64", np.array([0, 1, 2**63, 2**64 - 1], dtype=np.uint64)),
        ("float32", np.array([True, False, True, False], dtype=object)),
        # Integer conversion maps infinity to a bound that float16 maps back.
        ("int32", np.array([-np.inf, 1, 2, 3], dtype=np.float16)),
        ("float16", np.array([-(2**63), 1, 2, 3], dtype=np.int64)),
    ],
)
def test_lossy_sample_conversion_is_rejected(
    tmp_path: Path,
    zarr_format: ZarrFormat,
    dtype: str,
    values: npt.NDArray[np.generic],
) -> None:
    """Appends and replacements must not wrap, round, or drop components.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        dtype: Stored sample dtype.
        values: Four samples that the stored dtype cannot represent.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    batch = store.recordings.create(
        "batch", batched=True, sample_shape=(4,), sample_dtype=dtype
    )
    continuous = store.recordings.create(
        "continuous", sample_shape=(4,), sample_dtype=dtype
    )
    original = continuous.samples[:]

    with pytest.raises(ValueError, match=r"numeric|without changing"):
        batch.append_samples(np.asarray(values).reshape(1, 4))
    with pytest.raises(ValueError, match=r"numeric|without changing"):
        continuous.set_samples(values)
    with pytest.raises(ValueError, match=r"numeric|without changing"):
        continuous.append_samples(values)

    assert len(batch) == 0
    np.testing.assert_array_equal(continuous.samples[:], original)


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        ("float32", np.arange(4, dtype=np.int64)),
        ("float32", np.array([0.5, -1.25, 3.0, np.nan])),
        ("int16", np.array([-3.0, 0.0, 2.0, 32767.0])),
        ("uint16", np.array([0, 1, 2, 32767], dtype=np.int16)),
        ("int16", np.array([0, 1, 2, 32767], dtype=np.uint16)),
        ("uint64", np.array([0, 1, 2, 2**63 - 1], dtype=np.int64)),
        ("int64", np.array([0, 1, 2, 2**63 - 1], dtype=np.uint64)),
        ("complex64", np.array([1, 2, 3, 4], dtype=np.int8)),
        ("float64", np.array([True, False, True, False])),
    ],
)
def test_exact_sample_conversion_is_accepted(
    tmp_path: Path, dtype: str, values: npt.NDArray[np.generic]
) -> None:
    """Conversions that preserve every value remain permitted.

    Args:
        tmp_path: Pytest temporary path fixture.
        dtype: Stored sample dtype.
        values: Four samples representable in the stored dtype.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    recording = store.recordings.create(
        "rec", batched=True, sample_shape=(4,), sample_dtype=dtype
    )
    recording.append_samples(np.asarray(values).reshape(1, 4))
    np.testing.assert_array_equal(
        recording.samples[0], np.asarray(values).astype(dtype)
    )


@pytest.mark.parametrize(
    ("requested", "expected"),
    [(">f4", "<f4"), (">i2", "<i2"), (">c8", "<c8"), ("i1", "|i1")],
)
def test_created_sample_dtype_is_little_endian(
    tmp_path: Path, requested: str, expected: str
) -> None:
    """Both formats must store and record one little-endian sample dtype.

    Args:
        tmp_path: Pytest temporary path fixture.
        requested: Sample dtype passed to recording creation.
        expected: Recorded and stored sample dtype.
    """
    values = np.array([1, -2, 3, 4], dtype=requested)
    metadata_hashes = set()
    for zarr_format in (2, 3):
        store_path = tmp_path / f"store-{zarr_format}.zarr"
        store = SigMFZarrStore.create(store_path, zarr_format=zarr_format)
        recording = store.recordings.create(
            "rec", sample_shape=(4,), sample_dtype=requested
        )
        recording.set_samples(values)
        metadata_hashes.add(recording.calculate_metadata_sha512())

        reopened = SigMFZarrStore.open(store_path).recordings.open("rec")
        assert reopened.global_metadata["sigmf-zarr:dtype"] == expected
        assert np.dtype(reopened.samples.dtype).str == expected
        np.testing.assert_array_equal(reopened.samples[:], values)
        assert validate_store(store_path).valid is True
    assert len(metadata_hashes) == 1


def test_append_samples_adds_batched_capture(tmp_path: Path) -> None:
    """append_samples should append captures for batched recordings.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
    )
    samples = np.arange(16, dtype=np.float32).reshape(2, 2, 4)

    recording.append_samples(
        samples,
        capture={"core:frequency": 915_000_000.0},
    )

    assert recording.samples.shape == (2, 2, 4)
    np.testing.assert_array_equal(recording.samples[:], samples)
    assert recording.captures == [
        {
            "core:frequency": 915_000_000.0,
            "core:sample_start": 0,
        }
    ]


def test_recording_stores_and_resolves_item_metadata(tmp_path: Path) -> None:
    """Per-item bundles should supplement shared recording metadata.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
        global_metadata={"core:sample_rate": 1_000_000.0},
        captures=[{"core:sample_start": 0}],
    )
    recording.append_samples(np.zeros((2, 2, 4), dtype=np.float32))
    recording.set_item_metadata(
        [
            None,
            {
                "global": {"core:frequency": 915_000_000.0},
                "captures": [
                    {
                        "core:sample_start": 0,
                        "core:datetime": "2026-08-19T00:00:00Z",
                    }
                ],
                "annotations": [
                    {"core:sample_start": 0, "core:label": "example"}
                ],
            },
        ]
    )

    assert recording.has_item_metadata is True
    assert "sigmf-zarr:has-item-metadata" not in recording.global_metadata
    assert recording.get_item_metadata(0) == {}
    assert recording.get_item_metadata(-1) == {
        "global": {"core:frequency": 915_000_000.0},
        "captures": [
            {
                "core:sample_start": 0,
                "core:datetime": "2026-08-19T00:00:00Z",
            }
        ],
        "annotations": [{"core:sample_start": 0, "core:label": "example"}],
    }
    resolved = recording.resolved_item_metadata(1)
    resolved_global = json_object(resolved["global"], name="global")
    assert resolved_global["core:sample_rate"] == 1_000_000.0
    assert resolved_global["core:frequency"] == 915_000_000.0
    assert resolved["captures"] == [
        {"core:sample_start": 0},
        {
            "core:sample_start": 0,
            "core:datetime": "2026-08-19T00:00:00Z",
        },
    ]
    assert resolved["annotations"] == [
        {"core:sample_start": 0, "core:label": "example"}
    ]

    reopened = SigMFZarrStore.open(store_path).recordings.open("rec")
    assert reopened.get_item_metadata(1) == recording.get_item_metadata(1)
    assert SigMFRecording._codecs_have_crc32c(
        reopened.item_metadata_array.metadata.codecs
    )


def test_item_metadata_entry_and_slice_setters(tmp_path: Path) -> None:
    """Validated setters should update only the selected item bundles.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
    )
    recording.append_samples(np.zeros((4, 2, 4), dtype=np.float32))

    recording.set_item_metadata_entry(
        1,
        {"global": {"example:value": 1}},
    )
    recording.set_item_metadata_slice(
        slice(2, 4),
        [
            {"global": {"example:value": 2}},
            {"global": {"example:value": 3}},
        ],
    )

    assert recording.get_item_metadata(0) == {}
    assert recording.get_item_metadata(1) == {"global": {"example:value": 1}}
    assert recording.get_item_metadata(2) == {"global": {"example:value": 2}}
    assert recording.get_item_metadata(-1) == {"global": {"example:value": 3}}


def test_item_metadata_setters_validate_before_mutation(
    tmp_path: Path,
) -> None:
    """Rejected setter values should not change content or integrity.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
    )
    recording.append_samples(
        np.zeros((2, 2, 4), dtype=np.float32),
        item_metadata=[None, None],
    )
    store.update_integrity()
    integrity = recording.integrity

    with pytest.raises(ValueError, match="cannot override storage fields"):
        recording.set_item_metadata_entry(
            0,
            {"global": {"sigmf-zarr:dtype": "<i2"}},
        )

    assert recording.get_item_metadata(0) == {}
    assert recording.integrity == integrity


@pytest.mark.parametrize("start", [-5, "x", True, 1.0])
def test_item_metadata_writers_reject_invalid_capture_starts(
    tmp_path: Path, start: object
) -> None:
    """Every item metadata write path must require valid capture starts.

    Args:
        tmp_path: Pytest temporary path fixture.
        start: Invalid `core:sample_start` value.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create("rec", batched=True, sample_shape=(4,))
    recording.append_samples(np.zeros((2, 4), dtype=np.float32))
    bundle = cast(JSONObject, {"captures": [{"core:sample_start": start}]})
    message = "nonnegative integer core:sample_start"

    with pytest.raises(ValueError, match=message):
        recording.set_item_metadata_entry(0, bundle)
    with pytest.raises(ValueError, match=message):
        recording.set_item_metadata([None, bundle])
    with pytest.raises(ValueError, match=message):
        recording.set_item_metadata_slice(slice(0, 1), [bundle])
    with pytest.raises(ValueError, match=message):
        recording.append_samples(
            np.zeros((1, 4), dtype=np.float32), item_metadata=[bundle]
        )

    assert len(recording) == 2
    assert recording.get_item_metadata(0) == {}
    recording.set_item_metadata_entry(
        0, {"captures": [{"core:sample_start": 3}]}
    )
    assert recording.signal(0).metadata["captures"] == [
        {"core:sample_start": 3}
    ]


def _exhaust_stack_on(monkeypatch: pytest.MonkeyPatch, marker: str) -> None:
    """Make `json.loads` raise `RecursionError` for text with a marker.

    Interpreters differ in the depth at which the JSON decoder raises
    `RecursionError`, so tests that cover the handlers force the error. Other
    text decodes normally, because the Zarr stores use the decoder too.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        marker: Substring that selects the text that fails.
    """
    real_loads = json.loads

    def loads(text: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(text, str) and marker in text:
            raise RecursionError
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(json, "loads", loads)


def test_item_metadata_recursion_error_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stored item metadata entry that exhausts the decoder is rejected.

    Args:
        tmp_path: Pytest temporary path fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path)
    recording = store.recordings.create("rec", batched=True, sample_shape=(4,))
    recording.append_samples(
        np.zeros((1, 4), dtype=np.float32), item_metadata=[None]
    )
    item_metadata = zarr.open_array(
        store_path, path="recordings/rec/item_metadata", mode="r+"
    )
    item_metadata[0] = '{"global":{"x:marker":"exhaust"}}'
    structural = SigMFZarrStore.open(store_path).recordings.open("rec")

    _exhaust_stack_on(monkeypatch, "exhaust")
    with pytest.raises(ValueError, match="is nested too deeply"):
        structural.get_item_metadata(0)


def test_decode_json_index_recursion_error_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An index entry that exhausts the decoder raises `ValueError`.

    Args:
        tmp_path: Pytest temporary path fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    store.add_index("deep", np.array(['{"x": "exhaust"}', "{}"]))

    _exhaust_stack_on(monkeypatch, "exhaust")
    with pytest.raises(ValueError, match="entry 0 is nested too deeply"):
        store.decode_json_index("deep")


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_deep_item_metadata_raises_value_error(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Writers reject item JSON that readers cannot process.

    Stored JSON nested beyond the decoder's recursion limit must also fail with
    ValueError rather than RecursionError.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, zarr_format=zarr_format)
    recording = store.recordings.create("rec", batched=True, sample_shape=(4,))
    recording.append_samples(
        np.zeros((2, 4), dtype=np.float32), item_metadata=[None, None]
    )
    deep: JSONValue = 0
    for _ in range(600):
        deep = [deep]

    with pytest.raises(ValueError, match="nested at most"):
        recording.set_item_metadata_entry(0, {"global": {"x:deep": deep}})

    depth = 100_000
    raw = '{"global":{"x:deep":' + "[" * depth + "]" * depth + "}}"
    item_metadata = zarr.open_array(
        store_path, path="recordings/rec/item_metadata", mode="r+"
    )
    item_metadata[1] = raw
    reopened = SigMFZarrStore.open(store_path)
    with pytest.raises(ValueError, match=DEEP_MESSAGE):
        reopened.recordings.open("rec", validation="full")
    # The default structural open defers entry checks to access.
    structural = reopened.recordings.open("rec")
    with pytest.raises(ValueError, match=DEEP_MESSAGE):
        structural.get_item_metadata(1)
    with pytest.raises(ValueError, match=DEEP_MESSAGE):
        structural.resolved_item_metadata(1)


def test_item_metadata_slice_setter_validates_selection(
    tmp_path: Path,
) -> None:
    """Slice updates should require contiguous, correctly sized values.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
    )
    recording.append_samples(np.zeros((4, 2, 4), dtype=np.float32))

    with pytest.raises(ValueError, match="step of 1"):
        recording.set_item_metadata_slice(slice(None, None, 2), [{}, {}])

    with pytest.raises(
        ValueError, match="Expected metadata for 2 selected items"
    ):
        recording.set_item_metadata_slice(slice(1, 3), [{}])


def test_item_metadata_validation_reads_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full validation should not call the scalar metadata accessor.

    Args:
        tmp_path: Pytest temporary path fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
    )
    recording.append_samples(
        np.zeros((4097, 2, 4), dtype=np.float32),
        item_metadata=[None] * 4097,
    )

    def fail_scalar_access(
        unused_recording: SigMFRecording,
        unused_item_index: int,
    ) -> object:
        del unused_recording, unused_item_index
        raise AssertionError("scalar item metadata access is too slow")

    monkeypatch.setattr(
        SigMFRecording,
        "get_item_metadata",
        fail_scalar_access,
    )

    recording._validate_item_metadata_array()


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_one_item_appends_do_not_fix_item_metadata_chunks(
    tmp_path: Path, zarr_format: int
) -> None:
    """The first append must not choose a one-item metadata chunk.

    The chunk length is fixed when the array is created, so a few appends stand
    in for the long one-item append loop of `docs/usage.md`.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=cast(ZarrFormat, zarr_format)
    )
    recording = store.recordings.create(
        "rec", batched=True, sample_shape=(2, 128)
    )
    for _ in range(5):
        recording.append_samples(
            np.zeros((1, 2, 128), dtype=np.float32), item_metadata=[None]
        )
    assert recording.samples.chunks == (1024, 2, 128)
    assert recording.item_metadata_array.chunks == (1024,)
    assert recording._item_metadata_array.nchunks_initialized == 1


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("batched", [False, True])
def test_empty_append_without_capture_keeps_hashes(
    tmp_path: Path, zarr_format: int, batched: bool
) -> None:
    """An append of nothing must not change the recording or its hashes.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format.
        batched: Whether the recording has an item axis.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=cast(ZarrFormat, zarr_format)
    )
    recording = store.recordings.create(
        "rec",
        batched=batched,
        sample_shape=(2, 4),
        sample_axes=("channel", "time"),
    )
    recording.append_samples(np.ones((1, 2, 4) if batched else (2, 4)))
    if not batched:
        recording.update_sha512()
    recording.update_integrity()
    store.update_integrity()
    attributes = recording._raw_group.attrs.asdict()
    store_attributes = store._refresh_root().attrs.asdict()

    if batched:
        recording.append_samples(np.ones((0, 2, 4)), item_metadata=[])
    else:
        recording.append_samples(np.ones((2, 0)))

    assert recording._raw_group.attrs.asdict() == attributes
    assert store._refresh_root().attrs.asdict() == store_attributes
    assert not recording.has_item_metadata
    assert validate_store(store, require_integrity=True).valid


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("batched", [False, True])
def test_empty_append_with_capture_is_rejected(
    tmp_path: Path, zarr_format: int, batched: bool
) -> None:
    """A capture must describe at least one appended sample.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format.
        batched: Whether the recording has an item axis.
    """
    path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(
        path, zarr_format=cast(ZarrFormat, zarr_format)
    )
    recording = store.recordings.create(
        "rec",
        batched=batched,
        sample_shape=(2, 4),
        sample_axes=("channel", "time"),
    )
    recording.append_samples(np.ones((1, 2, 4) if batched else (2, 4)))
    store.update_integrity()
    before = {
        entry.relative_to(path): entry.read_bytes()
        for entry in path.rglob("*")
        if entry.is_file()
    }

    with pytest.raises(ValueError, match="at least one"):
        recording.append_samples(
            np.ones((0, 2, 4) if batched else (2, 0)),
            capture={"core:frequency": 1.0},
        )

    assert {
        entry.relative_to(path): entry.read_bytes()
        for entry in path.rglob("*")
        if entry.is_file()
    } == before
    assert validate_store(store, require_integrity=True).valid


def test_append_samples_keeps_item_metadata_aligned(tmp_path: Path) -> None:
    """Batched appends should extend item metadata with explicit defaults.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
    )
    recording.append_samples(np.zeros((1, 2, 4), dtype=np.float32))
    recording.append_samples(
        np.ones((2, 2, 4), dtype=np.float32),
        item_metadata=[
            {"global": {"core:frequency": 100.0}},
            None,
        ],
    )
    recording.append_samples(np.ones((1, 2, 4), dtype=np.float32))

    assert recording.item_metadata_array.shape == (4,)
    assert recording.get_item_metadata(0) == {}
    assert recording.get_item_metadata(1) == {
        "global": {"core:frequency": 100.0}
    }
    assert recording.get_item_metadata(2) == {}
    assert recording.get_item_metadata(3) == {}


def test_item_metadata_rejects_storage_overrides(tmp_path: Path) -> None:
    """Item metadata should not override SigMF-Zarr storage fields.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
    )
    recording.append_samples(np.zeros((1, 2, 4), dtype=np.float32))

    with pytest.raises(ValueError, match="cannot override storage fields"):
        recording.set_item_metadata([{"global": {"sigmf-zarr:dtype": "<i2"}}])


def test_clear_item_metadata_removes_array(tmp_path: Path) -> None:
    """Clearing item metadata should restore the absent-array state.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
    )
    recording.append_samples(
        np.zeros((1, 2, 4), dtype=np.float32),
        item_metadata=[None],
    )

    recording.clear_item_metadata()

    assert recording.has_item_metadata is False
    assert "sigmf-zarr:has-item-metadata" not in recording.global_metadata
    assert recording.get_item_metadata(0) == {}


def test_item_metadata_detects_corrupted_zarr_format_3_chunk(
    tmp_path: Path,
) -> None:
    """CRC32C should reject corrupted format-3 item metadata.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
    )
    recording.append_samples(
        np.zeros((1, 2, 4), dtype=np.float32),
        item_metadata=[{"global": {"example:value": 1}}],
    )
    chunk_path = (
        store_path / "recordings" / "rec" / "item_metadata" / "c" / "0"
    )
    encoded = bytearray(chunk_path.read_bytes())
    encoded[-1] ^= 0xFF
    chunk_path.write_bytes(encoded)

    with pytest.raises(ValueError, match="checksum do not match"):
        recording.get_item_metadata(0)


def test_item_metadata_detects_corrupted_zarr_format_2_chunk(
    tmp_path: Path,
) -> None:
    """CRC32C should reject corrupted format-2 item metadata.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, zarr_format=2)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
    )
    recording.append_samples(
        np.zeros((1, 2, 4), dtype=np.float32),
        item_metadata=[{"global": {"example:value": 1}}],
    )
    item_metadata = recording.item_metadata_array
    compressor = item_metadata.metadata.compressor
    assert compressor is not None
    chunk_path = store_path / "recordings" / "rec" / "item_metadata" / "0"
    decoded = bytearray(compressor.decode(chunk_path.read_bytes()))
    decoded[0] ^= 0xFF
    chunk_path.write_bytes(bytes(compressor.encode(decoded)))

    with pytest.raises(RuntimeError, match="crc32c checksum do not match"):
        recording.get_item_metadata(0)


def test_append_samples_extends_unbatched_time_axis_with_capture(
    tmp_path: Path,
) -> None:
    """append_samples should extend unbatched recordings along time.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store_path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(store_path, overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=False,
        sample_shape=(2, 4),
    )
    appended = np.arange(6, dtype=np.float32).reshape(2, 3)

    recording.append_samples(
        appended,
        capture={"core:datetime": "2026-06-01T00:00:00Z"},
    )

    assert recording.samples.shape == (2, 7)
    assert recording.sample_shape == (2, 7)
    assert recording.sample_count == 7
    assert recording.global_metadata["sigmf-zarr:sample-shape"] == [2, 7]
    np.testing.assert_array_equal(recording.samples[:, 4:7], appended)
    assert recording.captures == [
        {
            "core:datetime": "2026-06-01T00:00:00Z",
            "core:sample_start": 4,
        }
    ]

    reopened = SigMFZarrStore.open(store_path, mode="r+").recordings["rec"]
    assert reopened.sample_shape == (2, 7)
    assert reopened.sample_count == 7


def test_append_samples_rejects_unbatched_non_time_axis_change(
    tmp_path: Path,
) -> None:
    """append_samples should reject unbatched non-time axis changes.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=False,
        sample_shape=(4, 2, 8),
        sample_axes=("channel", "iq", "time"),
    )

    with pytest.raises(ValueError, match="Expected 'channel' axis length 4"):
        recording.append_samples(np.zeros((5, 2, 3), dtype=np.float32))


def test_recording_add_index_records_axis_metadata(tmp_path: Path) -> None:
    """Recording indexes should describe the metadata they materialize.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 8),
    )
    recording.append_samples(np.zeros((3, 2, 8), dtype=np.float32))

    index = recording.add_index(
        "snr_db",
        np.array([0, 2, 4], dtype=np.int16),
        axis="item",
        field="radioml:snr",
        unit="dB",
    )

    np.testing.assert_array_equal(
        index[:],
        np.array([0, 2, 4], dtype=np.int16),
    )
    assert dict(index.attrs) == {
        "axis": "item",
        "field": "radioml:snr",
        "kind": "metadata",
        "unit": "dB",
    }
    np.testing.assert_array_equal(recording.index("snr_db")[:], index[:])


def test_recording_add_index_stores_label_metadata(tmp_path: Path) -> None:
    """Recording indexes should support label lookup metadata.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
    )
    recording.append_samples(np.zeros((2, 2, 4), dtype=np.float32))

    index = recording.add_index(
        "mod_class_id",
        np.array([0, 1], dtype=np.int16),
        axis="item",
        field="radioml:mod_class",
        labels=["AM-DSB", "BPSK"],
    )

    assert dict(index.attrs) == {
        "axis": "item",
        "field": "radioml:mod_class",
        "kind": "metadata",
        "labels": ["AM-DSB", "BPSK"],
    }


def test_recording_add_index_rejects_axis_length_mismatch(
    tmp_path: Path,
) -> None:
    """Recording indexes should match the indexed axis length.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=False,
        sample_shape=(2, 8),
    )

    with pytest.raises(
        ValueError, match="does not match axis 'time' length 8"
    ):
        recording.add_index(
            "snr_db",
            np.array([0, 2], dtype=np.int16),
            axis="time",
            field="radioml:snr",
        )


def test_decode_json_index_rejects_non_object_entries(tmp_path: Path) -> None:
    """Decoded index entries must be finite JSON objects.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    store.add_index("good", np.array(['{"a": 1}', "{}"]))
    assert store.decode_json_index("good") == [{"a": 1}, {}]
    for name, entries in (
        ("list", ['{"a": 1}', "[1, 2]"]),
        ("nan", ['{"a": NaN}']),
        ("text", ["not json"]),
    ):
        store.add_index(name, np.array(entries))
        with pytest.raises(ValueError, match=f"index '{name}' entry"):
            store.decode_json_index(name)


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_object_indexes_require_strings(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Object index values must not be converted to text with str().

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    recording = store.recordings.create(
        "rec", batched=True, sample_shape=(4,), sample_axes=("time",)
    )
    recording.append_samples(np.zeros((3, 4), dtype=np.float32))
    recording.add_index(
        "mixed",
        np.array(["a", "b", "c"], dtype=object),
        axis="item",
        field="t:m",
    )
    store.update_integrity()
    for values in (
        np.array([7, "seven", None], dtype=object),
        np.array(["a", "b", None], dtype=object),
    ):
        for overwrite in (False, True):
            with pytest.raises(ValueError, match="must be strings"):
                recording.add_index(
                    "mixed" if overwrite else "new",
                    values,
                    axis="item",
                    field="t:m",
                    overwrite=overwrite,
                )
    with pytest.raises(ValueError, match=r"json\.dumps"):
        store.add_index("objects", np.array([{"a": 1}, {"b": None}]))
    assert recording.index("mixed")[:].tolist() == ["a", "b", "c"]
    assert "new" not in recording.indexes
    assert "objects" not in store.indexes
    assert store.verify_integrity()


def test_recording_open_rejects_invalid_sample_axes(tmp_path: Path) -> None:
    """Opening should reject invalid sample-axis metadata.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=False,
        sample_shape=(2, 16),
    )
    metadata = dict(recording.global_metadata)
    metadata["sigmf-zarr:sample-axes"] = ["item", "time"]
    recording._raw_group.attrs["global"] = metadata

    with pytest.raises(ValueError, match="reserved axis 'item'"):
        store.recordings.open("rec")


def test_item_metadata_presence_is_derived_from_array(tmp_path: Path) -> None:
    """Item metadata presence should not require a redundant global flag.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 4),
    )
    recording.append_samples(
        np.zeros((1, 2, 4), dtype=np.float32),
        item_metadata=[None],
    )
    assert "sigmf-zarr:has-item-metadata" not in recording.global_metadata
    assert store.recordings.open("rec").has_item_metadata is True


def test_recording_open_rejects_mismatched_channel_groups(
    tmp_path: Path,
) -> None:
    """Opening should reject channel groups that do not match the axis.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        sample_shape=(2, 2, 4),
        sample_axes=("channel", "iq", "time"),
    )
    del recording._channels_group["1"]

    with pytest.raises(
        ValueError, match=r"groups \['0'\] do not match channels '0' to '1'"
    ):
        store.recordings.open("rec")


def test_recording_open_rejects_mismatched_checksum_metadata(
    tmp_path: Path,
) -> None:
    """Opening should reject checksum declarations without matching codecs.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        sample_shape=(2, 4),
    )
    metadata = dict(recording.global_metadata)
    metadata["sigmf-zarr:checksum"] = None
    recording._raw_group.attrs["global"] = metadata

    with pytest.raises(
        ValueError, match="does not match sample codec checksum"
    ):
        store.recordings.open("rec")


def test_recording_creation_replaces_supplied_zarr_metadata(
    tmp_path: Path,
) -> None:
    """Creation should replace caller-supplied SigMF-Zarr metadata.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(4,),
        global_metadata={
            "core:extensions": [
                {
                    "name": "sigmf-zarr",
                    "version": "stale",
                    "optional": False,
                },
                {
                    "name": "other-extension",
                    "version": "1.0.0",
                    "optional": True,
                },
            ],
            "sigmf-zarr:dtype": "<i2",
            "sigmf-zarr:sample-shape": [999],
            "sigmf-zarr:sample-axes": ["time"],
        },
    )

    assert recording.batched is True
    assert recording.global_metadata["sigmf-zarr:dtype"] == "<f4"
    assert recording.global_metadata["sigmf-zarr:sample-shape"] == [4]
    assert recording.global_metadata["sigmf-zarr:sample-axes"] == ["time"]
    assert recording.global_metadata["core:extensions"] == [
        {
            "name": "other-extension",
            "version": "1.0.0",
            "optional": True,
        },
        {
            "name": "sigmf-zarr",
            "version": "0.1.0",
            "optional": True,
        },
    ]


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_extension_updates_preserve_the_managed_declaration(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Extension edits retain the storage declaration and other namespaces.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    recording = store.recordings.create("rec", sample_shape=(4,))
    own = SigMFRecording._zarr_extension_declaration()
    other = {"name": "other", "version": "1.0.0", "optional": True}
    stale = {"name": "sigmf-zarr", "version": "stale", "optional": False}
    for declarations in ([], [other], [stale, other, stale]):
        recording.set_global_field("core:extensions", declarations)
        expected = [other, own] if other in declarations else [own]
        assert recording.global_metadata["core:extensions"] == expected
        assert (
            store.recordings["rec"].global_metadata
            == recording.global_metadata
        )
        store.update_integrity()
        assert store.verify_integrity()
    original_hash = store.metadata_sha512
    with pytest.raises(ValueError, match="core:extensions"):
        recording.set_global_field("core:extensions", ["invalid"])
    assert store.metadata_sha512 == original_hash
    assert store.verify_integrity()


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    "declarations",
    [
        [],
        [{"name": "sigmf-zarr", "version": "wrong", "optional": True}],
        [{"name": "sigmf-zarr", "version": "0.1.0", "optional": False}],
        [{"name": "sigmf-zarr", "version": "0.1.0", "optional": 1}],
        [SigMFRecording._zarr_extension_declaration()] * 2,
    ],
)
def test_open_rejects_invalid_storage_extension_declarations(
    tmp_path: Path, zarr_format: ZarrFormat, declarations: list[JSONValue]
) -> None:
    """A matching integrity hash does not establish schema conformance.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        declarations: Missing, contradictory, or duplicated declarations.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    recording = store.recordings.create("rec", sample_shape=(4,))
    metadata = dict(recording.global_metadata)
    metadata["core:extensions"] = declarations
    recording._raw_group.attrs["global"] = metadata
    recording.update_integrity()
    store.update_metadata_integrity()
    with pytest.raises(ValueError, match="core:extensions must declare"):
        store.recordings.open("rec")


def test_set_global_field_rejects_managed_storage_fields(
    tmp_path: Path,
) -> None:
    """Storage fields must stay consistent with the sample array.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    recording = store.recordings.create("rec", sample_shape=(2, 8))
    original = recording.global_metadata
    for key, value in (
        ("sigmf-zarr:sample-shape", [3]),
        ("sigmf-zarr:sample-axes", ["time", "iq"]),
        ("sigmf-zarr:dtype", "<i2"),
    ):
        with pytest.raises(ValueError, match="managed by the recording"):
            recording.set_global_field(key, value)
    assert recording.global_metadata == original
    assert store.recordings["rec"].sample_shape == (2, 8)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("core:sample_rate", "fast"),
        ("core:sample_rate", 2**64),
        ("core:version", 7),
        ("core:datatype", "float32"),
        ("core:offset", -1),
    ],
)
def test_set_global_field_rejects_values_that_validation_rejects(
    tmp_path: Path, key: str, value: JSONValue
) -> None:
    """The managed setter must not store a field that fails validation.

    Args:
        tmp_path: Pytest temporary path fixture.
        key: Global field to set.
        value: Value that violates the SigMF schema.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    recording = store.recordings.create("rec", sample_shape=(8,))
    store.update_integrity()
    original = recording.global_metadata
    with pytest.raises(ValueError, match="SigMF schema"):
        recording.set_global_field(key, value)
    assert recording.global_metadata == original
    assert validate_store(store, require_integrity=True).valid


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_object_strings_keep_trailing_nul_characters(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Object string values must be stored exactly.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    values = np.array(["a\x00", "b\x00\x00", "c"], dtype=object)
    store.add_index("names", values)
    recording = store.recordings.create("rec", batched=True, sample_shape=(2,))
    recording.append_samples(np.zeros((3, 2), np.float32))
    recording.add_index("labels", values, axis="item", field="test:label")
    assert list(store.index("names")[:]) == list(values)
    assert list(recording.index("labels")[:]) == list(values)


@pytest.mark.parametrize(
    "extent", [np.timedelta64(1, "ns"), np.timedelta64(1, "D")]
)
def test_duration_cannot_start_replacement(
    tmp_path: Path, extent: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject a duration before moving a recording or a managed array.

    Args:
        tmp_path: Temporary store directory.
        extent: Duration passed as an array extent.
        monkeypatch: Instrument the recording's transaction boundary.
    """
    with SigMFZarrStore.create(tmp_path / "shape.zarr") as store:
        rec = store.recordings.create("rec", sample_shape=(2,))
        rec.add_extension_array("test/data", [1, 2])
        rec.add_index("values", [1, 2], axis="time", field="test:id")
        store.update_integrity()

        def unexpected_replacement(*args: object, **kwargs: object) -> None:
            """Fail if invalid extents reach the mutation boundary.

            Args:
                *args: Positional arguments supplied by the caller.
                **kwargs: Keyword arguments supplied by the caller.
            """
            pytest.fail("Invalid dimensions started a replacement transaction")

        monkeypatch.setattr(
            "sigmf_zarr.store._recording.replacement_transaction",
            unexpected_replacement,
        )
        with pytest.raises(ValueError, match="integer"):
            store.recordings.create(
                "rec", sample_shape=(extent,), overwrite=True
            )
        with pytest.raises(ValueError, match="integer"):
            rec.add_extension_array(
                "test/data", [3, 4], chunks=(extent,), overwrite=True
            )
        with pytest.raises(ValueError, match="integer"):
            rec.add_index(
                "values",
                [3, 4],
                axis="time",
                field="test:id",
                chunks=(extent,),
                overwrite=True,
            )
        assert store.verify_integrity()


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_numpy_integer_dimensions_are_accepted(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """NumPy integers in shapes, chunks, and shards must act as integers.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    # Typed callers pass int, but NumPy integers must behave the same.
    two: Any = np.int64(2)
    four: Any = np.int64(4)
    recording = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(two, four),
        sample_axes=("channel", "time"),
        sample_chunks=(two, two, four),
        sample_shards=(four, two, four) if zarr_format == 3 else None,
    )
    recording.append_samples(np.ones((4, 2, 4), np.float32))
    store.add_index("ids", np.arange(4), chunks=(two,))
    recording.add_extension_array(
        "test/values",
        np.zeros(8),
        chunks=(two,),
        shards=(four,) if zarr_format == 3 else None,
    )
    assert recording.sample_shape == (2, 4)
    assert recording.global_metadata["sigmf-zarr:sample-shape"] == [2, 4]
    assert validate_store(store).valid


def test_recording_open_rejects_invalid_sample_shape_rank(
    tmp_path: Path,
) -> None:
    """Opening should reject sample shapes that disagree with axes.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr", overwrite=True)
    recording = store.recordings.create(
        "rec",
        batched=False,
        sample_shape=(16, 2),
    )
    metadata = dict(recording.global_metadata)
    metadata["sigmf-zarr:sample-shape"] = [16, 2, 1]
    recording._raw_group.attrs["global"] = metadata

    with pytest.raises(ValueError, match="same length as sample_shape"):
        store.recordings.open("rec")


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("dtype", ["U", "O"])
def test_recording_extensions_store_variable_length_utf8(
    tmp_path: Path, zarr_format: ZarrFormat, dtype: str
) -> None:
    """Unicode and object strings must retain UTF-8 and variable lengths.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        dtype: NumPy Unicode or object input representation.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    recording = store.recordings.create("rec", sample_shape=(4,))
    values = np.array(["AM", "caf\u00e9"], dtype=dtype)  # codespell:ignore
    recording.add_extension_array("labels", values)
    labels = recording.extensions["labels"]
    assert isinstance(labels, ReadOnlyArray)
    np.testing.assert_array_equal(labels[:], values)
    with recording.mutate_extensions() as group:
        writable_labels = group["labels"]
        assert isinstance(writable_labels, Array)
        writable_labels[0] = "A much longer label"
    updated_labels = recording.extensions["labels"]
    assert isinstance(updated_labels, ReadOnlyArray)
    np.testing.assert_array_equal(
        updated_labels[:],
        ["A much longer label", "caf\u00e9"],  # codespell:ignore
    )


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_store_string_index_uses_variable_length_utf8(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Store-wide string indexes should use variable-length UTF-8 storage.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )

    index = store.add_index("labels", np.array(["AM-DSB", "BPSK"]))

    assert index.shape == (2,)
    assert index.chunks == (2,)
    assert list(index[:]) == ["AM-DSB", "BPSK"]
    if zarr_format == 3:
        assert isinstance(index.serializer, VLenUTF8Codec)
    else:
        assert any(
            codec.codec_id == "vlen-utf8"
            for codec in index.metadata.filters or ()
        )


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_open_rejects_boolean_schema_version(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """The JSON value `true` is not the schema version `1`.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    store_path = tmp_path / "store.zarr"
    SigMFZarrStore.create(store_path, zarr_format=zarr_format)
    zarr.open_group(store_path, mode="r+").attrs["schema_version"] = True

    with pytest.raises(ValueError, match="schema version"):
        SigMFZarrStore.open(store_path)
    with pytest.raises(ValueError, match="schema version"):
        validate_store(store_path)


def test_decode_json_index_rejects_deep_entries(tmp_path: Path) -> None:
    """An entry too deep for the JSON decoder raises `ValueError`.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    depth = 100_000
    # Nest objects, not arrays, so that an interpreter whose decoder accepts
    # this depth reaches the depth check rather than the object check.
    deep = '{"a":' * depth + "0" + "}" * depth
    store.add_index("deep", np.array([deep, "{}"]))

    with pytest.raises(ValueError, match=DEEP_MESSAGE):
        store.decode_json_index("deep")


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    "dtype",
    ["U8", "S4", "M8[ns]", "m8[ns]", "V8", "O", [("a", "<f4"), ("b", "<f4")]],
)
def test_recording_creation_rejects_non_numeric_sample_dtypes(
    tmp_path: Path, zarr_format: ZarrFormat, dtype: npt.DTypeLike
) -> None:
    """Sample dtypes must be Boolean, integer, floating point, or complex.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        dtype: Sample dtype that no sample write could fill.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    with pytest.raises(ValueError, match="floating-point, or complex"):
        store.recordings.create("rec", sample_shape=(4,), sample_dtype=dtype)
    assert "rec" not in store.recordings


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_validation_reports_non_numeric_sample_dtype(
    tmp_path: Path, zarr_format: ZarrFormat
) -> None:
    """Validation must report a stored date-time sample array.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
    """
    path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(path, zarr_format=zarr_format)
    store.recordings.create("rec", sample_shape=(4,), sample_checksum=None)
    store.close()
    group = zarr.open_group(path / "recordings" / "rec", mode="r+")
    del group["samples"]
    group.create_array("samples", shape=(4,), dtype="<m8[ns]", chunks=(4,))
    metadata = dict(cast(JSONObject, group.attrs["global"]))
    metadata["sigmf-zarr:dtype"] = "<m8[ns]"
    group.attrs["global"] = metadata

    result = validate_store(path)
    assert result.valid is False
    assert any(
        "is not a Boolean, integer, floating-point, or complex dtype"
        in issue.message
        for issue in result.issues
    )


@pytest.mark.parametrize(
    "position",
    [
        True,
        np.bool_(False),
        1.0,
        "0",
        None,
        np.timedelta64(1, "ns"),
        np.timedelta64(1, "D"),
    ],
)
def test_item_metadata_positions_must_be_integers(
    tmp_path: Path, position: object
) -> None:
    """Item positions must be checked before any read or write.

    Args:
        tmp_path: Pytest temporary path fixture.
        position: Non-integer or Boolean item position.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    recording = store.recordings.create("rec", batched=True, sample_shape=(4,))
    recording.append_samples(np.zeros((2, 4), dtype=np.float32))
    recording.set_item_metadata([{"global": {"test:x": 1}}, None])
    store.update_integrity()
    loose = cast(Any, recording)
    with pytest.raises(TypeError, match="non-Boolean integers"):
        loose.get_item_metadata(position)
    with pytest.raises(TypeError, match="non-Boolean integers"):
        loose.set_item_metadata_entry(position, {"global": {"test:x": 2}})
    with pytest.raises(TypeError, match="non-Boolean integers"):
        loose.resolved_item_metadata(position)
    with pytest.raises(TypeError, match="must be a slice"):
        loose.set_item_metadata_slice(position, [None])
    assert recording.get_item_metadata(np.int64(-2)) == {
        "global": {"test:x": 1}
    }
    assert recording.get_item_metadata(1) == {}
    assert store.verify_integrity()


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    "data",
    [
        np.float32(1.5),
        np.arange(12, dtype=np.int16).reshape(3, 4),
        np.arange(24, dtype=np.float64).reshape(2, 3, 4),
        np.array("text"),
        np.array([["a", "bc"], ["def", ""]]),
    ],
    ids=["scalar", "matrix", "cube", "scalar-text", "text-matrix"],
)
def test_extension_arrays_default_chunks_for_any_rank(
    tmp_path: Path, zarr_format: ZarrFormat, data: npt.NDArray[Any]
) -> None:
    """Default extension chunks must match the rank of the data.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        data: Extension values of rank other than one.
    """
    path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(path, zarr_format=zarr_format)
    recording = store.recordings.create("rec", sample_shape=(4,))
    array = recording.add_extension_array("values", data)
    assert array.shape == data.shape
    assert len(array.chunks) == data.ndim
    stored = np.asarray(array[...])
    if data.dtype.kind == "U":
        assert stored.tolist() == data.tolist()
    else:
        np.testing.assert_array_equal(stored, data)
    store.update_integrity()
    assert store.verify_integrity()
    assert validate_store(path).valid is True


@pytest.mark.parametrize(
    ("zarr_format", "compressor", "expected"),
    [
        (3, Blosc(cname="lz4", clevel=7, shuffle=Blosc.BITSHUFFLE), None),
        (3, Zstd(level=4), None),
        (3, GZip(level=3), None),
        (2, GzipCodec(level=3), GZip(level=3)),
        (2, ZstdCodec(level=4), Zstd(level=4)),
    ],
    ids=["v3-blosc", "v3-zstd", "v3-gzip", "v2-gzip", "v2-zstd"],
)
def test_compressors_translate_between_formats(
    tmp_path: Path,
    zarr_format: ZarrFormat,
    compressor: object,
    expected: object,
) -> None:
    """Equivalent compressors must work in both Zarr formats.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        compressor: Compressor in the other format's representation.
        expected: Format-2 numcodecs codec, or None for Zarr format 3.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    recording = store.recordings.create(
        "rec",
        sample_shape=(4,),
        sample_compressor=cast(Any, compressor),
        sample_checksum=None,
    )
    recording.set_samples(np.arange(4, dtype=np.float32))
    extension = recording.add_extension_array(
        "values", np.arange(8), compressor=cast(Any, compressor)
    )
    piped = recording.add_extension_array(
        "piped", np.arange(8), compressors=cast(Any, compressor)
    )
    for array in (recording.samples, extension, piped):
        codecs = cast(tuple[Any, ...], array.compressors)
        assert len(codecs) == 1
        if expected is not None:
            assert codecs[0] == expected
            continue
        if isinstance(compressor, Blosc):
            blosc = codecs[0]
            assert isinstance(blosc, BloscCodec)
            # Some zarr releases store these settings as enums, others as
            # strings.
            cname = getattr(blosc.cname, "value", blosc.cname)
            shuffle = getattr(blosc.shuffle, "value", blosc.shuffle)
            assert (cname, blosc.clevel, shuffle) == ("lz4", 7, "bitshuffle")
        elif isinstance(compressor, Zstd):
            assert codecs[0] == ZstdCodec(level=4)
        else:
            assert codecs[0] == GzipCodec(level=3)
    np.testing.assert_array_equal(recording.samples[:], np.arange(4))
    np.testing.assert_array_equal(extension[:], np.arange(8))


@pytest.mark.parametrize(
    ("zarr_format", "compressor", "match"),
    [
        (3, LZ4(), "numcodecs Blosc, Zstd, or GZip"),
        (3, "zstd", "Zarr format 3"),
        (2, {"name": "zstd"}, "numcodecs codec"),
        (2, Crc32cCodec(), "GzipCodec"),
    ],
    ids=["v3-lz4", "v3-string", "v2-mapping", "v2-crc32c"],
)
def test_unsupported_compressors_name_accepted_forms(
    tmp_path: Path,
    zarr_format: ZarrFormat,
    compressor: object,
    match: str,
) -> None:
    """A compressor without an equivalent must raise one clear error.

    Args:
        tmp_path: Pytest temporary path fixture.
        zarr_format: Physical Zarr format to create.
        compressor: Compressor with no equivalent in the format.
        match: Expected part of the error message.
    """
    store = SigMFZarrStore.create(
        tmp_path / "store.zarr", zarr_format=zarr_format
    )
    with pytest.raises(ValueError, match=match):
        store.recordings.create(
            "rec", sample_shape=(4,), sample_compressor=cast(Any, compressor)
        )
    recording = store.recordings.create("other", sample_shape=(4,))
    with pytest.raises(ValueError, match=match):
        recording.add_extension_array(
            "values", [1, 2], compressor=cast(Any, compressor)
        )
    assert "values" not in recording.extensions


def test_set_global_field_rejects_unencodable_keys(tmp_path: Path) -> None:
    """A key with a lone surrogate must not break the next open.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(path)
    recording = store.recordings.create("rec", sample_shape=(4,))
    with pytest.raises(ValueError, match="lone surrogates"):
        recording.set_global_field("test:\ud800", 1)
    assert "test:\ud800" not in recording.global_metadata
    SigMFZarrStore.open(path).recordings.open("rec")


def test_mutate_samples_restores_resized_array(tmp_path: Path) -> None:
    """Resizing inside a sample mutation is rejected and undone.

    Args:
        tmp_path: Pytest temporary path fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    recording = store.recordings.create("rec", sample_shape=(4,))
    with (
        pytest.raises(ValueError, match="cannot resize"),
        recording.mutate_samples() as samples,
    ):
        samples.resize((8,))
    reopened = SigMFZarrStore.open(tmp_path / "store.zarr")["rec"]
    assert isinstance(reopened, SigMFRecording)
    assert reopened.samples.shape == (4,)
