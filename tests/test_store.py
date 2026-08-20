"""Tests for store-level helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from sigmf_zarr.store import SigMFZarrStore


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
    """Unbatched chunking should keep the original sample shape."""
    chunks = SigMFZarrStore.default_sample_chunks(
        "float32",
        (4096, 512),
        1,
        batched=False,
        target_chunk_bytes=1_048_576,
    )

    assert chunks == (4096, 512)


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


def test_resource_name_is_one_child() -> None:
    """Reject paths before interpreting the name as a Zarr key."""
    from sigmf_zarr.store._common import _validate_resource_name

    _validate_resource_name("part-1", kind="recording")
    with pytest.raises(ValueError, match="single nonempty"):
        _validate_resource_name("part/1", kind="recording")


def test_index_validity_requires_a_boolean() -> None:
    """Reject a numeric validity marker despite equality with True."""
    from sigmf_zarr.store._common import index_marker_error

    assert index_marker_error("snr", {}) is None
    assert index_marker_error("snr", {"sigmf-zarr:valid": True}) is None
    assert index_marker_error("snr", {"sigmf-zarr:valid": 1}) is not None


def test_batched_chunks_fit_the_item_shard() -> None:
    """Keep the I/Q and time dimensions intact within a batch shard."""
    from sigmf_zarr.store._recording import SigMFRecording

    chunks = SigMFRecording._default_creation_chunks(
        "float32",
        (2, 8),
        sample_axes=("iq", "time"),
        batched=True,
        sample_shards=(16, 2, 8),
    )
    assert chunks[1:] == (2, 8)
    assert 16 % chunks[0] == 0


def test_sample_checksum_follows_compression() -> None:
    """Check the bytes produced by the preceding compressor."""
    from zarr.codecs import Crc32cCodec, ZstdCodec

    from sigmf_zarr.store._recording import SigMFRecording

    codecs = SigMFRecording._sample_compressors(
        "auto", sample_checksum="crc32c"
    )
    assert isinstance(codecs, tuple)
    assert [type(codec) for codec in codecs] == [ZstdCodec, Crc32cCodec]


def test_axis_count_matches_sample_rank() -> None:
    """Reject an axis declaration that omits a dimension."""
    from sigmf_zarr.store._recording import SigMFRecording

    assert SigMFRecording._normalize_sample_axes(
        (2, 8), sample_axes=("iq", "time")
    ) == ("iq", "time")
    with pytest.raises(ValueError, match="length"):
        SigMFRecording._normalize_sample_axes((2, 8), sample_axes=("time",))


def test_channel_axis_sets_the_declared_channel_count() -> None:
    """Derive channel count from the named dimension."""
    from sigmf_zarr.store._recording import SigMFRecording

    fields = SigMFRecording._normalize_global_metadata(
        {},
        sample_dtype="float32",
        sample_shape=(3, 8),
        sample_axes=("channel", "time"),
        sample_checksum=None,
    )
    assert fields["sigmf-zarr:num-channels"] == 3


def test_zarr_extension_declaration_is_optional() -> None:
    """SigMF-Zarr metadata should be advisory to classic SigMF readers."""
    from sigmf_zarr.store._recording import SigMFRecording

    declaration = SigMFRecording._zarr_extension_declaration()

    assert declaration["name"] == "sigmf-zarr"
    assert declaration["optional"] is True
