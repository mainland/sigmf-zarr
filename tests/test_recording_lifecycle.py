"""Tests for opening and creating recordings and their default chunks."""

from __future__ import annotations

from sigmf_zarr.store._recording import SigMFRecording


def test_largest_divisor_search_is_bounded_by_chunk_limit() -> None:
    """A large shard extent must not cause a square-root-length search."""
    divisions = [0]

    class CountedInt(int):
        def __mod__(self, divisor: int) -> int:
            divisions[0] += 1
            if divisions[0] > 1024:
                raise AssertionError("divisor search exceeded chunk limit")
            return super().__mod__(divisor)

    value = CountedInt(10**18 + 39)
    result = SigMFRecording._largest_divisor_at_most(value, 1024)
    assert result == max(d for d in range(1, 1025) if int(value) % d == 0)
    assert divisions[0] <= 1024
