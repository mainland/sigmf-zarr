"""Named split creation and caller-managed group validation."""

from __future__ import annotations

from sigmf_zarr.splits import _encode_assignments


def test_encode_declared_partitions() -> None:
    """Map names to their positions in the declared vocabulary."""
    ids = _encode_assignments(["test", "train", "test"], ["train", "test"])
    assert ids.tolist() == [1, 0, 1]
