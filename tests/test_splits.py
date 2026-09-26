"""Named split creation and caller-managed group validation."""

from __future__ import annotations

import pytest

from sigmf_zarr.splits import _check_partition, _encode_assignments


def test_encode_declared_partitions() -> None:
    """Map names to their positions in the declared vocabulary."""
    ids = _encode_assignments(["test", "train", "test"], ["train", "test"])
    assert ids.tolist() == [1, 0, 1]


def test_one_group_stays_in_one_partition() -> None:
    """Repeated observations of a group must agree on its partition."""
    seen: dict[int | str, int] = {}
    _check_partition("source", 0, seen, kind="group")
    _check_partition("source", 0, seen, kind="group")
    with pytest.raises(ValueError, match="partition"):
        _check_partition("source", 1, seen, kind="group")
