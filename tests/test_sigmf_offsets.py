"""Absolute sample coordinates survive standard SigMF interchange."""

from pathlib import Path

import pytest

from sigmf_zarr.sigmf import export_sigmf
from sigmf_zarr.store import SigMFZarrStore


def test_export_rejects_schema_violations_before_writing(
    tmp_path: Path,
) -> None:
    """Schema violations must raise ValueError before any output exists.

    Args:
        tmp_path: Temporary directory fixture.
    """
    store = SigMFZarrStore.create(tmp_path / "store.zarr")
    store.recordings.create(
        "rec",
        sample_shape=(100,),
        global_metadata={"core:datatype": "rf32_le", "core:version": "1.2.0"},
        annotations=[
            {"core:sample_start": 50, "core:sample_count": 1},
            {"core:sample_start": 10, "core:sample_count": 1},
        ],
    )
    with pytest.raises(ValueError, match="SigMF schema"):
        export_sigmf(store, "rec", tmp_path / "out")
    assert not list(tmp_path.glob("out.*"))
