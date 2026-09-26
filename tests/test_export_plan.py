"""Export preflight makes sample checks and metadata dispositions explicit."""

from pathlib import Path

import numpy as np
import pytest

import sigmf_zarr.sigmf as sigmf_module
from sigmf_zarr.export_plan import plan_sigmf_export
from sigmf_zarr.sigmf import export_sigmf
from sigmf_zarr.store import SigMFZarrStore


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("datatype", ["rf32_le", "cf32_le", "ci16_le"])
def test_custom_sample_axes_are_rejected_before_export(
    tmp_path: Path, batched: bool, datatype: str
) -> None:
    """Unsupported axes must not flatten into additional time samples.

    Args:
        tmp_path: Temporary source and destination paths.
        batched: Whether export selects one item from a batch.
        datatype: Real, complex floating-point, or complex integer encoding.
    """
    axes: tuple[str, ...] = ("frequency", "time")
    shape: tuple[int, ...] = (3, 4)
    if datatype.startswith("c"):
        axes = ("frequency", "iq", "time")
        shape = (3, 2, 4)
    with SigMFZarrStore.create(tmp_path / "source.zarr") as store:
        recording = store.recordings.create(
            "rec",
            batched=batched,
            sample_shape=shape,
            sample_axes=axes,
            global_metadata={"core:datatype": datatype},
        )
        if batched:
            recording.append_samples(np.ones((1, *shape), dtype=np.float32))
        else:
            recording.set_samples(np.ones(shape, dtype=np.float32))
        item = 0 if batched else None
        for verify_samples in (False, True):
            plan = plan_sigmf_export(
                store, "rec", item_index=item, verify_samples=verify_samples
            )
            assert not plan.lossless
            assert not plan.samples_verified
            assert "cannot represent sample axes" in plan.rejected[0]
        target = tmp_path / "out.sigmf-meta"
        for allow_lossy in (False, True):
            with pytest.raises(
                ValueError, match="cannot represent sample axes"
            ):
                export_sigmf(
                    store,
                    "rec",
                    target,
                    item_index=item,
                    allow_lossy=allow_lossy,
                    force=True,
                )
            assert not target.exists()
            assert not target.with_suffix(".sigmf-data").exists()


def test_preflight_reports_encoding_failure(tmp_path: Path) -> None:
    """Lossy sample conversion is a rejection, not an authorized omission.

    Args:
        tmp_path: Temporary directory.
    """
    with SigMFZarrStore.create(tmp_path / "source.zarr") as store:
        recording = store.recordings.create(
            "rec",
            sample_shape=(1,),
            sample_axes=("time",),
            global_metadata={"core:datatype": "ri8"},
        )
        with recording.mutate_samples() as samples:
            samples[:] = 0.5
        before = recording.metadata()
        plan = plan_sigmf_export(store, "rec")
        assert "cannot be represented" in plan.rejected[0]
        assert not plan.lossless
        assert recording.metadata() == before
        with pytest.raises(KeyError):
            plan_sigmf_export(store, "missing")
        assert "missing" not in store.recordings


def test_preflight_rejects_invalid_core_metadata(tmp_path: Path) -> None:
    """A sample-compatible export must still satisfy the SigMF core schema.

    Args:
        tmp_path: Temporary directory.
    """
    with SigMFZarrStore.create(tmp_path / "source.zarr") as store:
        store.recordings.create(
            "rec",
            sample_shape=(2,),
            sample_axes=("time",),
            global_metadata={
                "core:datatype": "rf32_le",
                "core:sample_rate": "unknown",
            },
        )
        plan = plan_sigmf_export(store, "rec")
        assert plan.rejected
        assert not plan.samples_verified


def test_preflight_does_not_hide_internal_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only export rejections become plan diagnostics.

    Args:
        tmp_path: Temporary directory.
        monkeypatch: Pytest monkeypatch fixture.
    """

    def broken(*args: object, **kwargs: object) -> None:
        """Fail as a programming error would.

        Args:
            *args: Ignored positional arguments.
            **kwargs: Ignored keyword arguments.

        Raises:
            TypeError: Always.
        """
        raise TypeError("internal failure")

    monkeypatch.setattr(sigmf_module, "_export_metadata", broken)
    with SigMFZarrStore.create(tmp_path / "source.zarr") as store:
        store.recordings.create(
            "rec",
            sample_shape=(2,),
            sample_axes=("time",),
            global_metadata={"core:datatype": "rf32_le"},
        )
        with pytest.raises(TypeError, match="internal failure"):
            plan_sigmf_export(store, "rec")
