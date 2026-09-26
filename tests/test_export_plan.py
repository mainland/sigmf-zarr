"""Export preflight makes sample checks and metadata dispositions explicit."""

from pathlib import Path

import pytest

import sigmf_zarr.sigmf as sigmf_module
from sigmf_zarr.export_plan import plan_sigmf_export
from sigmf_zarr.store import SigMFZarrStore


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
