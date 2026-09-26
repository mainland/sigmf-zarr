"""End-to-end tests for store inspection, integrity, and export commands."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sigmf_zarr import SigMFZarrStore
from sigmf_zarr.cli.sigmf import SigMFCommand


def run(arguments: list[str]) -> int:
    """Run the command line in process.

    Args:
        arguments: Command-line arguments after the program name.

    Returns:
        Command exit status.
    """
    return int(SigMFCommand().run(arguments) or 0)


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    """Create a store with three recordings and one collection.

    Args:
        tmp_path: Pytest temporary path fixture.

    Returns:
        Store path.
    """
    path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(path)
    for name in ("a", "b", "c"):
        recording = store.recordings.create(
            name,
            sample_shape=(4,),
            global_metadata={"core:datatype": "rf32_le"},
            captures=[{"core:sample_start": 0}],
        )
        recording.set_samples(np.arange(4, dtype=np.float32))
    store.collections.create("pair", recording_ids=["a", "b"])
    return path


def test_listing_and_info_commands(
    store_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Listing and information commands report store resources.

    Args:
        store_path: Example store path.
        capsys: Pytest capture fixture.
    """
    assert run(["store", str(store_path), "recordings"]) == 0
    assert capsys.readouterr().out.split() == ["a", "b", "c"]
    assert run(["store", str(store_path), "collections"]) == 0
    assert capsys.readouterr().out.split() == ["pair"]

    assert run(["store", str(store_path), "recording", "a", "info"]) == 0
    assert "name='a'" in capsys.readouterr().out
    assert run(["store", str(store_path), "info", "--format", "json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["recordings"] == ["a", "b", "c"]

    assert (
        run(
            [
                "store",
                str(store_path),
                "collection",
                "pair",
                "info",
                "--format",
                "json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["recording_ids"] == ["a", "b"]


def test_missing_recording_is_reported_by_name(
    store_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing resource exits with a readable command-line error.

    Args:
        store_path: Example store path.
        capsys: Pytest capture fixture.
    """
    with pytest.raises(SystemExit) as exit_info:
        run(["store", str(store_path), "recording", "missing", "info"])
    assert exit_info.value.code == 2
    assert "not found: 'missing'" in capsys.readouterr().err


def test_untrusted_names_cannot_forge_output_lines(
    store_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Line feeds in names print as escapes, never as new output lines.

    Args:
        store_path: Example store path.
        capsys: Pytest capture fixture.
    """
    forged = "a\nforged-recording"
    recordings = store_path / "recordings"
    (recordings / "c").rename(recordings / forged)
    assert run(["store", str(store_path), "recordings"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "a",
        "a\\nforged-recording",
        "b",
    ]


def test_recording_json_counts_samples_and_items(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Recording JSON reports time samples and items separately.

    Args:
        tmp_path: Pytest temporary path fixture.
        capsys: Pytest capture fixture.
    """
    path = tmp_path / "store.zarr"
    with SigMFZarrStore.create(path) as store:
        single = store.recordings.create(
            "single",
            sample_shape=(400,),
            global_metadata={"core:datatype": "rf32_le"},
        )
        single.set_samples(np.zeros(400, dtype=np.float32))
        batch = store.recordings.create(
            "batch",
            batched=True,
            sample_shape=(5,),
            global_metadata={"core:datatype": "rf32_le"},
        )
        batch.append_samples(np.zeros((3, 5), dtype=np.float32))

    counts = {}
    for name in ("single", "batch"):
        arguments = ["store", str(path), "recording", name, "info"]
        assert run([*arguments, "--format", "json"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert "num_samples" not in result
        counts[name] = (result["sample_count"], result["item_count"])
    assert counts == {"single": (400, 1), "batch": (5, 3)}
