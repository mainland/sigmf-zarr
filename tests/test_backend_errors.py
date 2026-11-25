"""Tests for the store backend error boundary."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import fsspec
import numpy as np
import pytest
from fsspec.asyn import AsyncFileSystem
from fsspec.implementations.local import LocalFileSystem
from fsspec.registry import _registry, known_implementations

from sigmf_zarr import SigMFZarrStore
from sigmf_zarr.cli.sigmf import SigMFCommand
from sigmf_zarr.store._backend import backend_store
from sigmf_zarr.validation import validate_store


class BackendFailure(Exception):
    """Library-specific failure that is not a built-in error class."""


class FailingFileSystem(AsyncFileSystem):  # type: ignore[misc]
    """Local files whose sample chunk reads raise `error`."""

    protocol = "failstore"
    """File system protocol registered for the test."""
    error: ClassVar[Exception] = BackendFailure("backend broke")
    """Exception raised when the test reads a sample chunk."""

    def __init__(self, **kwargs: Any) -> None:
        """Create the file system.

        Args:
            **kwargs: Fsspec file system options.
        """
        super().__init__(**kwargs)
        self._local = LocalFileSystem()

    @classmethod
    def _strip_protocol(cls, path: str) -> str:
        """Remove the protocol prefix.

        Args:
            path: Path or URL.

        Returns:
            Absolute local path.
        """
        return str(path).removeprefix("failstore://")

    async def _cat_file(
        self,
        path: str,
        start: int | None = None,
        end: int | None = None,
        **kwargs: Any,
    ) -> bytes:
        """Read a file, failing for sample chunks.

        Args:
            path: File path.
            start: First byte to read.
            end: End of the byte range.
            **kwargs: Ignored options.

        Returns:
            File content.

        Raises:
            Exception: `error`, for a sample chunk.
            FileNotFoundError: If the path does not exist.
        """  # pydoclint noqa: DOC503
        if "/samples/c/" in path:
            raise self.error
        try:
            data: bytes = self._local.cat_file(path, start=start, end=end)
        except NotADirectoryError as exc:
            raise FileNotFoundError(path) from exc
        return data

    async def _info(self, path: str, **kwargs: Any) -> dict[str, Any]:
        """Describe a path.

        Args:
            path: File or directory path.
            **kwargs: Ignored options.

        Returns:
            Local file information.

        Raises:
            FileNotFoundError: If the path does not exist.
        """
        try:
            info: dict[str, Any] = self._local.info(path)
        except NotADirectoryError as exc:
            raise FileNotFoundError(path) from exc
        return info

    async def _ls(self, path: str, detail: bool = True, **kwargs: Any) -> Any:
        """List a directory.

        Args:
            path: Directory path.
            detail: Whether to return information dictionaries.
            **kwargs: Ignored options.

        Returns:
            Listing of the directory.
        """
        return self._local.ls(path, detail=detail)


@pytest.fixture
def failing_store(tmp_path: Path) -> Iterator[str]:
    """Register `FailingFileSystem` and create a store it serves.

    Args:
        tmp_path: Pytest temporary path fixture.

    Yields:
        Store URL.
    """
    path = tmp_path / "store.zarr"
    store = SigMFZarrStore.create(path)
    recording = store.recordings.create(
        "rec",
        sample_shape=(4,),
        global_metadata={"core:datatype": "rf32_le"},
        captures=[{"core:sample_start": 0}],
    )
    recording.set_samples(np.arange(4, dtype=np.float32))
    store.update_integrity()
    fsspec.register_implementation(
        "failstore", FailingFileSystem, clobber=True
    )
    FailingFileSystem.error = BackendFailure("backend broke")
    try:
        yield f"failstore://{path}"
    finally:
        _registry.pop("failstore", None)
        known_implementations.pop("failstore", None)
        FailingFileSystem.clear_instance_cache()


def run(arguments: list[str]) -> int:
    """Run the command line in process.

    Args:
        arguments: Command-line arguments after the program name.

    Returns:
        Command exit status.
    """
    return int(SigMFCommand().run(arguments) or 0)


def test_backend_failure_becomes_chained_oserror(failing_store: str) -> None:
    """A non-built-in backend exception reaches callers as `OSError`.

    Args:
        failing_store: Store URL whose sample reads fail.
    """
    samples = SigMFZarrStore.open(failing_store).recordings.open("rec").samples

    with pytest.raises(OSError, match="BackendFailure: backend broke") as info:
        samples[0]

    assert isinstance(info.value.__cause__, BackendFailure)


def test_validation_reports_backend_failure(failing_store: str) -> None:
    """Validation reports a backend failure as an issue.

    Args:
        failing_store: Store URL whose sample reads fail.
    """
    report = validate_store(failing_store)

    assert any("BackendFailure" in issue.message for issue in report.issues)


def test_command_line_exits_without_traceback(
    failing_store: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command line reports a backend failure with exit status 2.

    Args:
        failing_store: Store URL whose sample reads fail.
        tmp_path: Pytest temporary path fixture.
        capsys: Pytest capture fixture.
    """
    output = str(tmp_path / "out")
    with pytest.raises(SystemExit) as exit_info:
        run(["store", failing_store, "recording", "rec", "export", output])

    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "BackendFailure: backend broke" in err


@pytest.mark.parametrize(
    "error",
    [
        TypeError("bug"),
        AttributeError("bug"),
        NotImplementedError("bug"),
        RecursionError("bug"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_built_in_errors_propagate(
    failing_store: str, error: Exception
) -> None:
    """Built-in error classes cross the boundary unchanged.

    Args:
        failing_store: Store URL whose sample reads fail.
        error: Exception that the backend raises.
    """
    FailingFileSystem.error = error
    samples = SigMFZarrStore.open(failing_store).recordings.open("rec").samples

    with pytest.raises(type(error)) as info:
        samples[0]

    assert info.value is error


def test_unavailable_backend_is_oserror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend package that is not installed raises `OSError`.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    monkeypatch.setitem(
        known_implementations,
        "missingfs",
        {"class": "missing_package.Missing", "err": "Install missing"},
    )
    monkeypatch.delitem(_registry, "missingfs", raising=False)

    with pytest.raises(OSError, match="'missingfs' is unavailable") as info:
        backend_store(
            "simplecache::missingfs://b/x.zarr",
            read_only=True,
            storage_options=None,
        )

    assert isinstance(info.value.__cause__, ImportError)


def test_command_line_reports_unavailable_backend(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command line reports a missing backend on one line.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        capsys: Pytest capture fixture.
    """
    monkeypatch.setitem(
        known_implementations,
        "missingfs",
        {"class": "missing_package.Missing", "err": "Install missing"},
    )
    monkeypatch.delitem(_registry, "missingfs", raising=False)

    with pytest.raises(SystemExit) as exit_info:
        run(["store", "missingfs://b/x.zarr", "validate"])

    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "store backend for 'missingfs' is unavailable" in err
