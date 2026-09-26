"""Tests for the unified SigMF CLI."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import NoReturn

import pytest

import sigmf_zarr.cli.sigmf as sigmf_cli
from sigmf_zarr import SigMFZarrStore
from sigmf_zarr.cli import Command, ImportCommand, StoreContext


def test_command_base_class_is_abstract() -> None:
    """Base command should require a concrete handler."""
    with pytest.raises(TypeError) as excinfo:
        Command("abstract")  # type: ignore[abstract]
    assert "abstract class" in str(excinfo.value)
    assert "handle" in str(excinfo.value)


def test_command_run_configures_logging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Command.run should configure logging before handling arguments.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    captured: dict[str, object] = {}

    class ConcreteCommand(Command):
        def __init__(self) -> None:
            """Initialize a concrete test command."""
            super().__init__("concrete")

        def handle(self, args: argparse.Namespace) -> int:
            """Record parsed arguments.

            Args:
                args: Parsed command arguments.

            Returns:
                Process exit status.
            """
            captured["args"] = args
            return 7

    def fake_basic_config(**kwargs: object) -> None:
        """Capture logging configuration kwargs.

        Args:
            **kwargs: Logging configuration keyword arguments.
        """
        captured["basic_config"] = kwargs

    monkeypatch.setattr(logging, "basicConfig", fake_basic_config)

    status = ConcreteCommand().run(["--verbose"])

    assert status == 7
    assert captured["basic_config"] == {
        "format": Command.log_format,
        "level": logging.INFO,
    }
    parsed = captured["args"]
    assert isinstance(parsed, argparse.Namespace)
    assert parsed.log is None


def test_failed_log_open_escapes_control_characters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A log-path error must not print terminal control characters.

    Args:
        tmp_path: Pytest temporary path fixture.
        capsys: Pytest output capture fixture.
    """

    class ConcreteCommand(Command):
        def handle(self, args: argparse.Namespace) -> int:
            """Return success for a valid invocation.

            Args:
                args: Parsed command-line arguments.

            Returns:
                Zero to indicate success.
            """
            return 0

    log_path = tmp_path / f"missing-{chr(27)}[31m" / "run.log"
    with pytest.raises(SystemExit) as error:
        ConcreteCommand("concrete").run(["--log", str(log_path)])
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "\\x1b[31m" in stderr
    assert "\x1b" not in stderr


def test_command_run_reports_runtime_errors(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Operational RuntimeError failures should become concise CLI errors.

    Args:
        capsys: Pytest output capture fixture.
    """

    class FailingCommand(Command):
        def __init__(self) -> None:
            """Initialize a failing test command."""
            super().__init__("failing")

        def handle(self, args: argparse.Namespace) -> NoReturn:
            """Fail as a Zarr format 2 checksum mismatch does.

            Args:
                args: Parsed command arguments.

            Raises:
                RuntimeError: Always.
            """
            del args
            raise RuntimeError("Stored and computed checksum do not match")

    with pytest.raises(SystemExit) as exit_info:
        FailingCommand().run([])
    assert exit_info.value.code == 2
    assert "checksum do not match" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="checksum"):
        FailingCommand().run(["--debug"])


def test_store_context_reuses_one_store(tmp_path: Path) -> None:
    """Reuse a read-only handle across commands for the same store.

    Args:
        tmp_path: Temporary store directory.
    """
    path = tmp_path / "store"
    SigMFZarrStore.create(path).close()
    context = StoreContext()
    store = context.open(path)
    assert context.open(path) is store
    store.close()


def test_import_commands_share_import_base() -> None:
    """All concrete importers should inherit shared import behavior."""
    assert issubclass(sigmf_cli.ImportSigMFCommand, ImportCommand)


def test_import_command_format_choices_match_literal() -> None:
    """The --format parser choices should derive from ImportFormat."""
    parser = sigmf_cli.ImportSigMFCommand().build_parser()
    format_action = next(
        action for action in parser._actions if action.dest == "format"
    )

    assert format_action.choices is not None
    assert tuple(format_action.choices) == sigmf_cli.IMPORT_FORMAT_CHOICES


def test_detect_import_format_from_suffixes() -> None:
    """Import format should auto-detect from common path suffixes."""
    assert (
        sigmf_cli.detect_import_format(
            Path("input.sigmf-meta"),
            "auto",
            archive=False,
        )
        == "sigmf"
    )
    assert (
        sigmf_cli.detect_import_format(
            Path("input.sigmf"),
            "auto",
            archive=False,
        )
        == "sigmf-archive"
    )
    with pytest.raises(ValueError, match="sigmf-zarr import --help"):
        sigmf_cli.detect_import_format(
            Path("dataset.pkl"),
            "auto",
            archive=False,
        )


def test_detect_import_format_prefers_explicit_archive_flag() -> None:
    """Archive flag should force SigMF archive handling."""
    assert (
        sigmf_cli.detect_import_format(
            Path("input.anything"),
            "auto",
            archive=True,
        )
        == "sigmf-archive"
    )
