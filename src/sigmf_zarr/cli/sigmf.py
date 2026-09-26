"""Import and export SigMF files and archives."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, cast, get_args

from sigmf_zarr._text import escape_text
from sigmf_zarr.cli import CommandGroup, ImportCommand
from sigmf_zarr.sigmf import (
    import_sigmf,
    import_sigmf_archive,
)

ImportFormat = Literal["auto", "sigmf", "sigmf-archive"]
"""Supported import format selectors."""

IMPORT_FORMAT_CHOICES = cast(tuple[ImportFormat, ...], get_args(ImportFormat))
"""Command-line choices for import format selection."""


def detect_import_format(
    source: Path,
    requested_format: ImportFormat,
    *,
    archive: bool,
) -> ImportFormat:
    """Resolve the import format from flags and the input path.

    Args:
        source: Source input path.
        requested_format: User-requested import format.
        archive: Whether the archive flag was provided.

    Returns:
        Resolved import format.

    Raises:
        ValueError: If the format cannot be inferred from the path.
    """
    if requested_format != "auto":
        return "sigmf-archive" if archive else requested_format
    if archive or source.suffix == ".sigmf":
        return "sigmf-archive"
    if source.suffix == ".sigmf-meta":
        return "sigmf"
    raise ValueError(
        "Could not infer import format from source path. "
        "Pass --format explicitly for SigMF input. See "
        "'sigmf-zarr import --help' for other importers."
    )


class ImportSigMFCommand(ImportCommand):
    """Import standard SigMF data into a SigMF-Zarr store."""

    name = "sigmf"
    """Subcommand name used by the argument parser."""
    help = "Import standard SigMF data into a SigMF-Zarr store"
    """Short description shown in the subcommand listing."""

    def __init__(self) -> None:
        """Initialize the import command."""
        super().__init__(
            "Import a standard SigMF recording or archive into a "
            "SigMF-Zarr store.",
            source_help="Input SigMF metadata file or archive.",
        )

    def add_import_arguments(
        self,
        parser: argparse.ArgumentParser,
    ) -> None:
        """Add import command arguments.

        Args:
            parser: Argument parser to extend.
        """
        parser.add_argument(
            "--archive",
            action="store_true",
            help="Treat the input as a standard .sigmf archive.",
        )
        parser.add_argument(
            "--format",
            choices=IMPORT_FORMAT_CHOICES,
            default="auto",
            help=(
                "Input format. Defaults to auto-detection from the path "
                "suffix."
            ),
        )

    def validate_arguments(
        self,
        parser: argparse.ArgumentParser,
        args: argparse.Namespace,
    ) -> None:
        """Reject options that do not apply to the selected input format.

        Args:
            parser: Configured argument parser.
            args: Parsed command-line arguments.
        """
        super().validate_arguments(parser, args)
        try:
            import_format = detect_import_format(
                args.source,
                args.format,
                archive=args.archive,
            )
        except ValueError as exc:
            parser.error(escape_text(str(exc)))
        if (
            import_format == "sigmf-archive"
            and args.recording_name is not None
        ):
            parser.error(
                "--recording-name does not apply to archive import. "
                "Recordings keep their archive names"
            )
        if import_format != "sigmf-archive" and args.overwrite_collection:
            parser.error(
                "--overwrite-collection applies only to archive import"
            )

    def handle(self, args: argparse.Namespace) -> int:
        """Run the import command.

        Args:
            args: Parsed command-line arguments.

        Returns:
            Process exit status.

        Raises:
            ValueError: If the SigMF import format is unsupported.
        """
        import_format = detect_import_format(
            args.source,
            args.format,
            archive=args.archive,
        )

        if import_format == "sigmf-archive":
            store = import_sigmf_archive(
                args.store,
                args.source,
                overwrite_store=args.overwrite_store,
                overwrite_recordings=args.overwrite_recording,
                zarr_format=args.zarr_format,
            )
            print(store.info())
            return 0

        if import_format == "sigmf":
            recording = import_sigmf(
                args.store,
                args.source,
                recording_name=args.recording_name,
                overwrite_store=args.overwrite_store,
                overwrite_recording=args.overwrite_recording,
                zarr_format=args.zarr_format,
            )
            print(recording.info())
            return 0

        raise ValueError(f"Unsupported SigMF import format: {import_format}")


class ImportGroup(CommandGroup):
    """Group the supported dataset import commands."""

    name = "import"
    """Subcommand name used by the argument parser."""
    help = "Import a supported dataset into a SigMF-Zarr store"
    """Short description shown in the subcommand listing."""

    def __init__(self) -> None:
        """Initialize the import command group."""
        super().__init__(
            "Import a supported dataset into a SigMF-Zarr store.",
            (ImportSigMFCommand(),),
            destination="import_name",
        )
