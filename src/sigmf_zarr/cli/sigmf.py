"""Import and export SigMF files and archives."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, cast, get_args

from sigmf_zarr import SigMFZarrStore
from sigmf_zarr._text import escape_text
from sigmf_zarr.cli import Command, CommandGroup, ImportCommand, StoreContext
from sigmf_zarr.cli.export import (
    EXPORT_OPTIONS,
    add_export_arguments,
    add_recording_export_arguments,
    export_archive,
    export_recording,
)
from sigmf_zarr.cli.import_command import resolve_sample_compressor
from sigmf_zarr.cli.import_cspb import ImportCSPBCommand
from sigmf_zarr.cli.import_panoradio import ImportPanoradioCommand
from sigmf_zarr.cli.import_radioml2016 import ImportRadioML2016Command
from sigmf_zarr.cli.import_radioml2018 import ImportRadioML2018Command
from sigmf_zarr.cli.import_rml22 import ImportRML22Command
from sigmf_zarr.cli.output import print_text
from sigmf_zarr.cli.store import (
    StoreCommand,
    require_collection,
    require_recording,
)
from sigmf_zarr.cli.view import ViewCommand
from sigmf_zarr.sigmf import import_sigmf, import_sigmf_archive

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
        parser.add_argument(
            "--no-sample-sharding",
            action="store_true",
            help=(
                "Disable automatic sample sharding. Larger logical chunks "
                "are used instead."
            ),
        )
        parser.add_argument(
            "--overwrite-collection",
            action="store_true",
            help=(
                "Replace an existing collection with the same name as the "
                "archive collection."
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
                overwrite_recording=args.overwrite_recording,
                overwrite_collection=args.overwrite_collection,
                automatic_sharding=not args.no_sample_sharding,
                sample_compressor=resolve_sample_compressor(
                    args.sample_compression,
                    level=args.sample_compression_level,
                ),
                zarr_format=args.zarr_format,
            )
            print_text(store.info())
            return 0

        if import_format == "sigmf":
            recording = import_sigmf(
                args.store,
                args.source,
                recording_name=args.recording_name,
                overwrite_store=args.overwrite_store,
                overwrite_recording=args.overwrite_recording,
                automatic_sharding=not args.no_sample_sharding,
                sample_compressor=resolve_sample_compressor(
                    args.sample_compression,
                    level=args.sample_compression_level,
                ),
                zarr_format=args.zarr_format,
            )
            print_text(recording.info())
            return 0

        raise ValueError(f"Unsupported SigMF import format: {import_format}")


class ExportCommand(Command):
    """Export SigMF-Zarr recordings to standard SigMF files."""

    name = "export"
    """Subcommand name used by the argument parser."""
    help = "Export SigMF-Zarr recordings to standard SigMF files"
    """Short description shown in the subcommand listing."""
    parameter_options = EXPORT_OPTIONS
    """Library parameter names mapped to command-line options."""

    def __init__(self) -> None:
        """Initialize the export command."""
        super().__init__(
            "Export one recording or a selected set of recordings from a "
            "SigMF-Zarr store."
        )

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add export command arguments.

        Args:
            parser: Argument parser to extend.
        """
        parser.add_argument(
            "store",
            help="Input SigMF-Zarr store path or URL.",
        )
        add_export_arguments(
            parser, output_help="Output SigMF path or archive."
        )
        parser.add_argument(
            "--archive",
            action="store_true",
            help=(
                "Export a standard .sigmf archive instead of one recording."
            ),
        )
        parser.add_argument(
            "--recording-name",
            help="Recording name to export for single-recording exports.",
        )
        parser.add_argument(
            "--recording",
            dest="recording_names",
            action="append",
            default=None,
            help="Recording name to include in an archive export. Repeatable.",
        )
        parser.add_argument(
            "--collection-name",
            help=(
                "Collection to include in an archive export. Without "
                "--recording, the archive contains its recordings."
            ),
        )
        add_recording_export_arguments(parser)

    def validate_arguments(
        self,
        parser: argparse.ArgumentParser,
        args: argparse.Namespace,
    ) -> None:
        """Reject options that do not apply to the selected export kind.

        Args:
            parser: Configured argument parser.
            args: Parsed command-line arguments.
        """
        if args.archive:
            single = [
                option
                for option, given in (
                    ("--recording-name", args.recording_name is not None),
                    ("--item-index", args.item_index is not None),
                    ("--project-index", bool(args.project_index)),
                    ("--dry-run", args.dry_run),
                )
                if given
            ]
            if single:
                parser.error(
                    f"{', '.join(single)} cannot be used with --archive. "
                    "Use --recording to select archive recordings"
                )
            return
        archive_only = [
            option
            for option, given in (
                ("--recording", args.recording_names is not None),
                ("--collection-name", args.collection_name is not None),
            )
            if given
        ]
        if archive_only:
            parser.error(
                f"{', '.join(archive_only)}: valid only with --archive"
            )
        if args.recording_name is None:
            parser.error(
                "--recording-name is required unless --archive is used"
            )

    def handle(self, args: argparse.Namespace) -> int:
        """Run the export command.

        Args:
            args: Parsed command-line arguments.

        Returns:
            Process exit status.
        """
        store = SigMFZarrStore.open(args.store)

        if args.archive:
            for name in args.recording_names or ():
                require_recording(store, name)
            if args.collection_name is not None:
                require_collection(store, args.collection_name)
            archive_path = export_archive(
                store,
                args,
                recording_names=args.recording_names,
                collection_name=args.collection_name,
            )
            print_text(f"exported archive: {escape_text(str(archive_path))}")
            return 0

        require_recording(store, args.recording_name)
        status, text, _ = export_recording(store, args.recording_name, args)
        print_text(text)
        return status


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
            (
                ImportSigMFCommand(),
                ImportRadioML2016Command(),
                ImportRadioML2018Command(),
                ImportCSPBCommand(),
                ImportRML22Command(),
                ImportPanoradioCommand(),
            ),
            destination="import_name",
        )


class SigMFCommand(CommandGroup):
    """Top-level SigMF-Zarr command-line command."""

    prog = "sigmf-zarr"
    """Program name displayed in command usage."""

    def __init__(self) -> None:
        """Initialize the top-level SigMF command."""
        context = StoreContext()
        super().__init__(
            "Inspect SigMF-Zarr stores and import or export supported data.",
            (
                StoreCommand(context),
                ImportGroup(),
                ExportCommand(),
                ViewCommand(),
            ),
            destination="command_name",
        )


def main() -> int:
    """Run the `sigmf-zarr` command line.

    Returns:
        Process exit status.
    """
    return int(SigMFCommand().run() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
