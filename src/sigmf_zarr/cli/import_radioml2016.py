"""Command-line interface for RadioML 2016 imports."""

from __future__ import annotations

import argparse

from sigmf_zarr.cli.command import positive_int
from sigmf_zarr.cli.import_command import (
    ImportCommand,
    add_sample_sharding_arguments,
    resolve_sample_compressor,
    resolve_sample_shards,
    text_encoding,
)
from sigmf_zarr.cli.output import print_text
from sigmf_zarr.radioml2016 import (
    RadioML2016Dict,
    RadioML2016Key,
    RadioML2016Value,
    as_radioml2016_dict,
    flatten_radioml2016_dataset,
    import_radioml2016_dataset,
    load_radioml2016_pickle,
)


class ImportRadioML2016Command(ImportCommand):
    """Import a RadioML 2016 pickle dataset."""

    name = "radioml2016"
    """Subcommand name used by the argument parser."""
    help = "Import a RadioML 2016 pickle dataset"
    """Short description shown in the subcommand listing."""

    dataset_version = "2016"
    """Version identifier for the imported dataset."""
    dataset_label = "RadioML 2016"
    """Dataset name used in command messages."""
    mapping_description = (
        "Import a RadioML 2016 pickle mapping into SigMF-Zarr."
    )
    """Description of the pickle mapping import."""

    def __init__(self) -> None:
        """Initialize the pickle import command for this dataset."""
        super().__init__(
            self.mapping_description,
            source_help=(
                f"{self.dataset_label} pickle file. Only NumPy arrays and "
                "built-in containers are unpickled."
            ),
            default_recording_name=self.name,
        )

    def add_import_arguments(
        self,
        parser: argparse.ArgumentParser,
    ) -> None:
        """Add RadioML 2016 import arguments.

        Args:
            parser: Argument parser to extend.
        """
        add_sample_sharding_arguments(parser)
        parser.add_argument(
            "--batch-size",
            type=positive_int,
            default=4096,
            help="Maximum sample items copied per write.",
        )
        parser.add_argument(
            "--encoding",
            type=text_encoding,
            default="latin1",
            help="String encoding for legacy Python 2 pickles.",
        )
        parser.add_argument(
            "--source-dataset",
            help="Source dataset name recorded in metadata.",
        )

    def handle(self, args: argparse.Namespace) -> int:
        """Import a RadioML 2016 dataset.

        Args:
            args: Parsed command-line arguments.

        Returns:
            Process exit status.

        Raises:
            ValueError: If the source pickle is invalid.
        """
        payload = load_radioml2016_pickle(args.source, encoding=args.encoding)
        try:
            dataset = as_radioml2016_dict(payload)
        except TypeError as exc:
            raise ValueError(
                f"Invalid RadioML pickle {args.source}: {exc}"
            ) from exc
        sample_shape = tuple(
            int(dim) for dim in next(iter(dataset.values())).shape[1:]
        )
        sample_shards = resolve_sample_shards(
            args.sample_shard_batch,
            sample_shape,
            zarr_format=args.zarr_format,
        )
        store = import_radioml2016_dataset(
            args.store,
            dataset,
            dataset_version=self.dataset_version,
            source_dataset=args.source_dataset or args.source.stem,
            recording_name=args.recording_name,
            overwrite_store=args.overwrite_store,
            overwrite_recording=args.overwrite_recording,
            batch_size=args.batch_size,
            sample_shards=sample_shards,
            automatic_sharding=not args.no_sample_sharding,
            sample_compressor=resolve_sample_compressor(
                args.sample_compression,
                level=args.sample_compression_level,
            ),
            zarr_format=args.zarr_format,
        )
        print_text(store.info())
        return 0


__all__ = [
    "ImportRadioML2016Command",
    "RadioML2016Dict",
    "RadioML2016Key",
    "RadioML2016Value",
    "as_radioml2016_dict",
    "flatten_radioml2016_dataset",
    "import_radioml2016_dataset",
    "load_radioml2016_pickle",
]
