"""Command-line interface for RML22 imports."""

from __future__ import annotations

from sigmf_zarr.cli.import_radioml2016 import ImportRadioML2016Command


class ImportRML22Command(ImportRadioML2016Command):
    """Import an RML22 pickle dataset."""

    name = "rml22"
    """Subcommand name used by the argument parser."""
    help = "Import an RML22 pickle dataset"
    """Short description shown in the subcommand listing."""
    dataset_version = "2022"
    """Version identifier for the imported dataset."""
    dataset_label = "RML22"
    """Dataset name used in command messages."""
    mapping_description = "Import an RML22 pickle mapping into SigMF-Zarr."
    """Description of the pickle mapping import."""


__all__ = ["ImportRML22Command"]
