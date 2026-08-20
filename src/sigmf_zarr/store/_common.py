"""Types and helpers shared by SigMF-Zarr store implementations."""

from typing import Literal

type ZarrFormat = Literal[2, 3]
"""Supported physical Zarr storage formats."""

__all__ = ["ZarrFormat"]
