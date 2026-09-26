"""Import RadioML 2018 HDF5 datasets into SigMF-Zarr."""

from __future__ import annotations

import ast
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

RADIOML2018_MODULATION_CLASSES: tuple[str, ...] = (
    "OOK",
    "4ASK",
    "8ASK",
    "BPSK",
    "QPSK",
    "8PSK",
    "16PSK",
    "32PSK",
    "16APSK",
    "32APSK",
    "64APSK",
    "128APSK",
    "16QAM",
    "32QAM",
    "64QAM",
    "128QAM",
    "256QAM",
    "AM-SSB-WC",
    "AM-SSB-SC",
    "AM-DSB-WC",
    "AM-DSB-SC",
    "FM",
    "GMSK",
    "OQPSK",
)
"""Corrected one-hot order from the RadioML 2018.01A ``classes-fixed.json``.

The file is included in pinxau1000's Kaggle mirror of DeepSig's dataset:
https://www.kaggle.com/datasets/pinxau1000/radioml2018
"""


_MAX_MODULATION_CLASSES = int(np.iinfo(np.int16).max) + 1
"""Largest class count whose identifiers fit the `int16` class index."""


def _validated_modulation_classes(
    modulation_classes: Sequence[str],
) -> tuple[str, ...]:
    """Validate and copy a RadioML modulation-class sequence.

    Args:
        modulation_classes: Class names in one-hot column order.

    Returns:
        Validated modulation classes.

    Raises:
        ValueError: If the sequence is empty, contains invalid or duplicate
            names, or has more names than the `int16` class index holds.
    """
    classes = tuple(modulation_classes)
    if not all(isinstance(value, str) for value in classes):
        raise ValueError("RadioML class names must be strings")
    if not classes or any(not value for value in classes):
        raise ValueError("modulation_classes must contain non-empty names")
    if len(set(classes)) != len(classes):
        raise ValueError("modulation_classes must not contain duplicates")
    if len(classes) > _MAX_MODULATION_CLASSES:
        raise ValueError(
            f"modulation_classes has {len(classes)} names. The int16 class "
            f"index holds at most {_MAX_MODULATION_CLASSES}"
        )
    return classes


def load_modulation_classes(path: Path | None) -> tuple[str, ...]:
    """Load an explicit RadioML 2018 class order.

    A file with a `.json` suffix, or whose text begins with `[`, must hold a
    JSON string array. Text that begins with `classes` must be a Python-style
    assignment. Any other text names one class per non-empty line.

    Args:
        path: Optional JSON, Python-assignment, or line-delimited class file.

    Returns:
        Modulation classes in one-hot column order.

    Raises:
        ValueError: If the class file is invalid.
    """
    if path is None:
        return _validated_modulation_classes(RADIOML2018_MODULATION_CLASSES)
    text = path.read_text(encoding="utf-8")
    # Detect JSON by content as well, so that an array saved under another
    # suffix is not read as lines such as '["OOK",'.
    if path.suffix == ".json" or text.lstrip().startswith("["):
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON RadioML class file {str(path)!r}: {exc}"
            ) from exc
    elif text.lstrip().startswith("classes"):
        # Parse the distributed Python-style file without executing it.
        try:
            module = ast.parse(text, filename=str(path), mode="exec")
            statement = module.body[0] if len(module.body) == 1 else None
            if not (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id == "classes"
            ):
                raise ValueError
            value = ast.literal_eval(statement.value)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(
                "RadioML class assignment must have the form "
                "`classes = ['CLASS', ...]`"
            ) from exc
    else:
        value = [line.strip() for line in text.splitlines() if line.strip()]
    if not isinstance(value, list):
        raise ValueError("RadioML classes must be a list of strings")
    return _validated_modulation_classes(value)


__all__ = ["RADIOML2018_MODULATION_CLASSES", "load_modulation_classes"]
