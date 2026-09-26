"""Train VT-CNN2 on RadioML using explicit SigMF-Zarr splits.

Run from the repository root with the PyTorch extra installed:
    .venv/bin/python -m examples.radioml_train --help
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from torch import nn

from sigmf_zarr import SigMFZarrStore, capture_inputs
from sigmf_zarr.indexes import validate_categorical_values


def create_split(
    path: Path,
    *,
    recording: str,
    name: str,
    seed: int = 42,
    validation_fraction: float = 0.2,
) -> None:
    """Store a seeded item split stratified by modulation and source SNR.

    Every modulation/SNR bucket must contain at least two items. This split
    does not establish independence between source transmissions.

    Args:
        path: Existing imported RadioML store to modify.
        recording: Source recording name.
        name: New split index name. Existing indexes are never overwritten.
        seed: Nonnegative NumPy random seed.
        validation_fraction: Requested fraction within each bucket.

    Raises:
        ValueError: If a bucket is too small or target values are unsupported.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    rng = np.random.default_rng(seed)
    with SigMFZarrStore.open(path, mode="r+") as store:
        source = store.recordings.open(recording, validation="structural")
        class_index = source.index("mod_class_id")
        snr_index = source.index("snr_db")
        if any(
            index.attrs.get("axis") != "item"
            for index in (class_index, snr_index)
        ):
            raise ValueError("RadioML targets must be item-aligned")
        classes = np.asarray(class_index[:])
        snrs = np.asarray(snr_index[:])
        validate_categorical_values(
            classes, labels=class_index.attrs.get("labels")
        )
        if (
            snrs.dtype.kind not in "iu"
            or "validity" in snr_index.attrs
            or "validity" in class_index.attrs
        ):
            raise ValueError(
                "This example requires dense integer RadioML targets"
            )
        # Each unique (class, SNR) pair is a stratum. Group IDs let one sort
        # gather all strata without scanning the entire item array for each
        # pair.
        _, groups = np.unique(
            np.column_stack((classes, snrs)), axis=0, return_inverse=True
        )
        counts = np.bincount(groups)
        if not len(counts) or np.any(counts < 2):
            raise ValueError(
                "Each modulation/SNR bucket needs at least two items"
            )
        assignments = np.zeros(len(classes), dtype=np.uint8)
        order = np.argsort(groups, kind="stable")
        for positions in np.split(order, np.cumsum(counts)[:-1]):
            # Small strata cannot realize every requested fraction exactly.
            # Keep at least one training and one validation item in every
            # stratum.
            count = min(
                len(positions) - 1,
                max(1, int(len(positions) * validation_fraction)),
            )
            assignments[rng.permutation(positions)[:count]] = 1
        source.add_split(
            name,
            assignments,
            labels=["train", "validation"],
            split_type="holdout",
            method="random",
            seed=seed,
            generator="examples.radioml_train v1",
            input_binding=capture_inputs(
                source, indexes=["mod_class_id", "snr_db"]
            ),
            description=(
                f"Item-random split stratified by mod_class_id and snr_db; "
                f"validation_fraction={validation_fraction}. "
                "No source-transmission isolation claim."
            ),
        )
        print(
            json.dumps(
                {
                    "split": name,
                    "train": int(np.sum(assignments == 0)),
                    "validation": int(np.sum(assignments == 1)),
                }
            ),
            flush=True,
        )


def make_model(class_count: int, sample_count: int = 128) -> nn.Sequential:
    """Construct the RadioML VT-CNN2 architecture with raw-logit output.

    The reference is O'Shea, Corgan, and Clancy's RadioML VT-CNN2 example. See
    docs/pytorch.md for the source and training-protocol differences.

    Args:
        class_count: Number of source modulation labels.
        sample_count: Fixed number of time samples per item.

    Returns:
        Model mapping (batch, 2, time) I/Q tensors to class logits. Two padded
        convolutions increase the time extent by four samples.

    Raises:
        ValueError: If either dimension is nonpositive.
    """
    if class_count < 1 or sample_count < 1:
        raise ValueError("Class and sample counts must be positive")
    # Treat I/Q as a two-row image with one input channel. The second kernel
    # spans both rows. Each width-3 convolution adds two time samples because
    # its padding is two per side, giving 80 * (sample_count + 4) features.
    model = nn.Sequential(
        nn.Unflatten(1, (1, 2)),
        nn.Conv2d(1, 256, kernel_size=(1, 3), padding=(0, 2)),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Conv2d(256, 80, kernel_size=(2, 3), padding=(0, 2)),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Flatten(),
        nn.Linear(80 * (sample_count + 4), 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, class_count),
    )
    for layer in model:
        if isinstance(layer, nn.Conv2d):
            nn.init.xavier_uniform_(layer.weight)
        elif isinstance(layer, nn.Linear):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        else:
            continue
        assert layer.bias is not None
        nn.init.zeros_(layer.bias)
    return model
