"""Region projections and acquisition boundaries preserve source semantics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("matplotlib")


from sigmf_zarr.json import JSONObject, JSONValue
from sigmf_zarr.viewer.data import SampleWindow
from sigmf_zarr.viewer.presentation import (
    PlotOptions,
    sample_interval,
)


def entry(values: JSONValue, index: int) -> JSONObject:
    """Return one object from a metadata array without copying it.

    Args:
        values: Metadata value that must be a JSON array.
        index: Array position that must contain a JSON object.

    Returns:
        The array entry itself.
    """
    assert isinstance(values, list)
    value = values[index]
    assert isinstance(value, dict)
    return value


def member(metadata: JSONObject, key: str) -> JSONObject:
    """Return a nested metadata object without copying it.

    Args:
        metadata: Metadata containing the member.
        key: Member that must contain a JSON object.

    Returns:
        The member object itself.
    """
    value = metadata[key]
    assert isinstance(value, dict)
    return value


@pytest.fixture
def window() -> SampleWindow:
    """Return two discontinuous captures with a crossing RF annotation.

    Returns:
        Sample window containing both captures and the annotation.
    """
    metadata: dict[str, Any] = {
        "global": {"core:sample_rate": 1000, "core:offset": 200},
        "captures": [
            {
                "core:sample_start": 200,
                "core:datetime": "2025-01-01T00:00:00Z",
                "core:frequency": 100,
            },
            {
                "core:sample_start": 300,
                "core:datetime": "2025-01-01T00:00:10Z",
                "core:frequency": 105,
            },
        ],
        "annotations": [
            {
                "core:sample_start": 280,
                "core:sample_count": 40,
                "core:freq_lower_edge": 110,
                "core:freq_upper_edge": 120,
                "core:label": "Burst",
            }
        ],
    }
    return SampleWindow(
        "test",
        None,
        0,
        {},
        np.r_[np.ones(100), -np.ones(100)],
        metadata,
        {},
        recording_metadata=metadata,
        total_samples=200,
    )


def test_inverse_sample_coordinates(window: SampleWindow) -> None:
    """Plot navigation must resolve offsets, timestamp gaps, and overlaps.

    Args:
        window: Recording with discontinuous captures and a sample offset.
    """
    assert sample_interval(window, 200, (90.2, 20.5), PlotOptions()) == (
        20,
        91,
    )
    assert sample_interval(window, 200, (-100, 300), PlotOptions()) == (0, 200)
    assert sample_interval(window, 200, (300, 400), PlotOptions()) is None
    elapsed = PlotOptions(axis_mode="elapsed")
    assert sample_interval(window, 200, (0.025, 0.075), elapsed) == (25, 75)
    timestamp = PlotOptions(axis_mode="timestamp")
    assert sample_interval(window, 200, (1, 2), timestamp) is None
    assert sample_interval(window, 200, (10, 11), timestamp) == (100, 200)
    entry(window.metadata["captures"], 1)["core:datetime"] = entry(
        window.metadata["captures"], 0
    )["core:datetime"]
    assert sample_interval(window, 200, (0.025, 0.075), timestamp) == (25, 175)
    del entry(window.metadata["captures"], 1)["core:datetime"]
    assert sample_interval(window, 200, (0.025, 0.075), timestamp) == (25, 75)
    del member(window.metadata, "global")["core:sample_rate"]
    assert sample_interval(window, 200, (0, 1), timestamp) is None
