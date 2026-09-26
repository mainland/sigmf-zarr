"""Capture-aware plotting coordinates and region projection."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import cast

from sigmf_zarr.viewer.captures import (
    AxisMode,
    CaptureSegment,
    capture_segments,
    sample_rate,
    sigmf_regions,
)
from sigmf_zarr.viewer.data import SampleWindow
from sigmf_zarr.viewer.regions import Region


@dataclass
class PlotOptions:
    """Shared display settings independent of signal processing."""

    axis_mode: AxisMode = "samples"
    """Coordinate system used for the sample axis."""

    captures: bool = True
    """Whether capture overlays are visible."""

    annotations: bool = True
    """Whether annotation overlays are visible."""


@dataclass
class _Layout:
    """Coordinates derived from one window and shared by its plots."""

    metadata: Mapping[str, object]
    """Resolved signal metadata."""

    rate: float | None
    """Sample rate, if known."""

    epoch: Fraction
    """Shared timestamp origin."""

    segments: dict[int, tuple[CaptureSegment, ...]] = field(
        default_factory=dict
    )
    """Capture segments by stored signal length."""

    regions: dict[int, tuple[Region, ...]] = field(default_factory=dict)
    """Source regions in metadata order by represented sample count."""

    ordered: dict[int, tuple[list[int | float], tuple[Region, ...]]] = field(
        default_factory=dict
    )
    """Region starts and regions sorted by start, by represented count."""


_layouts: ContextVar[dict[int, tuple[SampleWindow, _Layout]] | None] = (
    ContextVar("_layouts", default=None)
)
"""Layouts shared within the active `shared_layouts()` context."""


class PreparedLayouts:
    """Window coordinates derived ahead of drawing, usually in a worker."""

    _entries: dict[int, tuple[SampleWindow, _Layout]]
    """Layouts by window identity. Each entry holds its window."""

    def __init__(
        self, entries: Mapping[int, tuple[SampleWindow, object]]
    ) -> None:
        """Wrap derived layouts.

        Args:
            entries: Layouts by window identity, as `prepare_layouts()` derives
                them.
        """
        # The private layout type stays out of the public signature.
        self._entries = cast(
            dict[int, tuple[SampleWindow, _Layout]], dict(entries)
        )


_pinned: ContextVar[PreparedLayouts | None] = ContextVar(
    "_pinned", default=None
)
"""Layouts that drawing in this thread reuses outside any context."""


def _layout(window: SampleWindow) -> _Layout:
    """Return the window's derived coordinates.

    Args:
        window: Displayed window.

    Returns:
        Layout shared within the active context, or a new layout.
    """
    cache = _layouts.get()
    # The cache holds each window, so an identifier cannot be reused while the
    # context is active.
    cached = None if cache is None else cache.get(id(window))
    if cached is not None:
        return cached[1]
    pinned = _pinned.get()
    if pinned is not None:
        cached = pinned._entries.get(id(window))
        # A pinned entry holds its window, but check identity anyway: the
        # identifier of an unrelated window must not select its layout.
        if cached is not None and cached[0] is window:
            return cached[1]
    metadata = window.signal_metadata
    length = window.total_samples or window.start + max(1, len(window.samples))
    segments = capture_segments(metadata, length)
    layout = _Layout(
        metadata,
        sample_rate(metadata),
        min(
            (c.timestamp for c in segments if c.timestamp is not None),
            default=Fraction(0),
        ),
        {length: segments},
    )
    if cache is not None:
        cache[id(window)] = (window, layout)
    return layout


def _segments(window: SampleWindow, length: int) -> tuple[CaptureSegment, ...]:
    """Return the cached capture segments for a stored signal length.

    Args:
        window: Displayed window.
        length: Stored signal length.

    Returns:
        Ordered segments covering the stored signal.
    """
    layout = _layout(window)
    if length not in layout.segments:
        layout.segments[length] = capture_segments(layout.metadata, length)
    return layout.segments[length]


def window_regions(window: SampleWindow, count: int) -> tuple[Region, ...]:
    """Adapt regions while preserving recording and item source scopes.

    Within `shared_layouts()`, later calls for the same window reuse the
    result.

    Args:
        window: Original scopes and resolved metadata.
        count: Number of displayed samples when full length is unavailable.

    Returns:
        Regions referencing the original recording or item entry.
    """
    layout = _layout(window)
    if count in layout.regions:
        return layout.regions[count]
    length = window.total_samples or window.start + count
    regions = sigmf_regions(
        layout.metadata,
        length,
        source_metadata=window.recording_metadata or window.metadata,
        capture_item=window.item if window.recording_metadata else None,
    )
    if window.item_metadata is not None:
        regions += sigmf_regions(
            layout.metadata,
            length,
            scope="item",
            source_metadata=window.item_metadata,
        )
    layout.regions[count] = regions
    return regions


def _ordered_regions(
    window: SampleWindow, count: int
) -> tuple[list[int | float], tuple[Region, ...]]:
    """Sort regions by first sample once for all plots of a window.

    Args:
        window: Original scopes and resolved metadata.
        count: Number of displayed samples when full length is unavailable.

    Returns:
        First samples and regions in the same stable order.
    """
    layout = _layout(window)
    if count not in layout.ordered:
        regions = tuple(
            sorted(
                window_regions(window, count),
                key=lambda region: region.bounds["sample"].start,
            )
        )
        layout.ordered[count] = (
            [region.bounds["sample"].start for region in regions],
            regions,
        )
    return layout.ordered[count]


def segments(window: SampleWindow, count: int) -> Iterator[CaptureSegment]:
    """Yield captures intersecting a displayed window.

    Args:
        window: Source samples and metadata.
        count: Number of represented samples.

    Yields:
        Clipped segments retaining their timestamp origins.
    """
    end = window.start + count
    for segment in _segments(window, window.total_samples or end):
        lo, hi = max(window.start, segment.start), min(end, segment.stop)
        if lo < hi:
            yield replace(segment, start=lo, stop=hi)
