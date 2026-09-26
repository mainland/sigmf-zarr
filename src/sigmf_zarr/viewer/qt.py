"""Embeddable Qt record browser and Matplotlib panels.

This module requires the ``viewer`` extra. Data access, filtering, and
numerical metrics remain usable without importing this module.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from html import escape

from PySide6.QtCore import QPoint, Signal
from PySide6.QtWidgets import (
    QToolTip,
    QVBoxLayout,
    QWidget,
)

# Import PySide6 before the Qt Matplotlib backend to select the same binding.
from matplotlib.backends.backend_qtagg import (  # isort: skip
    FigureCanvasQTAgg,
)
from matplotlib.backends.backend_qt import (  # isort: skip
    NavigationToolbar2QT,
)

from matplotlib.backend_bases import Event as MatplotlibEvent
from matplotlib.backend_bases import MouseButton, MouseEvent, PickEvent
from matplotlib.figure import Figure
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import QPlainTextEdit

from sigmf_zarr.viewer.data import (
    OverviewWindow,
    SampleWindow,
)
from sigmf_zarr.viewer.overlays import RegionPatch

Draw = Callable[[Figure, SampleWindow], None]
"""GUI-thread function drawing a selected window into a cleared figure."""


class MetadataText(QPlainTextEdit):
    """Read-only text view that lays out its text only when needed.

    Laying out a large document takes time on the GUI thread even in a hidden
    tab. `set_text` holds the text until the view is shown or its text is read.
    """

    _pending: str | None
    """Text not yet laid out, or None."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create an empty read-only view.

        Args:
            parent: Optional Qt parent.
        """
        super().__init__(parent)
        self._pending = None
        self.setReadOnly(True)

    def set_text(self, text: str) -> None:
        """Replace the text, deferring layout while the view is hidden.

        Args:
            text: New plain text.
        """
        self._pending = text
        if self.isVisible():
            self._flush()

    def _flush(self) -> None:
        """Lay out pending text."""
        if self._pending is not None:
            text, self._pending = self._pending, None
            super().setPlainText(text)

    def toPlainText(self) -> str:
        """Return the text, including text not yet laid out.

        Returns:
            Current plain text.
        """
        self._flush()
        return super().toPlainText()

    def setPlainText(self, text: str) -> None:
        """Replace the text immediately.

        Args:
            text: New plain text.
        """
        self._pending = None
        super().setPlainText(text)

    def clear(self) -> None:
        """Remove the text and any pending text."""
        self._pending = None
        super().clear()

    def showEvent(self, event: QShowEvent) -> None:
        """Lay out pending text when the view becomes visible.

        Args:
            event: Qt show event.
        """
        self._flush()
        super().showEvent(event)


class PlotToolbar(NavigationToolbar2QT):
    """Navigation toolbar announcing completed user gestures."""

    navigated = Signal()
    """Emit after pan, zoom, or navigation history changes the view."""

    def __init__(self, canvas: FigureCanvasQTAgg, parent: QWidget) -> None:
        """Create a toolbar for one canvas.

        Args:
            canvas: Canvas that the toolbar navigates.
            parent: Widget that owns the toolbar.
        """
        # Matplotlib leaves this constructor unannotated, and mypy does not
        # apply `untyped_calls_exclude` to calls through `super()`.
        super().__init__(canvas, parent)  # type: ignore[no-untyped-call]

    def release_pan(self, event: MatplotlibEvent) -> None:
        """Complete a pan and notify listeners.

        Args:
            event: Mouse release event.
        """
        super().release_pan(event)
        self.navigated.emit()

    def release_zoom(self, event: MatplotlibEvent) -> None:
        """Complete a rectangle zoom and notify listeners.

        Args:
            event: Mouse release event.
        """
        super().release_zoom(event)
        self.navigated.emit()

    def home(self, *args: object) -> None:
        """Restore the initial view and notify listeners.

        Args:
            *args: Unused Qt action arguments.
        """
        super().home(*args)
        self.navigated.emit()

    def back(self, *args: object) -> None:
        """Restore the previous view and notify listeners.

        Args:
            *args: Unused Qt action arguments.
        """
        super().back(*args)
        self.navigated.emit()

    def forward(self, *args: object) -> None:
        """Restore the next view and notify listeners.

        Args:
            *args: Unused Qt action arguments.
        """
        super().forward(*args)
        self.navigated.emit()


class MatplotlibPanel(QWidget):
    """Reusable figure, canvas, and toolbar for a drawing function."""

    figure: Figure
    """Owned figure, available to embedding applications."""

    canvas: FigureCanvasQTAgg
    """Qt canvas displaying the figure."""

    toolbar: PlotToolbar
    """Plot navigation controls and view history."""

    _draw: Draw
    """Drawing callback supplied by the consumer."""

    _draw_overview: Callable[[Figure, OverviewWindow], None] | None
    """Optional drawing function for explicit reduced data."""

    region_picked = Signal(str)
    """Emit a region source identifier after an overlay is double-clicked."""

    time_navigated = Signal(object)
    """Emit horizontal limits after a completed user navigation gesture."""

    _display_xlim: tuple[float, float] | None
    """Horizontal limits before the next user gesture."""

    _home_view: tuple[tuple[float, float], tuple[float, float]] | None
    """Unzoomed plot limits retained during linked sample navigation."""

    _last_view: SampleWindow | OverviewWindow | None
    """Cached data for display-only redraws."""

    def __init__(
        self,
        draw: Draw,
        parent: QWidget | None = None,
        *,
        draw_overview: Callable[[Figure, OverviewWindow], None] | None = None,
    ) -> None:
        """Create a panel without reading any dataset content.

        Args:
            draw: Function drawing into a cleared figure.
            parent: Optional Qt parent.
            draw_overview: Optional drawing function for reduced intervals.
        """
        super().__init__(parent)
        self._draw = draw
        self._last_view = None
        self._display_xlim = None
        self._home_view = None
        self._draw_overview = draw_overview
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect("pick_event", self._pick_region)
        self.canvas.mpl_connect("motion_notify_event", self._hover_region)
        self.canvas.mpl_connect("figure_leave_event", self._hover_region)
        layout = QVBoxLayout(self)
        self.toolbar = PlotToolbar(self.canvas, self)
        self.toolbar.navigated.connect(self._navigated)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

    def set_window(self, window: SampleWindow | None) -> None:
        """Display a window or clear the panel during selection changes.

        Args:
            window: Selected data, or None to clear the panel.
        """
        self._last_view = window
        self.figure.clear()
        if window is not None:
            self._draw(self.figure, window)
        self._remember_view()
        self.canvas.draw_idle()

    def set_overview(self, window: OverviewWindow) -> None:
        """Draw explicit reduced data or explain that raw samples are needed.

        Args:
            window: Reduced interval and metadata.
        """
        self._last_view = window
        self.figure.clear()
        if self._draw_overview is not None:
            self._draw_overview(self.figure, window)
        else:
            self.figure.subplots().text(
                0.5, 0.5, "Zoom in to display raw samples", ha="center"
            )
        self._remember_view()
        self.canvas.draw_idle()

    def redraw(self) -> None:
        """Redraw cached data after coordinate or overlay settings change."""
        if isinstance(self._last_view, OverviewWindow):
            self.set_overview(self._last_view)
        else:
            self.set_window(self._last_view)

    @contextmanager
    def preserve_view(
        self,
        *,
        enabled: bool = True,
        keep_home: bool = True,
        horizontal: tuple[float, float] | None = None,
    ) -> Iterator[None]:
        """Keep plot limits across a redraw in the same coordinate system.

        Navigation history is rebuilt from the Home view and restored zoom.
        Colorbar axes retain the limits calculated by the drawing function.

        Args:
            enabled: Whether to restore the first plot's limits.
            keep_home: Retain the original Home view during linked navigation.
            horizontal: Optional limits shared by linked time plots.

        Yields:
            Control to the drawing operation.
        """
        limits = None
        home = self._home_view if keep_home else None
        if enabled and self.figure.axes:
            axes = self.figure.axes[0]
            limits = horizontal or axes.get_xlim(), axes.get_ylim()
        yield
        if limits is not None and self.figure.axes:
            # Redrawing replaces the Axes objects referenced by toolbar
            # history. Rebuild Home and the current zoom against the new axes.
            self.toolbar.update()
            axes = self.figure.axes[0]
            if home is not None:
                axes.set_xlim(home[0])
                axes.set_ylim(home[1])
                self._home_view = home
            self.toolbar.push_current()
            axes.set_xlim(limits[0])
            axes.set_ylim(limits[1])
            self.toolbar.push_current()
            self._display_xlim = axes.get_xlim()
            self.canvas.draw_idle()

    def _remember_view(self) -> None:
        """Record fresh plot limits without emitting a navigation event."""
        self.toolbar.update()
        if self.figure.axes:
            axes = self.figure.axes[0]
            self._display_xlim = axes.get_xlim()
            self._home_view = axes.get_xlim(), axes.get_ylim()
            self.toolbar.push_current()
        else:
            self._display_xlim = None
            self._home_view = None
        QToolTip.hideText()

    def _navigated(self) -> None:
        """Report time navigation without reacting to drawing callbacks."""
        if not self.figure.axes:
            return
        limits = self.figure.axes[0].get_xlim()
        # Only a completed horizontal gesture changes the sample selection.
        # Frequency-only zoom must not trigger a new sample read.
        if limits != self._display_xlim:
            self._display_xlim = limits
            self.time_navigated.emit(limits)

    def _hover_region(self, event: MouseEvent) -> None:
        """Show original region JSON when the pointer is inside an overlay.

        Args:
            event: Canvas pointer event.
        """
        if (
            event.name != "figure_leave_event"
            and event.inaxes
            and not self.toolbar.mode
        ):
            for patch in reversed(event.inaxes.patches):
                if isinstance(patch, RegionPatch) and patch.contains(event)[0]:
                    metadata = json.dumps(
                        patch.region.metadata, indent=2, ensure_ascii=True
                    )
                    # Matplotlib events use physical pixels from the bottom
                    # left; Qt uses logical pixels from the top left.
                    point = self.canvas.mapToGlobal(
                        QPoint(
                            int(event.x / self.canvas.device_pixel_ratio),
                            self.canvas.height()
                            - int(event.y / self.canvas.device_pixel_ratio),
                        )
                    )
                    QToolTip.showText(
                        point,
                        "<pre>" + escape(metadata) + "</pre>",
                        self.canvas,
                    )
                    return
        QToolTip.hideText()

    def _pick_region(self, event: PickEvent) -> None:
        """Inspect regions only after an intentional left-button double-click.

        Args:
            event: Matplotlib artist pick event.
        """
        key = event.artist.get_gid()
        if (
            isinstance(key, str)
            and event.mouseevent.dblclick
            and event.mouseevent.button == MouseButton.LEFT
            and not self.toolbar.mode
        ):
            self.region_picked.emit(key)


__all__ = ["Draw", "MatplotlibPanel", "MetadataText"]
