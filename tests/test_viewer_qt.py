"""Offscreen desktop integration, navigation, and worker lifecycle tests."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("matplotlib")

from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QTreeWidget,
    QTreeWidgetItem,
)

from sigmf_zarr.store import SigMFZarrStore
from sigmf_zarr.viewer import DatasetSource, SampleWindow
from sigmf_zarr.viewer._display import (
    MAX_TOOLTIP_TEXT,
    bounded_json,
)
from sigmf_zarr.viewer._tasks import Tasks
from sigmf_zarr.viewer.plots import mean_power, peak_magnitude, rms, spectrum
from sigmf_zarr.viewer.qt import DatasetViewer, MatplotlibPanel


@pytest.fixture(scope="module")
def app() -> QApplication:
    """Keep one Qt application alive throughout the GUI tests.

    Returns:
        Offscreen application.
    """
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def wait_for(app: QApplication, predicate: Callable[[], bool]) -> None:
    """Process GUI events until a condition succeeds or a test times out.

    This operation raises `AssertionError` if the operation does not complete
    within ten seconds.

    Args:
        app: Qt application.
        predicate: Completion condition.
    """
    deadline = time.monotonic() + 10
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert predicate(), "Timed out waiting for the viewer"


def tree_item(
    parent: QTreeWidget | QTreeWidgetItem, *path: int
) -> QTreeWidgetItem:
    """Return a dataset tree item that must exist.

    Args:
        parent: Tree or item containing the first position.
        *path: Positions of successive descendants.

    Returns:
        The selected tree item.
    """
    item: QTreeWidget | QTreeWidgetItem | None = parent
    for index in path:
        if isinstance(item, QTreeWidget):
            item = item.topLevelItem(index)
        else:
            assert item is not None
            item = item.child(index)
    assert isinstance(item, QTreeWidgetItem)
    return item


def test_superseded_work_and_close(app: QApplication) -> None:
    """Late results must never replace a newer selection or reach closed UI.

    Args:
        app: Offscreen Qt application.
    """
    parent = QLabel()
    values: list[object] = []
    errors: list[str] = []
    gate = Event()
    entered = Event()
    tasks = Tasks(parent, errors.append, lambda *args: None)

    def old(stop: Event, progress: Callable[[int, int], None]) -> object:
        """Observe access during the test.

        Args:
            stop: Cancellation flag.
            progress: Progress callback.

        Returns:
            Observed operation result.
        """
        entered.set()
        gate.wait(5)
        return "old"

    try:
        tasks.submit("window", old, values.append)
        wait_for(app, entered.is_set)
        tasks.submit("window", lambda *args: "new", values.append)
        wait_for(app, lambda: values == ["new"])
        gate.set()
        tasks.close()
        app.processEvents()
        assert values == ["new"]
        assert not errors
    finally:
        gate.set()
        tasks.close()


def test_metrics_and_spectrum() -> None:
    """Bin-centered complex tones should preserve amplitude and frequency."""
    samples = 2 * np.exp(2j * np.pi * np.arange(64) / 8)
    window = SampleWindow("rec", 0, 0, {}, samples, {}, {})
    assert mean_power(window) == pytest.approx(4)
    assert rms(window) == pytest.approx(2)
    assert peak_magnitude(window) == pytest.approx(2)
    figure = Figure()
    spectrum(figure, window)
    line = figure.axes[0].lines[0]
    peak = np.argmax(line.get_ydata())
    assert np.asarray(line.get_xdata())[peak] == 0.125
    assert np.asarray(line.get_ydata())[peak] == pytest.approx(
        10 * np.log10(4)
    )


def test_matplotlib_panel_clear(app: QApplication) -> None:
    """Clearing the selection should remove an old plot.

    Args:
        app: Offscreen Qt application.
    """
    panel = MatplotlibPanel(spectrum)
    window = SampleWindow("rec", None, 0, {}, np.ones(8), {}, {})
    panel.set_window(window)
    assert panel.figure.axes
    panel.set_window(None)
    assert not panel.figure.axes
    panel.close()


def test_collection_only_catalog(app: QApplication, tmp_path: Path) -> None:
    """A store without recordings still exposes its collection metadata.

    Args:
        app: Offscreen Qt application.
        tmp_path: Temporary directory.
    """
    path = tmp_path / "collections.zarr"
    store = SigMFZarrStore.create(path)
    store.collections.create("Empty", recording_ids=[])
    widget = DatasetViewer(DatasetSource(path))
    try:
        wait_for(
            app, lambda: widget.status.text() == "This store has no recordings"
        )
        assert tree_item(widget.tree, 1).childCount() == 0
        widget.tree.setCurrentItem(tree_item(widget.tree, 0, 0))
        wait_for(app, lambda: widget.status.text() == "Collection: Empty")
        assert (
            '"recording_ids": []' in widget.collection_metadata.toPlainText()
        )
    finally:
        widget.close()
        app.processEvents()


def test_bounded_json_stops_at_limit() -> None:
    """Display text for huge metadata stays within the character limit."""
    value = {"items": [{"text": "y" * 100} for _ in range(100000)]}
    text = bounded_json(value, MAX_TOOLTIP_TEXT)
    assert text.startswith('{\n  "items": [')
    assert len(text) < MAX_TOOLTIP_TEXT + 100
    assert text.endswith("characters)")
    assert bounded_json({"a": 1}, MAX_TOOLTIP_TEXT) == '{\n  "a": 1\n}'
