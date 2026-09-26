"""Offscreen desktop integration, navigation, and worker lifecycle tests."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Generator
from pathlib import Path
from threading import Event, get_ident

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


@pytest.fixture
def viewer(
    app: QApplication, tmp_path: Path
) -> Generator[DatasetViewer, None, None]:
    """Open a real batched store in an embeddable viewer.

    Args:
        app: Qt application.
        tmp_path: Temporary directory.

    Yields:
        Viewer with 130 browsable items and multiple indexes.
    """
    path = tmp_path / "dataset.zarr"
    store = SigMFZarrStore.create(path)
    rec = store.recordings.create(
        "rec",
        batched=True,
        sample_shape=(2, 32),
        sample_axes=("iq", "time"),
        global_metadata={"test:class": "shared"},
    )
    samples = np.ones((130, 2, 32), dtype=np.float32)
    samples[:, 0] *= np.arange(130)[:, None]
    rec.append_samples(samples)
    rec.add_index(
        "class",
        np.arange(130) % 2,
        axis="item",
        field="test:class",
        labels=["BPSK", "QPSK"],
    )
    rec.add_index("snr", np.arange(130), axis="item", field="test:snr")
    rec.set_item_metadata(
        [
            {"global": {"test:keep": i % 3 == 0, "test:class": "item"}}
            for i in range(130)
        ]
    )
    store.collections.create(
        "Group A",
        recording_ids=["rec"],
        metadata={"description": "First group"},
    )
    group_b = store.collections.create("Group B")
    # The viewer must tolerate dangling references from external writers.
    with group_b.mutate() as group:
        group.attrs["recording_ids"] = ["rec", "missing"]
    store.collections.create("Empty", recording_ids=[])
    widget = DatasetViewer(DatasetSource(path))
    widget.resize(1200, 850)
    widget.show()
    try:
        wait_for(app, lambda: "Samples [0, 32)" in widget.status.text())
        yield widget
    finally:
        widget.close()
        app.processEvents()


def test_item_slider_and_precise_navigation(
    app: QApplication, viewer: DatasetViewer
) -> None:
    """Slider and numeric navigation should select original individual items.

    Args:
        app: Offscreen Qt application.
        viewer: Populated record browser.
    """
    assert viewer.item_slider.maximum() == 129
    assert viewer.item_position.value() == 1
    assert not viewer.previous_item.isEnabled()
    viewer.item_slider.setValue(127)
    viewer.step_item(1)
    wait_for(app, lambda: "Item 128 |" in viewer.status.text())
    assert viewer.item_position.value() == 129
    viewer.item_position.setValue(130)
    wait_for(app, lambda: "Item 129 |" in viewer.status.text())
    assert viewer.item_slider.value() == 129
    assert not viewer.next_item.isEnabled()
    viewer.step_item(-1)
    wait_for(app, lambda: "Item 128 |" in viewer.status.text())
    viewer.timeline.set_range(28, 32)
    wait_for(app, lambda: "Samples [28, 32)" in viewer.status.text())


def test_custom_panels_and_worker_metrics(
    app: QApplication, viewer: DatasetViewer, tmp_path: Path
) -> None:
    """Consumers should register ordinary widgets and independent metrics.

    Args:
        app: Offscreen Qt application.
        viewer: Populated record browser.
        tmp_path: Directory receiving the screenshot.
    """
    main_thread = get_ident()
    threads = []
    received = []
    label = QLabel()

    def update(window: SampleWindow | None) -> None:
        """Observe access during the test.

        Args:
            window: Selected sample window, or None.
        """
        assert get_ident() == main_thread
        if window is not None:
            received.append(window.item)
            label.setText(str(window.item))

    def metric(window: SampleWindow) -> float:
        """Observe access during the test.

        Args:
            window: Selected sample window, or None.

        Returns:
            Observed operation result.
        """
        threads.append(get_ident())
        return float(len(window.samples))

    viewer.add_panel("Custom", label, update)
    viewer._metrics = {"Length": metric}
    viewer.step_item(1)
    wait_for(app, lambda: received == [1])
    assert label.text() == "1"
    assert threads
    assert all(thread != main_thread for thread in threads)
    assert "Length: 32" in viewer.metric_text.text()
    assert viewer.grab().save(str(tmp_path / "viewer.png"))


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


def test_metadata_scopes_remain_separate(
    app: QApplication, viewer: DatasetViewer
) -> None:
    """Stored scopes must preserve overridden fields and exclude indexes.

    Args:
        app: Offscreen Qt application.
        viewer: Populated record browser.
    """
    viewer.index_selection.item(0).setSelected(True)
    assert viewer.tabs.isTabVisible(viewer.tabs.indexOf(viewer.indexes))
    wait_for(app, lambda: "BPSK" in viewer.indexes.toPlainText())
    shared = json.loads(viewer.recording_metadata.toPlainText())
    item = json.loads(viewer.item_metadata.toPlainText())
    resolved = json.loads(viewer.metadata.toPlainText())
    indexes = json.loads(viewer.indexes.toPlainText())
    assert shared["global"]["test:class"] == "shared"
    assert item == {"global": {"test:class": "item", "test:keep": True}}
    assert resolved["global"]["test:class"] == "item"
    assert "indexes" not in resolved
    assert indexes["class"]["label"] == "BPSK"
    assert not viewer.tabs.isTabVisible(viewer.tabs.indexOf(viewer.metadata))
    viewer.show_resolved.setChecked(True)
    assert viewer.tabs.isTabVisible(viewer.tabs.indexOf(viewer.metadata))
    assert not viewer.tabs.isTabVisible(
        viewer.tabs.indexOf(viewer.channel_metadata)
    )
    group = tree_item(viewer.tree, 0, 1)
    viewer.tree.setCurrentItem(group)
    wait_for(app, lambda: viewer.status.text() == "Collection: Group A")
    assert viewer.tabs.currentWidget() is viewer.collection_metadata
    assert viewer.recording_metadata.toPlainText() == ""
    assert viewer.item_metadata.toPlainText() == ""
    assert viewer.indexes.toPlainText() == ""
    viewer.tree.setCurrentItem(tree_item(group, 0))
    viewer.tabs.setCurrentWidget(viewer.recording_metadata)
    wait_for(app, lambda: "Item 0 |" in viewer.status.text())
    assert viewer.tabs.currentWidget() is viewer.recording_metadata


def test_channel_metadata_follows_coordinate(
    app: QApplication, tmp_path: Path
) -> None:
    """Channel attributes must follow the selector without entering item JSON.

    Args:
        app: Offscreen Qt application.
        tmp_path: Temporary directory.
    """
    path = tmp_path / "channels.zarr"
    store = SigMFZarrStore.create(path)
    rec = store.recordings.create(
        "rec",
        batched=False,
        sample_dtype="complex64",
        sample_shape=(2, 8),
        sample_axes=("channel", "time"),
        channel_metadata=[{"test:receiver": "A"}, {"test:receiver": "B"}],
    )
    rec.set_samples(np.ones((2, 8), dtype=np.complex64))
    viewer = DatasetViewer(DatasetSource(path))
    try:
        wait_for(app, lambda: '"A"' in viewer.channel_metadata.toPlainText())
        assert viewer.tabs.isTabVisible(
            viewer.tabs.indexOf(viewer.channel_metadata)
        )
        assert not viewer.tabs.isTabVisible(
            viewer.tabs.indexOf(viewer.item_metadata)
        )
        assert "test:receiver" not in viewer.recording_metadata.toPlainText()
        viewer._coordinates["channel"].setValue(1)
        assert viewer.channel_metadata.toPlainText() == ""
        wait_for(app, lambda: '"B"' in viewer.channel_metadata.toPlainText())
    finally:
        viewer.close()
        app.processEvents()


def test_index_names_keep_exact_identity(
    app: QApplication, tmp_path: Path
) -> None:
    """Names that Qt would display identically must stay distinct.

    Args:
        app: Offscreen Qt application.
        tmp_path: Temporary directory.
    """
    path = tmp_path / "names.zarr"
    store = SigMFZarrStore.create(path)
    rec = store.recordings.create(
        "rec", batched=True, sample_shape=(2, 16), sample_axes=("iq", "time")
    )
    rec.append_samples(np.ones((2, 2, 16), dtype=np.float32))
    rec.add_index("snr", [10, 11], axis="item", field="test:snr")
    rec.add_index("other", [-99, -98], axis="item", field="test:other")
    store.close()
    indexes = path / "recordings" / "rec" / "indexes"
    try:
        (indexes / "other").rename(indexes / os.fsdecode(b"snr\xff"))
    except UnicodeEncodeError:
        pytest.skip("The file system does not accept undecodable names")
    viewer = DatasetViewer(DatasetSource(path))
    viewer.show()
    try:
        wait_for(app, lambda: "Samples [0, 16)" in viewer.status.text())
        selection = viewer.index_selection
        assert [selection.item(i).text() for i in range(2)] == [
            "snr",
            "snr\\udcff",
        ]
        selection.item(1).setSelected(True)
        assert viewer._selected_indexes() == ["snr\udcff"]
        # The format forbids lone surrogates in names, so the viewer reports
        # the name instead of reading the index under another name.
        wait_for(app, lambda: "lone surrogates" in viewer.status.text())
        assert "snr: 10" not in viewer.index_text.text()
    finally:
        viewer.close()
        app.processEvents()


def test_bounded_json_stops_at_limit() -> None:
    """Display text for huge metadata stays within the character limit."""
    value = {"items": [{"text": "y" * 100} for _ in range(100000)]}
    text = bounded_json(value, MAX_TOOLTIP_TEXT)
    assert text.startswith('{\n  "items": [')
    assert len(text) < MAX_TOOLTIP_TEXT + 100
    assert text.endswith("characters)")
    assert bounded_json({"a": 1}, MAX_TOOLTIP_TEXT) == '{\n  "a": 1\n}'
