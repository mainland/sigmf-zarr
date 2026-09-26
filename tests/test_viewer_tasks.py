"""Offscreen desktop integration, navigation, and worker lifecycle tests."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from threading import Event

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("matplotlib")

from PySide6.QtWidgets import (
    QApplication,
    QLabel,
)

from sigmf_zarr.viewer._tasks import Tasks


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
