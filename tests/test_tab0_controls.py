"""Resizable controls and consistent view behaviour during manual/automatic use."""

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from support import make_event, navigation_setup, mock_detection
import tab0_pyqtgraph as tab0
import pyqtgraph as pg
from tab1_pyqtgraph import PreprocessingDialog


def test_controls_splitter_can_enlarge_file_list(app, qtbot, project_root):
    view = app.plot0
    app.resize(1800, 1100)
    app.show()
    qtbot.waitUntil(lambda: view.vertical_splitter.height() > 400)
    qtbot.wait(20)
    before = view.file_list.height()
    top, bottom = view.vertical_splitter.sizes()
    view.vertical_splitter.moveSplitter(top + 100, 1)
    qtbot.wait(20)
    assert view.file_list.height() > before + 50
    assert view.vertical_splitter.orientation() == Qt.Orientation.Vertical
    assert view.estimator_combo.currentText() == tab0.MORPHOLOGICAL
    assert view.estimator_stack.currentIndex() == view.estimator_combo.currentIndex()
    assert view.reset_view_check.isChecked()
    assert view.stop_after_input.text() == ""
    assert view.stop_after_input.placeholderText() == view.stop_after_time_input.placeholderText() == "No limit"
    assert app.grab().save(str(project_root / ".pytest_cache" / "tab0_controls_preview.png"))


@pytest.mark.parametrize("reset", [False, True])
@pytest.mark.parametrize("automatic", [False, True])
def test_trace_and_event_ranges_follow_reset_choice(app, monkeypatch, qtbot, reset, automatic):
    view = app.plot0
    events = [make_event("Event 1", "trace_0.tdms"),
              make_event("Event 2", "trace_1.tdms", amplitude=4)]
    navigation_setup(view, events, count=3, detected=(0, 1))
    view.show_event(0)
    view.reset_view_check.setChecked(reset)
    view.trace_plot.setRange(xRange=(30e-6, 80e-6), yRange=(-2, 0.5), padding=0)
    view.event_plot.setRange(xRange=(2e-6, 12e-6), yRange=(-1.4, -0.3), padding=0)
    trace_range = view.trace_plot.getViewBox().viewRange()
    event_range = view.event_plot.getViewBox().viewRange()
    if automatic:
        mock_detection(monkeypatch, view)
        monkeypatch.setattr(view, "warning", lambda message: pytest.fail(message))
        monkeypatch.setattr(tab0.QMessageBox, "question", lambda *args: pytest.fail("Next-file run must not prompt"))
        view.automatic_append_check.setChecked(True)
        view.automatic_plotting_check.setChecked(True)
        view.btn_detect_all_traces.click()
        assert view.reset_view_check.isEnabled()
        qtbot.waitUntil(lambda: view._plotting_run is None)
    else:
        view.show_event(1)
    for plot, previous in ((view.trace_plot, trace_range), (view.event_plot, event_range)):
        actual = plot.getViewBox().viewRange()
        if reset:
            assert not np.allclose(actual, previous, atol=1e-12)
        else:
            np.testing.assert_allclose(actual, previous, rtol=0, atol=1e-12)


@pytest.mark.parametrize("plotting", [False, True])
def test_next_file_run_preserves_current_review_and_noops_at_end(app, monkeypatch, qtbot, plotting):
    view = app.plot0
    current = make_event("Event 1", "trace_0.tdms")
    current.reject = True
    navigation_setup(view, [current], count=2)
    view.show_trace(0)
    mock_detection(monkeypatch, view)
    monkeypatch.setattr(tab0.QMessageBox, "question", lambda *args: pytest.fail("Unexpected replacement prompt"))
    view.automatic_append_check.setChecked(True)
    view.automatic_plotting_check.setChecked(plotting)
    view.on_detect_all_traces_clicked()
    if plotting:
        qtbot.waitUntil(lambda: view._plotting_run is None)
    assert current in view.events and current.reject
    assert [event.file for event in view.events] == ["trace_0.tdms", "trace_1.tdms"]
    view.show_trace(1)
    previous = list(view.events)
    monkeypatch.setattr(view, "build_extractor", lambda: pytest.fail("No file follows the last file"))
    view.on_detect_all_traces_clicked()
    assert view._plotting_run is None and view.events == previous


def test_previous_limit_labels_are_staggered_for_short_events(app, qtbot, project_root):
    view = app.plot1
    view.raw_traces_mem = [np.r_[np.ones(600), np.zeros(5), np.ones(595)]]
    view.numfiles = 1
    view.tab0_event_bounds = [(600, 605)]
    dialog = PreprocessingDialog(view)
    qtbot.addWidget(dialog)
    dialog.resize(1100, 800)
    dialog.show()
    qtbot.wait(30)
    labels = [item.label for item in dialog.trace_plot.items()
              if isinstance(item, pg.InfiniteLine) and item.label is not None
              and item.label.textItem.toPlainText().startswith("Previous")]
    assert len(labels) == 2
    rectangles = [label.mapRectToScene(label.boundingRect()) for label in labels]
    assert not rectangles[0].intersects(rectangles[1])
    assert dialog.grab().save(str(project_root / ".pytest_cache" / "preprocessing_previous_limits_preview.png"))


def test_show_events_only_controls_trace_overlays_and_counts_move_below(app):
    view = app.plot0
    events = [make_event("Event 1", "trace_0.tdms"),
              make_event("Event 2", "trace_0.tdms", start=60)]
    events[1].reject = True
    navigation_setup(view, events, count=2, detected=(0, 1))
    view.refresh_trace_plot()
    assert view.show_events_check.isChecked()
    assert view.status_label.text() == "Trace 1/2: trace_0.tdms"
    assert view.trace_event_count_label.text() == "2 event(s)"
    assert len([item for item in view.trace_plot.items() if isinstance(item, pg.LinearRegionItem)]) == 3

    view.show_events_check.setChecked(False)
    assert not any(isinstance(item, (pg.LinearRegionItem, pg.ArrowItem)) for item in view.trace_plot.items())
    assert view.current_event_region is None and view.current_event_arrow is None
    assert view.event_at(sum(view._event_span(events[0])) / 2) is None
    assert view.trace_event_count_label.text() == "2 event(s)"
    view.show_event(0)
    assert view.event_plot.listDataItems()  # The separate event preview still works.
    view.show_trace(1)
    assert view.status_label.text() == "Trace 2/2: trace_1.tdms"
    assert view.trace_event_count_label.text() == "0 event(s)"
    view.show_trace(0)
    assert not any(isinstance(item, pg.LinearRegionItem) for item in view.trace_plot.items())
    view.show_events_check.setChecked(True)
    assert len([item for item in view.trace_plot.items() if isinstance(item, pg.LinearRegionItem)]) == 3
    assert view.events == events and events[1].reject


def test_show_events_can_be_changed_during_automatic_plotting(app, monkeypatch, qtbot):
    view = app.plot0
    navigation_setup(view, [], count=3, detected=())
    mock_detection(monkeypatch, view)
    view.automatic_plotting_check.setChecked(True)
    view.on_detect_all_traces_clicked()
    assert view.show_events_check.isEnabled()
    view.show_events_check.setChecked(False)
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert len(view.events) == 3
    assert not any(isinstance(item, (pg.LinearRegionItem, pg.ArrowItem)) for item in view.trace_plot.items())
    assert view.trace_event_count_label.text() == "1 event(s)"
    view.show_events_check.setChecked(True)
    assert len([item for item in view.trace_plot.items() if isinstance(item, pg.LinearRegionItem)]) == 2
