"""Excluded recordings remain inspectable but do not participate in analysis."""

import numpy as np
import pytest
from PyQt6.QtCore import Qt

from tracetamer import tab0_pyqtgraph as tab0
from support import make_event, padded_event, navigation_setup, mock_detection
from tracetamer.extractor_utils.traces import Trace, TracesManager


@pytest.fixture
def files(app):
    view = app.plot0
    events = [make_event(f"Event {i + 1}", f"trace_{i}.tdms") for i in range(3)]
    navigation_setup(view, events, count=3, detected=range(3))
    view._refresh_file_list()
    view.show_trace(1)
    return view, events


def test_toggle_strikes_out_selected_file_and_retains_reviewed_events(files, qtbot):
    view, events = files
    view.parent.showNormal()
    view.parent.resize(1400, 900)
    qtbot.wait(1)
    assert view.btn_toggle_file_inclusion.geometry().left() > view.input_file_count_label.geometry().right()
    assert view.btn_toggle_file_inclusion.parentWidget().rect().contains(view.btn_toggle_file_inclusion.geometry())
    events[1].reject = True
    manager = view.event_manager
    assert view.btn_toggle_file_inclusion.text() == "Exclude file"
    qtbot.mouseClick(view.btn_toggle_file_inclusion, Qt.MouseButton.LeftButton)
    assert not view.traces_manager[1].include
    assert view.file_list.item(1).font().strikeOut()
    assert view.btn_toggle_file_inclusion.text() == "Include file"
    assert not view.btn_detect_this_trace.isEnabled()
    assert view.current_trace_idx == 1 and view.event_manager is manager
    qtbot.mouseClick(view.btn_toggle_file_inclusion, Qt.MouseButton.LeftButton)
    assert view.traces_manager[1].include
    assert not view.file_list.item(1).font().strikeOut()
    assert view.btn_toggle_file_inclusion.text() == "Exclude file"
    assert view.btn_detect_this_trace.isEnabled()
    assert events[1].reject  # Inclusion never changes review decisions.


@pytest.mark.parametrize("continuous", [False, True])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("navigation", ["trace", "event", "accepted event"])
def test_navigation_skips_excluded_file(files, monkeypatch, continuous, direction, navigation):
    view, _ = files
    view.traces_manager[1].include = False
    monkeypatch.setattr(view, "build_extractor", lambda: pytest.fail("Excluded file detected"))
    view.show_trace(0 if direction > 0 else 2)
    view.continuous_detection_check.setChecked(continuous)
    if navigation == "trace":
        (view.btn_next_trace if direction > 0 else view.btn_prev_trace).click()
    else:
        view.skip_rejected_events_check.setChecked(navigation == "accepted event")
        view.navigate_event(direction)
    assert view.current_trace_idx == (2 if direction > 0 else 0)


def test_direct_selection_inspects_excluded_file_without_detecting(files, monkeypatch):
    view, _ = files
    view.traces_manager[1].include = False
    view.show_trace(0)
    monkeypatch.setattr(view, "build_extractor", lambda: pytest.fail("Excluded file detected"))
    view.continuous_detection_check.setChecked(True)
    view.on_input_file_clicked(view.file_list.item(1))
    assert view.current_trace_idx == 1
    np.testing.assert_array_equal(view.current_trace().data, -np.ones(200))
    assert view.btn_toggle_file_inclusion.text() == "Include file"
    assert not view.detect_trace(1, replace_existing=True)


def test_exclusion_survives_rebuild_and_clear_events_but_clear_files_resets_it(files, monkeypatch):
    view, _ = files
    excluded = view.traces_manager[1].get_name()
    view.traces_manager[1].include = False
    def manager_for_files(names, lazy, progress_callback=None):
        manager = TracesManager()
        for name in names:
            manager.add_trace(Trace(-np.ones(200), name))
        return manager
    monkeypatch.setattr(tab0, "traces_manager_from_filelist", manager_for_files)
    view.tdms_files = sorted(["earlier.tdms", *view.tdms_files])
    view._refresh_file_list()
    view.rebuild_traces_manager()
    held = next(trace for trace in view.traces_manager if trace.get_name() == excluded)
    assert not held.include and view.traces_manager[0].include
    assert view.file_list.item(2).font().strikeOut()
    view.on_clear_events_clicked()
    assert not held.include
    view.on_clear_files_clicked()
    assert view.traces_manager is None and not view.btn_toggle_file_inclusion.isEnabled()
    view.tdms_files = [excluded]
    view._refresh_file_list()
    view.rebuild_traces_manager()
    assert view.traces_manager[0].include
    assert not view.file_list.item(0).font().strikeOut()


def test_unloading_samples_preserves_include_flag():
    trace = Trace(np.ones(20), "lazy.tdms", loader=lambda _: np.ones(20))
    trace.include = False
    trace.unload()
    assert not trace.include and not trace.is_loaded


@pytest.mark.parametrize("plotting", [False, True])
@pytest.mark.parametrize("file_limit", ["", "0", "1"])
def test_automatic_detection_never_reads_excluded_files(app, monkeypatch, qtbot, plotting, file_limit):
    view = app.plot0
    navigation_setup(view, [], count=4, detected=())
    view._refresh_file_list()
    view.traces_manager[0].include = False
    view.traces_manager[2].include = False
    def forbidden(_):
        pytest.fail("Excluded recording was read")
    for index in (0, 2):
        view.traces_manager[index]._data = None
        view.traces_manager[index]._loader = forbidden
    calls = []
    extractor = mock_detection(monkeypatch, view)
    process = extractor.process_trace
    def detect(trace, manager):
        calls.append(trace.get_name())
        process(trace, manager)
    extractor.process_trace = detect
    view.automatic_plotting_check.setChecked(plotting)
    view.stop_after_input.setText(file_limit)
    view.on_detect_all_traces_clicked()
    if plotting:
        qtbot.waitUntil(lambda: view._plotting_run is None)
    expected = ["trace_1.tdms"] if file_limit == "0" else ["trace_1.tdms", "trace_3.tdms"]
    assert calls == expected
    assert {event.file for event in view.events} == set(expected)
    assert view.detected_trace_names == set(expected)


def test_pause_then_exclude_upcoming_file_is_honoured_on_resume(app, monkeypatch, qtbot):
    view = app.plot0
    navigation_setup(view, [], count=3, detected=())
    view._refresh_file_list()
    extractor = mock_detection(monkeypatch, view)
    process = extractor.process_trace
    calls = []
    def detect(trace, manager):
        calls.append(trace.get_name())
        process(trace, manager)
        if len(calls) == 1:
            view.btn_pause_automatic.click()
    extractor.process_trace = detect
    view.automatic_plotting_check.setChecked(True)
    view.on_detect_all_traces_clicked()
    assert not view.btn_toggle_file_inclusion.isEnabled()
    qtbot.waitUntil(lambda: view._plotting_run is not None and view._plotting_run.state == "paused")
    view.on_input_file_clicked(view.file_list.item(1))
    view.btn_toggle_file_inclusion.click()
    assert not view.traces_manager[1].include
    view.btn_resume_automatic.click()
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert calls == ["trace_0.tdms", "trace_2.tdms"]
    assert view.file_list.item(1).font().strikeOut()


def test_all_excluded_is_safe_and_reversible(files, monkeypatch):
    view, events = files
    for row in range(3):
        view.show_trace(row)
        view.btn_toggle_file_inclusion.click()
    monkeypatch.setattr(view, "build_extractor", lambda: pytest.fail("Nothing should detect"))
    assert not view.btn_detect_all_traces.isEnabled()
    assert not view.btn_send_to_tab1.isEnabled()
    assert view.accepted_events() == []
    view.on_detect_all_traces_clicked()
    view.continuous_detection_check.setChecked(True)
    view.on_prev_trace_clicked()
    view.navigate_event(-1)
    assert view.current_trace_idx == 2 and view.events == events
    view.on_input_file_clicked(view.file_list.item(0))
    assert view.current_trace_idx == 0
    view.btn_toggle_file_inclusion.click()
    assert view.accepted_events() == [events[0]]


def test_export_omits_excluded_files_and_restores_eligibility(app, monkeypatch):
    view = app.plot0
    events = [padded_event(source=f"trace_{i}.tdms", name=f"Event {i + 1}") for i in range(2)]
    navigation_setup(view, events, count=2, detected=(0, 1))
    view.traces_manager[1].include = False
    monkeypatch.setattr(view, "_confirm_replace_tab1_data", lambda _: True)
    view.on_send_to_tab1_clicked()
    assert app.plot1.numfiles == 1 and len(app.plot1.trace_sources) == 1
    assert app.plot1.trace_sources[0].startswith("trace_0.tdms:")
    assert len(view.event_manager) == 2 and not events[1].reject
    view.traces_manager[1].include = True
    assert view.accepted_events() == events
