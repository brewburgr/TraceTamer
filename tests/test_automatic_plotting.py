"""Interactive automatic detection: preview, pause, review and anchored resume."""

import numpy as np
import pytest

from tracetamer import tab0_pyqtgraph as tab0
from PyQt6.QtWidgets import QProgressDialog
from support import make_event, navigation_setup, mock_detection
from tracetamer.extractor_utils.traces import Trace


@pytest.fixture
def plotting(app, monkeypatch):
    view = app.plot0
    old = [make_event("Event 1", "trace_0.tdms"), make_event("Event 2", "trace_2.tdms")]
    navigation_setup(view, old, count=4, detected=(0, 2))
    for event in old:
        event.reject = True
    view._refresh_file_list()
    view.show_trace(0)
    view.automatic_append_check.setChecked(True)
    view.automatic_plotting_check.setChecked(True)
    extractor = mock_detection(monkeypatch, view)
    process = extractor.process_trace
    calls, dialogs = [], []
    def detect(trace, manager):
        calls.append(trace.get_name())
        process(trace, manager)
    extractor.process_trace = detect
    def confirm(*args):
        dialogs.append(args)
        return tab0.QMessageBox.StandardButton.Yes
    monkeypatch.setattr(tab0.QMessageBox, "question", confirm)
    monkeypatch.setattr(tab0, "QProgressDialog", lambda *args: pytest.fail("Plotting progress must be non-modal"))
    monkeypatch.setattr(view, "warning", lambda message: pytest.fail(message))
    return view, old, extractor, calls, dialogs


def pause_after_first_file(view, extractor, qtbot):
    process = extractor.process_trace
    def detect(trace, manager):
        process(trace, manager)
        view.btn_pause_automatic.click()
        assert not view.btn_reject_event.isEnabled()
    extractor.process_trace = detect
    view.btn_detect_all_traces.click()
    qtbot.waitUntil(lambda: view._plotting_run is not None and view._plotting_run.state == "paused")
    extractor.process_trace = process


@pytest.mark.parametrize("skip_processed", [False, True])
def test_paused_reviews_survive_and_browsing_does_not_move_resume_anchor(plotting, qtbot, skip_processed):
    view, old, extractor, calls, dialogs = plotting
    pause_after_first_file(view, extractor, qtbot)
    assert calls == ["trace_1.tdms"]
    assert not view.plotting_progress_panel.isHidden()
    assert view.plotting_progress_bar.value() == 1
    assert view.btn_pause_automatic.isEnabled() is False
    assert view.btn_resume_automatic.isEnabled()
    assert view.file_list.isEnabled() and view.btn_reject_event.isEnabled()
    assert all(widget.isEnabled() for widget in (
        view.detection_parameters_group, view.preprocessing_group,
        view.baseline_group, view.event_filter_group, view.apply_filtering_check,
        view.manual_filter_group,
    ))
    assert not view.btn_select_input.isEnabled() and not view.btn_clear_events.isEnabled()
    assert not view.btn_detect_all_traces.isEnabled()
    completed = view.current_event()
    view.btn_reject_event.click()
    assert completed.rejection_reasons == {"manual"}
    view.show_event(view.events.index(old[1]))
    view.btn_accept_event.click()
    assert not old[1].reject
    view.show_trace(0)
    assert view._plotting_run.next_index == 2
    view.automatic_resume_combo.setCurrentIndex(1 if skip_processed else 0)
    view.btn_resume_automatic.click()
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert calls == ["trace_1.tdms"] + (["trace_3.tdms"] if skip_processed else ["trace_2.tdms", "trace_3.tdms"])
    assert completed in view.events and completed.rejection_reasons == {"manual"}
    assert old[0] in view.events and old[0].reject
    assert (old[1] in view.events) == skip_processed
    assert len(dialogs) == (0 if skip_processed else 1)
    assert view.plotting_progress_bar.value() == 3
    assert not view.plotting_progress_panel.isHidden()
    assert view.btn_select_input.isEnabled() and view.btn_detect_all_traces.isEnabled()


def test_declining_override_keeps_session_paused(plotting, qtbot, monkeypatch):
    view, old, extractor, calls, _ = plotting
    pause_after_first_file(view, extractor, qtbot)
    view.automatic_resume_combo.setCurrentIndex(0)
    monkeypatch.setattr(tab0.QMessageBox, "question", lambda *args: tab0.QMessageBox.StandardButton.No)
    view.btn_resume_automatic.click()
    assert view._plotting_run.state == "paused" and view._plotting_run.next_index == 2
    assert calls == ["trace_1.tdms"] and old[1] in view.events
    view.btn_stop_automatic.click()
    assert view._plotting_run is None and view.btn_select_input.isEnabled()


def test_fresh_run_clears_once_and_preserves_reviews_after_resume(plotting, qtbot):
    view, old, extractor, calls, _ = plotting
    view.automatic_append_check.setChecked(False)
    pause_after_first_file(view, extractor, qtbot)
    completed = view.current_event()
    assert calls == ["trace_0.tdms"] and not any(event in view.events for event in old)
    view.btn_reject_event.click()
    view.show_trace(3)
    view.btn_resume_automatic.click()
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert calls == [f"trace_{i}.tdms" for i in range(4)]
    assert completed in view.events and completed.rejection_reasons == {"manual"}
    assert len(view.events) == len(view.event_manager) == 4


def test_files_detected_while_browsing_paused_are_skipped_on_resume(plotting, qtbot):
    view, _, extractor, calls, _ = plotting
    pause_after_first_file(view, extractor, qtbot)
    view.continuous_detection_check.setChecked(True)
    view.on_input_file_clicked(view.file_list.item(3))
    reviewed = view.current_event()
    assert calls == ["trace_1.tdms", "trace_3.tdms"] and reviewed.file == "trace_3.tdms"
    view.btn_reject_event.click()
    assert reviewed.reject and view._plotting_run.next_index == 2
    view.automatic_resume_combo.setCurrentIndex(1)
    view.btn_resume_automatic.click()
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert calls == ["trace_1.tdms", "trace_3.tdms"]
    assert reviewed in view.events and reviewed.rejection_reasons == {"manual"}


def test_pause_before_first_commit_respects_skip_choice_and_keeps_review_edits(plotting, qtbot):
    view, old, _, calls, _ = plotting
    view.automatic_append_check.setChecked(False)
    view.btn_detect_all_traces.click()
    view.btn_pause_automatic.click()
    qtbot.waitUntil(lambda: view._plotting_run.state == "paused")
    assert calls == [] and view.events == old
    view.show_event(view.events.index(old[0]))
    view.btn_accept_event.click()
    view.automatic_resume_combo.setCurrentIndex(1)
    view.btn_resume_automatic.click()
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert calls == ["trace_1.tdms", "trace_3.tdms"]
    assert old[0] in view.events and not old[0].reject
    assert old[1] in view.events and old[1].reject


def test_turning_plotting_off_restores_previous_progress_dialog(plotting, qtbot, monkeypatch):
    view, _, extractor, _, _ = plotting
    pause_after_first_file(view, extractor, qtbot)
    view.btn_stop_automatic.click()
    view.automatic_plotting_check.setChecked(False)
    assert view.plotting_progress_panel.isHidden()
    dialogs = []
    def make_dialog(*args):
        dialogs.append(args)
        return QProgressDialog(*args)
    monkeypatch.setattr(tab0, "QProgressDialog", make_dialog)
    view.stop_after_input.setText("0")
    view.btn_detect_all_traces.click()
    assert len(dialogs) == 1 and view._plotting_run is None
    assert view.plotting_progress_panel.isHidden()


def test_skip_processed_also_skips_successfully_empty_files(plotting, qtbot):
    view, old, extractor, calls, _ = plotting
    view.events.remove(old[1])
    view.reorder_events()
    pause_after_first_file(view, extractor, qtbot)
    view.automatic_resume_combo.setCurrentIndex(1)
    view.btn_resume_automatic.click()
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert calls == ["trace_1.tdms", "trace_3.tdms"]
    assert "trace_2.tdms" in view.detected_trace_names
    assert not any(event.file == "trace_2.tdms" for event in view.events)


def test_previews_show_every_event_including_rejected_and_empty_traces(plotting, monkeypatch, qtbot):
    view, _, extractor, _, _ = plotting
    visits, seen = [], []
    show_trace, plot_event = view.show_trace, view.plot_current_event
    def display_trace(index):
        visits.append(index)
        show_trace(index)
    def display_event():
        event = view.current_event()
        if event is not None:
            seen.append((event.file, event.file_idx_start))
        plot_event()
    monkeypatch.setattr(view, "show_trace", display_trace)
    monkeypatch.setattr(view, "plot_current_event", display_event)
    def detect(trace, manager):
        if trace.get_name() != "trace_1.tdms":
            for i, start in enumerate((10, 60)):
                manager.add_event(make_event(f"Event {i + 1}", trace.get_name(), start=start))
    extractor.process_trace = detect
    check, lower, _ = view.filter_fields["duration"]
    check.setChecked(True)
    lower.setText("1000")
    view.skip_rejected_events_check.setChecked(True)
    view.btn_detect_all_traces.click()
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert visits == [1, 2, 3]
    assert set(seen) == {(source, start) for source in ("trace_2.tdms", "trace_3.tdms") for start in (10, 60)}
    assert all(event.reject for event in view.events)
    assert view.plotting_progress_bar.value() == view.plotting_progress_bar.maximum() == 3
    assert "Detection complete" in view.plotting_progress_label.text()


@pytest.mark.parametrize("seconds,files,count", [("0", "2", 0), ("0.5", "2", 1), ("None", "0", 1), ("", "1", 2)])
def test_plotting_obeys_both_limits(plotting, monkeypatch, qtbot, seconds, files, count):
    view, old, extractor, calls, _ = plotting
    clock = [0.]
    process = extractor.process_trace
    def detect(trace, manager):
        process(trace, manager)
        clock[0] += 1.
    extractor.process_trace = detect
    monkeypatch.setattr(tab0.time, "monotonic", lambda: clock[0])
    view.stop_after_time_input.setText(seconds)
    view.stop_after_input.setText(files)
    view.btn_detect_all_traces.click()
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert calls == [f"trace_{i}.tdms" for i in range(1, 1 + count)]
    assert old[0] in view.events
    if count == 0:
        assert view.events == old and view.analysis_mode == "manual"


def test_paused_time_does_not_consume_processing_budget(plotting, monkeypatch, qtbot):
    view, _, extractor, calls, _ = plotting
    clock = [0.]
    process = extractor.process_trace
    def detect(trace, manager):
        process(trace, manager)
        clock[0] += 1.
    extractor.process_trace = detect
    monkeypatch.setattr(tab0.time, "monotonic", lambda: clock[0])
    view.stop_after_time_input.setText("1.5")
    pause_after_first_file(view, extractor, qtbot)
    clock[0] += 1000.
    view.automatic_resume_combo.setCurrentIndex(0)
    view.btn_resume_automatic.click()
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert calls == ["trace_1.tdms", "trace_2.tdms"]
    assert "Stopped at time limit" in view.plotting_progress_label.text()


def test_resume_rebuilds_extractor_and_filters_with_remaining_file_budget(plotting, monkeypatch, qtbot):
    view, old, extractor, calls, _ = plotting
    view.stop_after_input.setText("1")  # Two files total, including the first.
    pause_after_first_file(view, extractor, qtbot)
    run = view._plotting_run
    completed = view.current_event()
    completed.reject = True
    previous_settings = dict(view.trace_detection_settings[completed.file])
    raw = np.zeros(2000)
    raw[800:1000] = -3
    view.traces_manager.traces[2] = Trace(raw, "trace_2.tdms")
    view.threshold_input.setText("1.5")
    view.downsample_input.setText("2")
    view.dip_tolerance_input.setText("4")
    view.event_padding_input.setText("40")
    view.estimator_combo.setCurrentText(tab0.MEAN)
    view.mean_full_trace_check.setChecked(True)
    view.denoising_combo.setCurrentText("Butterworth")
    check, lower, _ = view.filter_fields["duration"]
    check.setChecked(True)
    lower.setText("3000")  # Longer than the entire synthetic recording.
    built = []
    def rebuild():
        result = type(view).build_extractor(view)
        built.append(result)
        return result
    monkeypatch.setattr(view, "build_extractor", rebuild)
    monkeypatch.setattr(view, "detection_settings", lambda item: type(view).detection_settings(view, item))
    view.automatic_resume_combo.setCurrentIndex(0)
    view.btn_resume_automatic.click()
    assert run.extractor is built[0] and run.extractor is not extractor
    assert run.extractor.rules["threshold"] == -1.5
    assert run.extractor.rules["decimate factor"] == 2
    assert isinstance(run.extractor.baseline_estimator, tab0.MeanEstimator)
    assert run.extractor.denoiser.method == "Butterworth"
    assert run.next_index == 2 and run.end == 3 and run.completed == 1
    assert not view.event_filter_group.isEnabled()
    assert not view.detection_parameters_group.isEnabled()
    qtbot.waitUntil(lambda: view._plotting_run is None)
    resumed = [event for event in view.events if event.file == "trace_2.tdms"]
    assert len(resumed) == 1
    assert resumed[0].rejection_reasons == {"filter"}
    assert resumed[0].downsample_factor == 2
    assert resumed[0].denoised is not None
    assert view.trace_detection_settings["trace_2.tdms"]["threshold"] == -1.5
    assert view.trace_detection_settings[completed.file] == previous_settings
    assert completed in view.events and completed.rejection_reasons == {"manual"}
    assert old[0] in view.events and old[0].reject
    assert calls == ["trace_1.tdms"] and "trace_3.tdms" not in view.detected_trace_names
    assert view.event_filter_group.isEnabled() and view.manual_filter_group.isEnabled()
    assert not view.mean_kernel_input.isEnabled()  # Full-trace mode survives unlocking.


@pytest.mark.parametrize("invalid", ["extractor", "filters"])
def test_invalid_resume_parameters_leave_run_and_reviews_paused(plotting, monkeypatch, qtbot, invalid):
    view, _, extractor, calls, _ = plotting
    pause_after_first_file(view, extractor, qtbot)
    run = view._plotting_run
    previous = (run.extractor, run.settings, run.limits, run.next_index, run.elapsed)
    events = list(view.events)
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    if invalid == "extractor":
        monkeypatch.setattr(view, "build_extractor", lambda: type(view).build_extractor(view))
        view.edge_sigma_input.setText("0")
    else:
        check, lower, _ = view.filter_fields["duration"]
        check.setChecked(True)
        lower.setText("invalid")
    view.btn_resume_automatic.click()
    assert warnings and run.state == "paused" and not view._plotting_timer.isActive()
    assert (run.extractor, run.settings, run.limits, run.next_index, run.elapsed) == previous
    assert view.events == events and calls == ["trace_1.tdms"]
    assert view.btn_resume_automatic.isEnabled() and view.event_filter_group.isEnabled()
    view.btn_stop_automatic.click()


@pytest.mark.parametrize("stop", [False, True])
def test_filter_actions_work_after_pause_or_stop_and_are_blocked_while_running(plotting, qtbot, stop):
    view, _, extractor, _, dialogs = plotting
    pause_after_first_file(view, extractor, qtbot)
    completed = view.current_event()
    if stop:
        view.btn_stop_automatic.click()
    check, lower, _ = view.filter_fields["duration"]
    check.setChecked(True)
    lower.setText("1000")
    assert view.manual_filter_group.isEnabled()
    view.btn_filter_current_trace.click()
    assert completed.rejection_reasons == {"filter"}
    completed.rejection_reasons.add("manual")
    lower.setText("0")
    view.btn_filter_current_trace.click()
    assert completed.rejection_reasons == {"manual"}
    view.btn_filter_all_events.click()
    assert len(dialogs) == 1 and not any(event.reject for event in view.events)
    if not stop:
        view.btn_resume_automatic.click()
        assert not view.manual_filter_group.isEnabled()
        view.on_filter_current_trace_clicked()
        view.on_filter_all_events_clicked()
        assert len(dialogs) == 1
        qtbot.waitUntil(lambda: view._plotting_run is None)


@pytest.mark.parametrize("before_start", [False, True])
def test_stop_retains_published_results_and_restores_controls(plotting, qtbot, before_start):
    view, old, extractor, calls, _ = plotting
    if before_start:
        view.btn_detect_all_traces.click()
        view.btn_stop_automatic.click()
        qtbot.waitUntil(lambda: view._plotting_run is None)
        assert calls == [] and view.events == old
    else:
        pause_after_first_file(view, extractor, qtbot)
        completed = view.current_event()
        view.btn_stop_automatic.click()
        assert completed in view.events and calls == ["trace_1.tdms"]
    assert view._plotting_run is None and not view._plotting_timer.isActive()
    assert "Stopped" in view.plotting_progress_label.text()
    assert view.btn_select_input.isEnabled() and view.automatic_plotting_check.isEnabled()
    assert view.event_filter_group.isEnabled() and view.manual_filter_group.isEnabled()
    assert all(widget.isEnabled() for row in view.filter_fields.values() for widget in row)
    assert old[0] in view.events and old[1] in view.events


def test_plotting_failure_discards_partial_results_and_continues(plotting, monkeypatch, qtbot):
    view, old, extractor, _, _ = plotting
    process = extractor.process_trace
    def detect(trace, manager):
        process(trace, manager)
        if trace.get_name() == "trace_1.tdms":
            raise RuntimeError("partial file failure")
    extractor.process_trace = detect
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    view.btn_detect_all_traces.click()
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert warnings and "partial file failure" in warnings[0]
    assert not any(event.file == "trace_1.tdms" for event in view.events)
    assert "trace_1.tdms" not in view.detected_trace_names
    assert old[0] in view.events and old[0].reject
    assert {event.file for event in view.events} == {"trace_0.tdms", "trace_2.tdms", "trace_3.tdms"}


def test_stop_requested_during_file_commits_that_file_before_stopping(plotting, qtbot):
    view, old, extractor, calls, _ = plotting
    process = extractor.process_trace
    def detect(trace, manager):
        process(trace, manager)
        view.btn_stop_automatic.click()
    extractor.process_trace = detect
    view.btn_detect_all_traces.click()
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert calls == ["trace_1.tdms"]
    assert {event.file for event in view.events} == {"trace_0.tdms", "trace_1.tdms", "trace_2.tdms"}
    assert old[0] in view.events and old[1] in view.events
