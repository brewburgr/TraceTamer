"""Automatic run limits, safe replacement, and preservation of previous reviews."""

from types import SimpleNamespace

import pytest

from tracetamer import tab0_pyqtgraph as tab0
from support import make_event, navigation_setup, mock_detection


@pytest.fixture
def automatic_run(app, monkeypatch):
    view = app.plot0
    old = [make_event(f"Event {i + 1}", f"trace_{i}.tdms") for i in range(4)]
    navigation_setup(view, old, count=4, detected=range(4))
    old[0].reject = True
    old[1].reject = True
    old[3].rejection_reasons.update({"manual", "filter"})
    view.rejected_trace_names = {old[0].file, old[1].file, old[3].file}
    view.trace_detection_settings = {event.file: {"previous": i} for i, event in enumerate(old)}
    view.automatic_append_check.setChecked(True)
    view.show_trace(0)
    check, lower, _ = view.filter_fields["duration"]
    check.setChecked(True)
    lower.setText("1000")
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
    monkeypatch.setattr(view, "warning", lambda message: pytest.fail(message))
    return view, old, calls, dialogs, extractor


@pytest.mark.parametrize("limit,count", [("", 3), ("None", 3), ("0", 1), ("1", 2), ("2", 3)])
def test_append_limits_count_start_as_zero_and_preserve_other_reviews(automatic_run, limit, count):
    view, old, calls, dialogs, _ = automatic_run
    view.stop_after_input.setText(limit)
    view.on_detect_all_traces_clicked()
    replaced = {event.file for event in old[1:1 + count]}
    assert calls == [event.file for event in old[1:1 + count]]
    assert dialogs == []
    assert view.events[0] is old[0] and old[0].rejection_reasons == {"manual"}
    for i, event in enumerate(old):
        if event.file in replaced:
            assert event not in view.events
            assert view.trace_detection_settings[event.file] == {
                "filters": {"duration": {"min": 1000., "max": float("inf")}}
            }
            assert event.file not in view.rejected_trace_names
        else:
            assert event in view.events
            assert view.trace_detection_settings[event.file] == {"previous": i}
    assert old[3].rejection_reasons == {"manual", "filter"}
    assert all(event.rejection_reasons == {"filter"} for event in view.events if event.file in replaced)
    assert view.detected_trace_names == set(view.tdms_files)
    assert len(view.events) == len(view.event_manager) == 4
    assert view.current_event().file == old[1].file


@pytest.mark.parametrize("append", [False, True])
@pytest.mark.parametrize("confirm", [False, True])
def test_replacement_confirmation_precedes_any_changes(automatic_run, monkeypatch, append, confirm):
    view, old, calls, dialogs, _ = automatic_run
    manager = view.event_manager
    view.automatic_append_check.setChecked(append)
    view.stop_after_input.setText("1")
    def answer(*args):
        dialogs.append(args)
        return tab0.QMessageBox.StandardButton.Yes if confirm else tab0.QMessageBox.StandardButton.No
    monkeypatch.setattr(tab0.QMessageBox, "question", answer)
    view.on_detect_all_traces_clicked()
    assert len(dialogs) == (0 if append else 1)
    if not append:
        assert dialogs[0][-1] == tab0.QMessageBox.StandardButton.No
        assert "manual event assignments" in dialogs[0][2]
    if not confirm and not append:
        assert calls == [] and view.events == old and view.event_manager is manager
        assert view.analysis_mode == "manual"
    else:
        assert calls == [event.file for event in (old[1:3] if append else old[:2])]
        assert (old[0] in view.events) == append
        assert (old[3] in view.events) == append
        assert len(view.events) == (4 if append else 2)


def test_events_outside_limited_target_do_not_prompt(automatic_run, monkeypatch):
    view, old, calls, _, _ = automatic_run
    view.events.remove(old[1])
    view.reorder_events()
    view.show_trace(0)
    view.stop_after_input.setText("0")
    monkeypatch.setattr(tab0.QMessageBox, "question", lambda *args: pytest.fail("No target events to replace"))
    view.on_detect_all_traces_clicked()
    assert calls == [old[1].file]
    assert old[0] in view.events and old[3] in view.events


@pytest.mark.parametrize("seconds,file_limit,count", [
    ("", "2", 3), ("None", "2", 3), ("0", "2", 0), ("0.5", "2", 1),
    ("1.5", "2", 2), ("10", "0", 1), ("10", "1", 2),
])
def test_time_and_file_limits_work_together(automatic_run, monkeypatch, seconds, file_limit, count):
    view, old, calls, _, extractor = automatic_run
    clock = [0.]
    process = extractor.process_trace
    def detect(trace, manager):
        process(trace, manager)
        clock[0] += 1.
    extractor.process_trace = detect
    monkeypatch.setattr(tab0.time, "monotonic", lambda: clock[0])
    view.stop_after_time_input.setText(seconds)
    view.stop_after_input.setText(file_limit)
    view.on_detect_all_traces_clicked()
    assert calls == [event.file for event in old[1:1 + count]]
    assert all(event in view.events for event in old[1 + count:])
    assert old[0] in view.events
    if seconds in ("0", "0.5", "1.5"):
        assert "time limit" in view.detection_status_label.text()
    if count == 0:
        assert view.events == old and view.analysis_mode == "manual"


@pytest.mark.parametrize("after", [0, 1])
def test_cancel_preserves_unprocessed_events(automatic_run, monkeypatch, after):
    view, old, calls, _, _ = automatic_run
    progress = SimpleNamespace(
        setWindowTitle=lambda *args: None, setModal=lambda *args: None,
        show=lambda: None, setLabelText=lambda *args: None,
        setValue=lambda *args: None, close=lambda: None,
        wasCanceled=lambda: len(calls) >= after,
    )
    monkeypatch.setattr(tab0, "QProgressDialog", lambda *args: progress)
    view.on_detect_all_traces_clicked()
    assert len(calls) == after and "Cancelled" in view.detection_status_label.text()
    assert all(event in view.events for event in old[1 + after:])
    assert old[0] in view.events
    if after == 0:
        assert view.events == old


def test_successful_empty_trace_clears_only_its_previous_events(automatic_run):
    view, old, _, _, extractor = automatic_run
    extractor.process_trace = lambda trace, manager: None
    view.stop_after_input.setText("0")
    view.on_detect_all_traces_clicked()
    assert view.events == [old[0], old[2], old[3]]
    assert old[1].file in view.detected_trace_names
    assert old[1].file not in view.rejected_trace_names
    assert view.trace_detection_settings[old[1].file] == {
        "filters": {"duration": {"min": 1000., "max": float("inf")}}
    }
    assert view.current_trace_idx == 1 and view.current_event() is None
    assert not view.btn_reject_event.isEnabled()


def test_failed_append_keeps_old_events_and_discards_partial_detection(automatic_run, monkeypatch):
    view, old, _, _, extractor = automatic_run
    process = extractor.process_trace
    def fail(trace, manager):
        process(trace, manager)
        if trace.get_name() == old[1].file:
            raise RuntimeError("partial detection")
    extractor.process_trace = fail
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    view.stop_after_input.setText("1")
    view.on_detect_all_traces_clicked()
    assert warnings and "partial detection" in warnings[0]
    assert old[1] in view.events and old[1].rejection_reasons == {"manual"}
    assert old[2] not in view.events
    assert old[1].file in view.rejected_trace_names
    assert view.trace_detection_settings[old[1].file] == {"previous": 1}
    assert len(view.events) == len(view.event_manager) == 4


@pytest.mark.parametrize("field,value", [
    ("stop_after_input", "-1"), ("stop_after_input", "1.5"), ("stop_after_input", "abc"),
    ("stop_after_time_input", "-1"), ("stop_after_time_input", "nan"),
    ("stop_after_time_input", "inf"), ("stop_after_time_input", "abc"),
])
def test_invalid_limits_leave_analysis_unchanged(automatic_run, monkeypatch, field, value):
    view, old, calls, dialogs, _ = automatic_run
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    getattr(view, field).setText(value)
    view.on_detect_all_traces_clicked()
    assert len(warnings) == 1 and "limit" in warnings[0]
    assert not calls and not dialogs and view.events == old
