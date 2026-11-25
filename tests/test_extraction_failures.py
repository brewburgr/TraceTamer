"""Failure-path regressions: invalid inputs must not corrupt reviewed events."""

import numpy as np
import pytest
from tracetamer import tab0_pyqtgraph as tab0

from tracetamer.extractor_utils.events import EventManager
from tracetamer.extractor_utils.traces import Trace
from support import make_event, navigation_setup, mock_detection


@pytest.mark.parametrize("value", ["nan", "inf", "0", "-1", "not a number"])
def test_invalid_time_increment_is_rejected(app, monkeypatch, value):
    warnings = []
    monkeypatch.setattr(app.plot0, "warning", warnings.append)
    app.plot0.time_increment_input.setText(value)
    assert app.plot0.read_time_increment() is None
    assert warnings


@pytest.mark.parametrize("value", ["nan", "inf", "0", "-1", "not a number"])
def test_invalid_edge_noise_sigma_does_not_change_detected_events(app, monkeypatch, value):
    view = app.plot0
    navigation_setup(view, [make_event("Event 1", "trace_0.tdms")])
    old = list(view.events)
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    view.edge_sigma_input.setText(value)
    view.on_detect_this_trace_clicked()
    assert len(warnings) == 1 and view.events == old


@pytest.mark.parametrize("bounds", [(0, 7), (96, 100), (0, 100)])
def test_raw_padding_at_trace_edges_keeps_limits_and_duration(bounds):
    trace = Trace(-np.ones(101), "edge.tdms").set_time_increment(1e-6)
    trace.downsample(3)
    trace.set_baseline(np.zeros(len(trace.downsampled)))
    event = trace.extract_event("Event 1", bounds[0] // 3, bounds[1] // 3,
                                padding=20, raw_bounds=bounds)
    start, stop = event.limit_indices(downsampled=False)
    assert 0 <= start < stop <= len(event.raw)
    assert event.raw_file_coords() == bounds
    assert event.filter_values()["duration"] == pytest.approx(bounds[1] - bounds[0] + 1)


def test_filter_failure_is_atomic_even_when_overriding_manual_assignments():
    events = [make_event(f"Event {i}", "trace.tdms", amplitude=3 if i == 0 else 1)
              for i in range(2)]
    events[0].reject = True
    manager = EventManager()
    for event in events:
        manager.add_event(event)
    before = [event.rejection_reasons.copy() for event in events]
    with pytest.raises(KeyError):
        manager.apply_filters({"peak_current": (0, 2), "unknown": (0, 1)}, override_manual=True)
    assert [event.rejection_reasons for event in events] == before
    assert list(manager.events.values()) == events


@pytest.mark.parametrize("key", ["duration", "charge"])
def test_missing_timing_fails_enabled_physical_filters(key):
    event = make_event("Event 1", "trace.tdms", increment=None)
    event.ds = None  # Raw-only legacy events need no downsampled timing ratio.
    manager = EventManager()
    manager.add_event(event)
    manager.apply_filters({key: (0, float("inf"))})
    assert event.rejection_reasons == {"filter"}


def test_pruning_invalid_traces_keeps_provenance_and_incoming_bounds_aligned(app):
    view = app.plot1
    view.raw_traces_mem = [np.zeros(20), np.ones((2, 5)), np.zeros(30), np.array([])]
    view.rawfilelengths = [20, 2, 30, 0]
    view.trace_sources = ["first", "invalid", "third", "empty"]
    view.tab0_event_bounds = [(2, 18), (0, 1), (3, 27), (0, 0)]
    view.on_traces_loaded()
    assert view.numfiles == 2 and view.rawfilelengths == [20, 30]
    assert view.trace_sources == ["first", "third"]
    assert view.tab0_event_bounds == [(2, 18), (3, 27)]


def test_partial_automatic_failure_is_discarded_and_can_be_retried(app, monkeypatch):
    view = app.plot0
    navigation_setup(view, [make_event("Old event", "trace_0.tdms")])
    extractor = mock_detection(monkeypatch, view)
    original_process = extractor.process_trace
    def fail_one(trace, manager):
        original_process(trace, manager)
        if trace.get_name() == "trace_1.tdms":
            raise RuntimeError("partway through trace")
    extractor.process_trace = fail_one
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    monkeypatch.setattr(tab0.QMessageBox, "question", lambda *args: tab0.QMessageBox.StandardButton.Yes)
    view.on_detect_all_traces_clicked()
    assert warnings and "partway through trace" in warnings[0]
    assert {event.file for event in view.events} == {"trace_0.tdms", "trace_2.tdms"}
    assert "trace_1.tdms" not in view.detected_trace_names
    assert len({event.name for event in view.events}) == 2
    extractor.process_trace = original_process
    view.continuous_detection_check.setChecked(True)
    view.on_next_trace_clicked()
    assert view.current_event().file == "trace_1.tdms"
    assert len(view.events) == 3


@pytest.mark.parametrize("navigation", ["trace", "event"])
def test_navigation_failure_does_not_overwrite_reviewed_events(app, monkeypatch, navigation):
    held = make_event("Event 1", "trace_0.tdms")
    held.reject = True
    view = app.plot0
    navigation_setup(view, [held])
    extractor = mock_detection(monkeypatch, view)
    def fail(trace, manager):
        manager.add_event(make_event("Partial", trace.get_name()))
        raise RuntimeError("navigation detection failed")
    extractor.process_trace = fail
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    view.continuous_detection_check.setChecked(True)
    getattr(view, f"on_next_{navigation}_clicked")()
    assert warnings and view.current_event() is held and held.reject
    assert view.events == [held] and "trace_1.tdms" not in view.detected_trace_names
