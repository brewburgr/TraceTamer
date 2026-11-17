"""Small deterministic event factories shared by extraction regressions."""

from types import SimpleNamespace

import numpy as np

from tracetamer.extractor_utils.events import Event, EventManager
from tracetamer.extractor_utils.traces import Trace, TracesManager


def make_event(name, source, start=10, length=20, amplitude=1, increment=1e-6):
    samples = -amplitude * np.ones(length)
    return Event(name, source, (start, start + length - 1), samples,
                 ds=samples.copy(), bsln_removed=samples.copy(),
                 time_increment=increment, ds_time=increment)


def padded_event(name="Event 1", source="trace_0.tdms", factor=1):
    raw = np.array([9., 11., 8., 6., 7., 5., 9., 11.])
    return Event(name, source, (10, 10 + 4 // factor - 1), raw,
                 ds=raw[::factor].copy(), time_increment=1e-6,
                 ds_time=factor * 1e-6, lead_padding_raw=2,
                 lead_padding_ds=2 // factor)


def navigation_setup(view, events, count=3, detected=(0,)):
    # Synthetic short traces should only detect through an explicit stub.
    view.continuous_detection_check.setChecked(False)
    view.filter_new_events_check.setChecked(False)
    view.automatic_append_check.setChecked(False)
    view.stop_after_input.clear()
    view.stop_after_time_input.clear()
    for check, lower, upper in view.filter_fields.values():
        check.setChecked(False)
        lower.clear()
        upper.clear()
    view.tdms_files = [f"trace_{index}.tdms" for index in range(count)]
    view.traces_manager = TracesManager()
    for source in view.tdms_files:
        view.traces_manager.add_trace(Trace(-np.ones(200), source))
    view.trace_view_combo.setCurrentText("Raw")
    view.show_baseline_check.setChecked(False)
    manager = EventManager()
    for event in events:
        manager.add_event(event)
    view.set_events(manager, detected_traces=detected, rules={})
    view._set_trace_controls_enabled(True)
    if events:
        view.show_event(len(events) - 1)
    else:
        view.show_trace(0)


def mock_detection(monkeypatch, view, empty=()):
    def process(trace, manager):
        if trace.get_name() not in empty:
            manager.add_event(make_event(f"Event {len(manager) + 1}", trace.get_name()))
    extractor = SimpleNamespace(reset_report=lambda: None, process_trace=process,
                                skipped_traces=[], rejected_kickouts=0)
    monkeypatch.setattr(view, "build_extractor", lambda: extractor)
    monkeypatch.setattr(view, "detection_settings", lambda _: {})
    return extractor
