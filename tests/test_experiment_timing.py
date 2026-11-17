"""Session-only experiment timing from the channel used for detection."""

from types import SimpleNamespace

import numpy as np
import pytest
from nptdms import ChannelObject, TdmsWriter

from tracetamer.extractor_utils.events import EventManager, EventRules
from tracetamer.extractor_utils.event_detection import EventExtractor
from tracetamer.extractor_utils.traces import Trace, TracesManager, traces_manager_from_filelist
from tracetamer.extractor_utils.utils import get_data, get_experiment_time_offset
from support import make_event, navigation_setup, mock_detection


def write_recording(path, properties):
    # Misleading wf_samples ensures selection uses actual data length throughout.
    short = ChannelObject("group", "other", np.ones(8), properties={
        "NI_ExpTimeStamp": np.datetime64("2025-07-07T12:09:47.733"),
        "NI_ExpStartTimeStamp": np.datetime64("2025-07-07T12:09:53.333"),
        "wf_increment": 1e-3, "wf_samples": 9999,
    })
    long = ChannelObject("group", "detected", np.arange(128, dtype=float),
                         properties=properties)
    with TdmsWriter(path) as writer:
        writer.write_segment([short, long])
    return str(path)


def timing_properties():
    return {
        "NI_ExpTimeStamp": np.datetime64("2025-07-07T13:02:03.633000"),
        "NI_ExpStartTimeStamp": np.datetime64("2025-07-07T12:09:53.333000000"),
        "wf_increment": 1e-6, "wf_samples": 1,
        # NI_ExpTimeStamp already anchors the first sample; don't add this again.
        "wf_start_offset": 42.,
    }


def test_metadata_scan_uses_detection_channel_without_loading_samples(tmp_path, app, monkeypatch):
    source = write_recording(tmp_path / "timed.tdms", timing_properties())
    manager = traces_manager_from_filelist([source], lazy=True)
    trace = manager[0]
    assert not trace.is_loaded
    assert trace.experiment_time_offset == pytest.approx(3130.3, abs=2e-9)
    np.testing.assert_array_equal(get_data(source), np.arange(128))
    trace.data
    trace.unload()
    assert not trace.is_loaded
    assert trace.experiment_time_offset == pytest.approx(3130.3, abs=2e-9)
    view = app.plot0
    view.tdms_files = [source]
    view.traces_manager = manager
    monkeypatch.setattr(view, "warning", lambda message: pytest.fail(message))
    view.on_get_increment_clicked()
    assert float(view.time_increment_input.text()) == 1e-6


@pytest.mark.parametrize("properties", [
    {},
    {"NI_ExpTimeStamp": np.datetime64("2025-07-07")},
    {"NI_ExpTimeStamp": "invalid", "NI_ExpStartTimeStamp": "invalid"},
])
def test_missing_or_invalid_selected_channel_timing_does_not_use_other_channel(tmp_path, properties):
    source = write_recording(tmp_path / "untimed.tdms", properties)
    assert get_experiment_time_offset(source) is None
    trace = traces_manager_from_filelist([source], lazy=True)[0]
    assert trace.experiment_time_offset is None
    assert len(trace.data) == 128


def test_detector_transfers_timing_and_preserves_raw_limits_and_padding():
    samples = np.ones(400)
    samples[101:152] = 0.8
    trace = Trace(samples, "source.tdms", experiment_time_offset=3130.3)
    trace.set_time_increment(1e-6)
    rules = EventRules(["decimate factor", "dip tolerance", "event padding"],
                       [10, 3, 40])
    baseline = SimpleNamespace(estimate_baseline=lambda data: np.ones_like(data))
    manager = EventExtractor(TracesManager(), rules, baseline).process_trace(trace)
    event = next(iter(manager.events.values()))
    start, end = event.raw_file_coords()
    assert event.lead_padding_raw > 0
    assert manager.experiment_time_bounds(event) == pytest.approx(
        (3130.3 + start * 1e-6, 3130.3 + end * 1e-6), abs=1e-9
    )
    event.reject = True
    assert manager.experiment_time_bounds(event) is not None


def test_unknown_timing_returns_none_and_raw_only_events_are_supported():
    manager = EventManager()
    event = make_event("Event 1", "source", start=11)
    assert manager.experiment_time_bounds(event) is None
    manager.experiment_time_offsets[event.file] = 2.
    event.ds = None
    assert manager.experiment_time_bounds(event) == pytest.approx((2.000011, 2.000030))
    event.time_increment_raw = None
    assert manager.experiment_time_bounds(event) is None


@pytest.mark.parametrize("mode", ["manual", "automatic", "plotting"])
def test_timing_survives_detection_sorting_and_review(app, monkeypatch, qtbot, mode):
    view = app.plot0
    navigation_setup(view, [], count=2, detected=())
    view.traces_manager[0].experiment_time_offset = 10.
    view.traces_manager[1].experiment_time_offset = 20.
    mock_detection(monkeypatch, view)
    monkeypatch.setattr(view, "warning", lambda message: pytest.fail(message))
    if mode == "manual":
        assert view.detect_trace(0)
        assert view.detect_trace(1)
    else:
        view.automatic_plotting_check.setChecked(mode == "plotting")
        view.on_detect_all_traces_clicked()
        if mode == "plotting":
            qtbot.waitUntil(lambda: view._plotting_run is None)
    assert len(view.events) == 2
    assert view.event_manager.experiment_time_offsets == {
        "trace_0.tdms": 10., "trace_1.tdms": 20.,
    }
    for event, offset in zip(view.events, (10., 20.)):
        assert view.event_manager.experiment_time_bounds(event) == pytest.approx(
            (offset + 10e-6, offset + 29e-6)
        )
    view.show_event(0)
    view.on_reject_event_clicked()
    view.reorder_events()
    assert view.event_manager.experiment_time_bounds(view.events[0]) == pytest.approx(
        (10.000010, 10.000029)
    )
