"""Session-only experiment timing from the channel used for detection."""

from types import SimpleNamespace

import numpy as np
import pytest
from nptdms import ChannelObject, TdmsWriter

from tracetamer import tab0_pyqtgraph as tab0
from tracetamer.extractor_utils import utils
from tracetamer.extractor_utils.events import EventManager, EventRules
from tracetamer.extractor_utils.event_detection import EventExtractor
from tracetamer.extractor_utils.traces import Trace, TracesManager, traces_manager_from_filelist
from tracetamer.extractor_utils.utils import get_data, get_experiment_time_offset
from support import make_event, navigation_setup, mock_detection


def write_recording(path, properties, samples=None):
    # Misleading wf_samples ensures selection uses actual data length throughout.
    short = ChannelObject("group", "other", np.ones(8), properties={
        "NI_ExpTimeStamp": np.datetime64("2025-07-07T12:09:47.733"),
        "NI_ExpStartTimeStamp": np.datetime64("2025-07-07T12:09:53.333"),
        "wf_increment": 1e-3, "wf_samples": 9999,
    })
    long = ChannelObject("group", "detected",
                         np.arange(128, dtype=float) if samples is None else samples,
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


def test_lazy_timing_uses_detection_channel_and_survives_unload(tmp_path, app, monkeypatch):
    source = write_recording(tmp_path / "timed.tdms", timing_properties())
    manager = traces_manager_from_filelist([source], lazy=True)
    trace = manager[0]
    assert not trace.is_loaded
    assert trace.experiment_time_offset is None
    np.testing.assert_array_equal(get_data(source), np.arange(128))
    trace.data
    assert trace.experiment_time_offset == pytest.approx(3130.3, abs=2e-9)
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


@pytest.mark.parametrize("lazy", [False, True])
def test_tdms_samples_and_timing_share_one_read(tmp_path, monkeypatch, lazy):
    source = write_recording(tmp_path / "timed.tdms", timing_properties())
    legacy_offset = get_experiment_time_offset(source)
    reads = []
    read = utils.tdms.TdmsFile.read
    def read_spy(path, **kwargs):
        reads.append((path, kwargs))
        return read(path, **kwargs)
    monkeypatch.setattr(utils.tdms.TdmsFile, "read", read_spy)
    monkeypatch.setattr(utils.tdms.TdmsFile, "read_metadata",
                        lambda *a, **k: pytest.fail("Separate metadata read"))
    manager = traces_manager_from_filelist([source] * 222, lazy=lazy)
    assert len(reads) == (0 if lazy else 222)
    trace = manager[137]
    np.testing.assert_array_equal(trace.data, np.arange(128))
    assert trace.experiment_time_offset == pytest.approx(legacy_offset, rel=0, abs=2e-9)
    assert len(reads) == (1 if lazy else 222)
    assert all(options == {"raw_timestamps": True} for _, options in reads)
    trace.unload()
    assert trace.experiment_time_offset == pytest.approx(legacy_offset, rel=0, abs=2e-9)
    np.testing.assert_array_equal(trace.data, np.arange(128))
    assert len(reads) == (2 if lazy else 222)


@pytest.mark.parametrize("mode", ["manual", "automatic", "plotting"])
@pytest.mark.parametrize("export_format,factor", [("Raw", 1), ("Downsampled", 2)])
def test_lazy_timing_detection_clock_changes_and_export(
    tmp_path, app, monkeypatch, qtbot, mode, export_format, factor
):
    view = app.plot0
    navigation_setup(view, [], count=3, detected=())
    samples = np.ones(400)
    samples[101:152] = 0.8
    offsets = [3130.3, 3150.3, None]  # Acquisition gap, then unavailable metadata.
    sources = []
    for i, offset in enumerate(offsets):
        properties = timing_properties() if offset is not None else {}
        if i == 1:
            properties["NI_ExpTimeStamp"] += np.timedelta64(20, "s")
        sources.append(write_recording(tmp_path / f"trace_{i}.tdms", properties, samples))
    # Compare with the legacy metadata calculation, including TDMS timestamp
    # quantisation rather than the nominal decimal values written above.
    offsets = [get_experiment_time_offset(source) for source in sources]
    view.tdms_files = sources
    view.traces_manager = traces_manager_from_filelist(sources, lazy=True)
    view._timing_reference_increment = 1e-6
    view._refresh_file_list()
    view.set_tdms_time_increment(2e-6)
    rules = EventRules(["decimate factor", "dip tolerance", "event padding", "join traces"],
                       [2, 3, 40, False])
    baseline = SimpleNamespace(estimate_baseline=lambda data: np.ones_like(data))
    extractor = EventExtractor(view.traces_manager, rules, baseline)
    monkeypatch.setattr(view, "build_extractor", lambda: extractor)
    monkeypatch.setattr(view, "detection_settings", lambda _: {})
    monkeypatch.setattr(view, "warning", lambda message: pytest.fail(message))
    if mode == "manual":
        for index in (2, 0, 1):  # Non-sequential navigation.
            assert view.detect_trace(index)
    else:
        view.automatic_plotting_check.setChecked(mode == "plotting")
        view.on_detect_all_traces_clicked()
        if mode == "plotting":
            qtbot.waitUntil(lambda: view._plotting_run is None)
    assert len(view.events) == 3  # Unknown timing must not block detection.
    for scale in (2., 4.):
        view.set_tdms_time_increment(scale * 1e-6)
        view.reorder_events()
        view.reorder_events()
        for event, offset in zip(view.events, offsets):
            bounds = view.event_manager.experiment_time_bounds(event)
            if offset is None:
                assert bounds is None
            else:
                start, end = event.raw_file_coords()
                assert bounds == pytest.approx(
                    (scale * (offset + start * 1e-6), scale * (offset + end * 1e-6)),
                    rel=0, abs=2e-9,
                )
    monkeypatch.setattr(view, "_confirm_replace_tab1_data", lambda _: True)
    view.send_format_combo.setCurrentText(export_format)
    expected = [view.event_manager.experiment_time_bounds(event) for event in view.events]
    view.on_send_to_tab1_clicked()
    assert app.plot1.tab0_event_timestamps[:2] == pytest.approx(
        [bounds[0] * factor for bounds in expected[:2]]
    )
    assert app.plot1.tab0_event_timestamps[2] is None


def test_rebuild_preserves_cached_offsets_and_exclusions_without_reads(tmp_path, app, monkeypatch):
    view = app.plot0
    sources = [write_recording(tmp_path / f"trace_{i}.tdms", timing_properties())
               for i in range(3)]
    view.tdms_files = sources[1:]
    view.traces_manager = traces_manager_from_filelist(view.tdms_files, lazy=True)
    view.traces_manager[0].data
    view.traces_manager[0].unload()
    view.traces_manager[0].include = False
    view.event_manager = EventManager()
    event = make_event("Event 1", sources[1])
    view.event_manager.add_event(event)
    view.events = [event]
    view.event_manager.experiment_time_offsets[sources[2]] = 99.
    view._timing_reference_increment = 1e-6
    view.set_tdms_time_increment(4e-6)
    monkeypatch.setattr(view, "navigate_to_trace", lambda _: None)
    monkeypatch.setattr(utils.tdms.TdmsFile, "read",
                        lambda *a, **k: pytest.fail("Unexpected raw read"))
    monkeypatch.setattr(utils.tdms.TdmsFile, "read_metadata",
                        lambda *a, **k: pytest.fail("Unexpected metadata read"))
    view.tdms_files = sources
    view._refresh_file_list()
    # New files are included visually before their manager exists.
    assert not view.file_list.item(0).font().strikeOut()
    assert view.file_list.item(1).font().strikeOut()
    view.rebuild_traces_manager()
    assert not view.traces_manager[1].include
    assert view.traces_manager[0].include
    assert all(not trace.is_loaded for trace in view.traces_manager)
    assert view.traces_manager[1].experiment_time_offset == pytest.approx(3130.3)
    assert view.event_manager.experiment_time_offsets == pytest.approx(
        {sources[1]: 3130.3 * 4, sources[2]: 99. * 4}
    )
    assert view.event_manager.experiment_time_bounds(event)[0] == pytest.approx(12521.20004)


def test_joined_lazy_event_uses_originating_file_timing(tmp_path):
    sources = []
    for i in range(2):
        samples = np.ones(400)
        samples[300 if i == 0 else 0:400 if i == 0 else 100] = 0.8
        properties = timing_properties()
        properties["NI_ExpTimeStamp"] += np.timedelta64(i, "s")
        sources.append(write_recording(tmp_path / f"part_{i}.tdms", properties, samples))
    traces = traces_manager_from_filelist(sources, lazy=True)
    for trace in traces:
        trace.set_time_increment(1e-6)
    rules = EventRules(["decimate factor", "dip tolerance", "event padding", "join traces"],
                       [1, 3, 40, True])
    baseline = SimpleNamespace(estimate_baseline=lambda data: np.ones_like(data))
    manager = EventExtractor(traces, rules, baseline).process_all_traces()
    assert len(manager) == 1
    event = next(iter(manager.events.values()))
    assert event.file == sources[0] and event.continues_into == sources[1]
    start, end = event.raw_file_coords()
    assert manager.experiment_time_bounds(event) == pytest.approx(
        (3130.3 + start * 1e-6, 3130.3 + end * 1e-6)
    )


def test_file_names_are_included_before_manager_exists(app):
    view = app.plot0
    view.tdms_files = ["new.tdms"]
    view._refresh_file_list()
    assert not view.file_list.item(0).font().strikeOut()
    assert view.included_sources() == set()  # Event filtering retains its contract.


def test_neighbour_context_retains_timing_after_releasing_samples(tmp_path, monkeypatch):
    sources = [write_recording(tmp_path / f"trace_{i}.tdms", timing_properties())
               for i in range(3)]
    manager = traces_manager_from_filelist(sources, lazy=True)
    manager[1].data
    before, after = manager.context_for(1, 10)
    np.testing.assert_array_equal(before, np.arange(118, 128))
    np.testing.assert_array_equal(after, np.arange(10))
    assert [trace.is_loaded for trace in manager] == [False, True, False]
    assert all(trace.experiment_time_offset == pytest.approx(3130.3, rel=0, abs=2e-9)
               for trace in manager)
    monkeypatch.setattr(utils.tdms.TdmsFile, "read",
                        lambda *a, **k: pytest.fail("Cached edges must not reload"))
    manager.context_for(1, 10)
