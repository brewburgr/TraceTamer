"""Linked compact controls and polarity changes without eager recording loads."""

from types import SimpleNamespace

import numpy as np
import pytest
from nptdms import ChannelObject, TdmsWriter

from tracetamer import tab0_pyqtgraph as tab0
from tracetamer.extractor_utils.traces import Trace, TracesManager
from support import make_event, navigation_setup


@pytest.mark.parametrize("field_name,value", [
    ("quick_threshold_input", "0.3"),
    ("quick_padding_input", "80"),
    ("quick_downsample_input", "4"),
    ("rolling_window_input", "800"),
    ("dip_tolerance_input", "7"),
    ("edge_sigma_input", "2"),
    ("rank_percentile_input", "40"),
    ("morph_smoothing_input", "20"),
    ("mean_kernel_input", "800"),
    ("denoising_cutoff_input", "20"),
    ("denoising_order_input", "3"),
    ("denoising_level_input", "3"),
    ("time_increment_input", "2e-6"),
])
def test_continuous_parameter_edits_redetect_current_trace_once(app, monkeypatch, field_name, value):
    view = app.plot0
    navigation_setup(view, [make_event("old", "trace_1.tdms")], detected=(1,))
    view.continuous_detection_check.setChecked(True)
    calls = []
    monkeypatch.setattr(view, "detect_trace", lambda index, **kw: calls.append((index, kw)))
    field = getattr(view, field_name)
    field.editingFinished.emit()  # Focusing an unchanged field must preserve reviews.
    assert not calls
    field.setText(value)
    assert not calls  # Wait until a complete value is committed.
    field.editingFinished.emit()
    field.editingFinished.emit()  # Enter followed by focus loss.
    assert calls == [(1, {"replace_existing": True, "analysis_mode": "manual"})]


@pytest.mark.parametrize("control,value", [
    ("estimator_combo", tab0.MEAN),
    ("denoising_combo", "Butterworth"),
    ("denoising_threshold_combo", "Soft"),
    ("rank_full_trace_check", True),
    ("join_traces_check", False),
    ("flip_traces_check", True),
    ("filter_after_downsampling_check", True),
    ("slice_points_check", True),
    ("filter_new_events_check", True),
])
def test_continuous_option_changes_redetect_current_trace(app, monkeypatch, control, value):
    view = app.plot0
    navigation_setup(view, [make_event("old", "trace_1.tdms")], detected=(1,))
    view.continuous_detection_check.setChecked(True)
    calls = []
    monkeypatch.setattr(view, "detect_trace", lambda index, **kw: calls.append(index))
    widget = getattr(view, control)
    if isinstance(value, bool):
        widget.setChecked(value)
    else:
        widget.setCurrentText(value)
    assert calls == [1]


def test_continuous_edits_replace_only_current_trace_and_apply_new_filters(app, monkeypatch):
    view = app.plot0
    retained = make_event("reviewed", "trace_1.tdms")
    retained.reject = True
    navigation_setup(view, [retained, make_event("old", "trace_0.tdms")], detected=(0, 1))
    view.show_trace(0)
    raw = np.ones(4000)
    raw[800:1000] = 0.5
    raw[2000:2200] = 0.2
    view.traces_manager[0].data = raw
    view.downsample_input.setText("1")
    view.rank_full_trace_check.setChecked(True)
    view.dip_tolerance_input.setText("3")
    view.event_padding_input.setText("50")
    view.filter_new_events_check.setChecked(True)
    monkeypatch.setattr(view, "warning", lambda message: pytest.fail(message))
    view.on_detect_this_trace_clicked()
    assert len(view.events) == 3
    other_settings = view.trace_detection_settings[retained.file].copy()
    view.continuous_detection_check.setChecked(True)

    view.quick_threshold_input.setText("0.6")
    view.quick_threshold_input.editingFinished.emit()
    assert view.current_trace_idx == 0 and len(view.events) == 2
    current = view.current_event()
    assert current.file == "trace_0.tdms" and not current.reject
    assert view.trace_detection_settings[current.file]["threshold"] == -0.6

    check, lower, _ = view.filter_fields["duration"]
    lower.setText("500")
    check.setChecked(True)
    assert view.current_trace_idx == 0 and len(view.events) == 2
    assert view.current_event() is not current and view.current_event().reject
    lower.setText("100")
    lower.editingFinished.emit()
    assert not view.current_event().reject
    assert retained in view.events and retained.reject
    assert view.trace_detection_settings[retained.file] == other_settings


@pytest.mark.parametrize("blocked", ["off", "running", "paused", "busy", "excluded", "pending", "no_files"])
def test_parameter_edits_do_not_start_detection_when_unavailable(app, monkeypatch, blocked):
    view = app.plot0
    navigation_setup(view, [make_event("old", "trace_0.tdms")])
    view.continuous_detection_check.setChecked(blocked != "off")
    if blocked in ("running", "paused"):
        view._plotting_run = SimpleNamespace(state=blocked)
    elif blocked == "busy":
        view._file_operations = 1
    elif blocked == "excluded":
        view.traces_manager[0].include = False
    elif blocked == "pending":
        view.traces_manager[0].read_block_reason = "Writer still open"
    elif blocked == "no_files":
        view.traces_manager = None
        view.tdms_files = []
    monkeypatch.setattr(view, "detect_trace", lambda *a, **kw: pytest.fail("Unexpected detection"))
    view.quick_threshold_input.setText("0.4")
    view.quick_threshold_input.editingFinished.emit()
    view._plotting_run = None
    view._file_operations = 0


@pytest.mark.parametrize("field_name", ["quick_threshold_input", "quick_downsample_input"])
def test_invalid_continuous_edit_preserves_previous_detection(app, monkeypatch, field_name):
    view = app.plot0
    previous = make_event("reviewed", "trace_0.tdms")
    navigation_setup(view, [previous])
    view.continuous_detection_check.setChecked(True)
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    field = getattr(view, field_name)
    field.setText("invalid")
    field.editingFinished.emit()
    assert len(warnings) == 1 and "Invalid parameter" in warnings[0]
    assert view.events == [previous] and view.current_trace_idx == 0


@pytest.mark.parametrize("compact,extended,value,key", [
    ("quick_downsample_input", "downsample_input", "4", "decimate factor"),
    ("quick_threshold_input", "threshold_input", "0.3", "threshold"),
    ("quick_padding_input", "event_padding_input", "80", "event padding"),
])
def test_compact_entries_and_extended_settings_share_values(app, compact, extended, value, key):
    view = app.plot0
    quick, full = getattr(view, compact), getattr(view, extended)
    quick.setText(value)
    quick.editingFinished.emit()
    assert full.text() == value
    expected = -float(value) if key == "threshold" else int(value)
    assert view.build_rules()[key] == expected
    full.setText("2")
    full.editingFinished.emit()
    assert quick.text() == "2"


@pytest.mark.parametrize("method,field,full_trace", [
    (tab0.RANK, "rank_kernel_input", "rank_full_trace_check"),
    (tab0.MEAN, "mean_kernel_input", "mean_full_trace_check"),
    (tab0.MORPHOLOGICAL, "morph_kernel_input", None),
])
def test_compact_rolling_window_follows_selected_estimator(app, method, field, full_trace):
    view = app.plot0
    view.estimator_combo.setCurrentText(method)
    source = getattr(view, field)
    assert view.rolling_window_input.text() == source.text()
    view.rolling_window_input.setText("800")
    assert source.text() == "800"
    assert view.build_baseline_estimator().get_settings()["kernel_size"] == 80
    source.setText("1200")
    assert view.rolling_window_input.text() == "1200"
    if full_trace:
        check = getattr(view, full_trace)
        check.setChecked(True)
        assert not view.rolling_window_input.isEnabled()
        assert view.build_baseline_estimator().get_settings()["kernel_size"] is None
        check.setChecked(False)
        assert view.rolling_window_input.isEnabled()
    view.estimator_combo.setCurrentText(tab0.RANK if method != tab0.RANK else tab0.MEAN)
    assert view.rolling_window_input.text() == view.baseline_window_input().text()


@pytest.mark.parametrize("kind", ["samples", "loader", "timed_loader"])
def test_trace_prefactor_flips_once_and_invalidates_derived_data(kind):
    raw = np.array([-32768, -40, 20, 100], dtype=np.int16)
    loads = []
    def load(name):
        loads.append(name)
        return raw
    def timed_load(name):
        return load(name), 12.5
    options = ({"loader": load} if kind == "loader" else
               {"data_and_timing_loader": timed_load} if kind == "timed_loader" else {})
    trace = Trace(raw if kind == "samples" else None, "recording", **options).set_time_increment(1e-6)
    trace.set_prefactor(-1)
    assert loads == []
    np.testing.assert_array_equal(trace.data, -raw.astype(float))
    assert raw[0] == -32768  # Never change the loader's source samples.
    trace.downsample(2)
    trace.set_baseline(np.ones(2))
    trace.remove_baseline()
    trace.get_smoothed(1.)
    trace.set_prefactor(1)
    assert trace.downsampled is None and trace.baseline is None
    assert trace.baseline_removed is None and not trace._smoothed_cache
    np.testing.assert_array_equal(trace.data, raw)
    trace.set_prefactor(-1)
    trace.unload()
    np.testing.assert_array_equal(trace.data, -raw.astype(float))
    np.testing.assert_array_equal(trace.data, -raw.astype(float))
    assert len(loads) == (0 if kind == "samples" else 2)
    assert trace.time_increment == 1e-6
    if kind == "timed_loader":
        assert trace.experiment_time_offset == 12.5


def test_flip_updates_loaded_traces_and_future_loads_without_loading_all_files(app):
    view = app.plot0
    view.continuous_detection_check.setChecked(False)
    view.trace_view_combo.setCurrentText(tab0.RAW)
    view.join_traces_check.setChecked(False)
    view.tdms_files = [f"source_{i}.tdms" for i in range(3)]
    view.traces_manager = TracesManager()
    calls = []
    raw = np.arange(200, dtype=float)
    def load(name):
        calls.append(name)
        return raw
    for name in view.tdms_files:
        view.traces_manager.add_trace(Trace(None, name, loader=load))
    view.traces_manager[1].include = False
    view._refresh_file_list()
    view.show_trace(0)
    view.traces_manager.cache_edges(0, 10)
    assert view.traces_manager._context_cache
    view.flip_traces_check.setChecked(True)
    assert view.prefactor == -1
    assert not view.traces_manager._context_cache
    assert calls == [view.tdms_files[0]]
    np.testing.assert_array_equal(view.current_trace().data, -raw)
    view.show_trace(2)
    np.testing.assert_array_equal(view.current_trace().data, -raw)
    view.show_trace(0)
    np.testing.assert_array_equal(view.current_trace().data, -raw)
    assert calls == [view.tdms_files[i] for i in (0, 2, 0)]
    view.flip_traces_check.setChecked(False)
    assert view.prefactor == 1 and not view.traces_manager[1].include
    np.testing.assert_array_equal(view.current_trace().data, raw)


def test_flip_selected_before_import_applies_to_real_tdms_and_rebuilds(app, tmp_path):
    view = app.plot0
    source = tmp_path / "negative_voltage.tdms"
    raw = -np.ones(400)
    raw[150:200] = -.5
    with TdmsWriter(source) as writer:
        writer.write_segment([ChannelObject("group", "current", raw,
                                            properties={"wf_increment": 1e-6})])
    view.continuous_detection_check.setChecked(False)
    view.trace_view_combo.setCurrentText(tab0.RAW)
    view.flip_traces_check.setChecked(True)
    view.tdms_files = [str(source)]
    view.rebuild_traces_manager()
    np.testing.assert_array_equal(view.current_trace().data, -raw)
    assert view.current_trace().prefactor == view.prefactor == -1
    view.rebuild_traces_manager()
    np.testing.assert_array_equal(view.current_trace().data, -raw)
    view.flip_traces_check.setChecked(False)
    np.testing.assert_array_equal(view.current_trace().data, raw)
