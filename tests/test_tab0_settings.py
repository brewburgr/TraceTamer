"""Linked compact controls and polarity changes without eager recording loads."""

import numpy as np
import pytest
from nptdms import ChannelObject, TdmsWriter

from tracetamer import tab0_pyqtgraph as tab0
from tracetamer.extractor_utils.traces import Trace, TracesManager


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
