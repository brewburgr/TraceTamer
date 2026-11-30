"""Full-recording filters, baseline modes, and matching previews/exports."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import bessel, butter

from tracetamer import denoise
from tracetamer import tab0_pyqtgraph as tab0
from tracetamer.extractor_utils.baseline import MeanEstimator, RankEstimator
from tracetamer.extractor_utils.event_detection import EventExtractor
from tracetamer.extractor_utils.events import EventRules
from tracetamer.extractor_utils.traces import Trace, TracesManager
from tracetamer.extractor_utils.utils import decimate_no_transient


def recording():
    raw = np.ones(4000)
    raw[800:1000] = 0.5
    raw += np.random.default_rng(3).normal(0, 0.01, raw.size)
    return raw


@pytest.mark.parametrize("method", [None, *denoise.available_filter_methods()])
@pytest.mark.parametrize("filter_after", [False, True])
@pytest.mark.parametrize("slice_points", [False, True])
def test_preprocessing_order_sampling_and_event_grids(method, filter_after, slice_points):
    raw = recording()
    factor = 4
    reduce = lambda samples: samples[::factor] if slice_points else decimate_no_transient(samples, factor)
    filter_ = denoise.TraceDenoiser(method) if method else None
    expected_raw = filter_(raw, 1e-6) if filter_ else raw
    expected = (filter_(reduce(raw), factor * 1e-6) if filter_after and filter_
                else reduce(expected_raw))
    seen = []
    estimator = SimpleNamespace(estimate_baseline=lambda data: seen.append(data.copy()) or np.ones_like(data))
    trace = Trace(raw.copy(), "source.tdms").set_time_increment(1e-6)
    extractor = EventExtractor(TracesManager(), EventRules(
        ["decimate factor", "dip tolerance", "event padding"], [factor, 3, 80],
    ), estimator, denoiser=filter_, filter_after_downsampling=filter_after, slice_points=slice_points)
    events = list(extractor.process_trace(trace).events.values())
    np.testing.assert_allclose(seen[0], expected)
    np.testing.assert_allclose(trace.downsampled, reduce(raw))
    np.testing.assert_array_equal(trace.data, raw)
    assert events
    for event in events:
        start = event.file_idx_start - event.lead_padding_ds
        np.testing.assert_array_equal(event.raw, raw[start * factor:start * factor + len(event.raw)])
        np.testing.assert_allclose(event.ds, reduce(raw)[start:start + len(event.ds)])
        assert event.time_increment_ds == factor * event.time_increment_raw
        if filter_:
            np.testing.assert_allclose(event.denoised_ds, expected[start:start + len(event.ds)])
            np.testing.assert_allclose(event.denoised, expected_raw[start * factor:start * factor + len(event.raw)])


def test_after_downsampling_filters_at_reduced_rate_and_checks_its_nyquist():
    calls = []
    def filter_(samples, increment):
        calls.append((len(samples), increment))
        return np.asarray(samples).copy()
    trace = Trace(recording(), "source").set_time_increment(1e-6)
    estimator = SimpleNamespace(estimate_baseline=lambda data: np.ones_like(data))
    extractor = EventExtractor(TracesManager(), EventRules(["decimate factor"], [10]),
                               estimator, denoiser=filter_, filter_after_downsampling=True)
    extractor.prepare_trace(trace)
    extractor.prepare_trace(trace)
    assert len(calls) == 1 and calls[0] == pytest.approx((400, 10e-6))
    extractor.denoiser = denoise.TraceDenoiser("Butterworth", cutoff_khz=60)
    with pytest.raises(ValueError, match="half the sample rate"):
        extractor.prepare_trace(trace)


@pytest.mark.parametrize("filter_after,slice_points", [(True, False), (False, True), (True, True)])
def test_sampling_options_reach_previews_and_exports(app, monkeypatch, filter_after, slice_points):
    view = app.plot0
    assert not view.slice_points_check.isChecked()
    assert not view.filter_after_downsampling_check.isChecked()
    view.continuous_detection_check.setChecked(False)
    view.filter_new_events_check.setChecked(False)
    view.downsample_input.setText("4")
    view.denoising_cutoff_input.setText("20")
    view.denoising_combo.setCurrentText("Butterworth")
    view.filter_after_downsampling_check.setChecked(filter_after)
    view.slice_points_check.setChecked(slice_points)
    view.tdms_files = ["source.tdms"]
    view.traces_manager = TracesManager()
    trace = Trace(recording(), view.tdms_files[0])
    view.traces_manager.add_trace(trace)
    monkeypatch.setattr(view, "warning", lambda msg: pytest.fail(msg))
    assert view.detect_trace(0)
    assert view.trace_detection_settings[trace.name]["filter after downsampling"] == filter_after
    assert view.trace_detection_settings[trace.name]["slice points"] == slice_points
    samples, timebase = view.trace_view_data(trace, tab0.DENOISED_DOWNSAMPLED)
    assert len(samples) == len(timebase)
    event = view.events[0]
    bounds = event.raw_file_coords()
    # Re-render an old event on its own grid after changing the trace factor.
    view.downsample_input.setText("2")
    view.downsample_input.editingFinished.emit()
    view.event_view_combo.setCurrentText(tab0.DENOISED_DOWNSAMPLED)
    view.event_corrected_check.setChecked(True)
    preview, increment = view.event_view_data(event)
    assert increment == event.time_increment_ds == 4e-6
    assert event.raw_file_coords() == bounds
    view.send_format_combo.setCurrentText(tab0.DENOISED_DOWNSAMPLED)
    monkeypatch.setattr(view, "_confirm_replace_tab1_data", lambda _: True)
    view.on_send_to_tab1_clicked()
    np.testing.assert_allclose(app.plot1.raw_traces_mem[0], preview)
    assert app.plot1.sample_rate_khz == 250.


def test_filters_apply_to_the_full_trace_before_baseline_and_preserve_raw(monkeypatch):
    raw = recording()
    calls = []
    original = denoise.TraceDenoiser.__call__

    def track(filter_, samples, increment):
        calls.append(len(samples))
        return original(filter_, samples, increment)

    monkeypatch.setattr(denoise.TraceDenoiser, "__call__", track)
    for method in [None, *denoise.available_filter_methods()]:
        calls.clear()
        seen = []
        estimator = SimpleNamespace(estimate_baseline=lambda data: seen.append(data.copy()) or np.ones_like(data))
        filter_ = denoise.TraceDenoiser(method) if method else None
        trace = Trace(raw.copy(), "source.tdms").set_time_increment(1e-6)
        extractor = EventExtractor(TracesManager(), EventRules(
            ["decimate factor", "dip tolerance", "event padding"], [4, 3, 80],
        ), estimator, denoiser=filter_)
        events = list(extractor.process_trace(trace).events.values())
        if method in ("Bessel", "Butterworth"):
            designer = bessel if method == "Bessel" else butter
            b, a = designer(5, 50000, btype="low", analog=False, fs=1e6)
            expected = denoise.apply_lowpass(b, a, raw)
        elif method:
            expected = denoise.stationary_wavelet_denoise(raw, level=4)
        else:
            expected = raw
        if method:
            dialog = SimpleNamespace(
                traces=[raw], trace_idx=0, parent=SimpleNamespace(sample_rate_khz=1000.),
                filter_dropdown=SimpleNamespace(currentText=lambda: method),
                order_slider=SimpleNamespace(value=lambda: 5),
                freq_slider=SimpleNamespace(value=lambda: 50),
                wavelet_dropdown=SimpleNamespace(currentText=lambda: "bior1.5"),
                swt_level_slider=SimpleNamespace(value=lambda: 4),
                swt_threshold_dropdown=SimpleNamespace(currentData=lambda: "garrote"),
            )
            denoise.DenoisingDialog.load_data(dialog)
            np.testing.assert_allclose(dialog.trace, expected)
        np.testing.assert_allclose(seen[0], decimate_no_transient(expected, 4))
        np.testing.assert_array_equal(trace.data, raw)
        assert any(start < 900 < end for start, end in (event.raw_file_coords() for event in events))
        extractor.prepare_trace(trace)
        assert calls == ([len(raw), len(raw)] if method else [])
        for event in events:
            ds_start = event.file_idx_start - event.lead_padding_ds
            start = ds_start * 4
            np.testing.assert_array_equal(event.raw, raw[start:start + len(event.raw)])
            if method:
                np.testing.assert_allclose(event.denoised, expected[start:start + len(event.raw)])
                assert not np.shares_memory(event.denoised, trace.denoised)
                assert len(event.denoised_ds) == len(event.ds)


def test_mean_and_percentile_baselines_support_windows_and_whole_trace():
    np.testing.assert_array_equal(MeanEstimator(3).estimate_baseline(np.array([0, 0, 9, 0, 0])),
                                  [0, 3, 3, 3, 0])
    data = np.array([1, 2, 9, 4, 5])
    np.testing.assert_allclose(MeanEstimator(None).estimate_baseline(data), np.full(5, 4.2))
    np.testing.assert_array_equal(RankEstimator(None).estimate_baseline(data), np.full(5, 4.))
    np.testing.assert_allclose(RankEstimator(None, 75).estimate_baseline(data), np.full(5, 5.))


def test_controls_denoised_previews_and_exports_keep_event_coordinates(app, monkeypatch):
    view = app.plot0
    view.continuous_detection_check.setChecked(False)
    view.filter_new_events_check.setChecked(False)
    view.estimator_combo.setCurrentText(tab0.MEAN)
    view.mean_kernel_input.setText("120")
    assert view.build_baseline_estimator().get_settings() == {"kernel_size": 12}
    view.mean_full_trace_check.setChecked(True)
    view.mean_kernel_input.clear()
    assert not view.mean_kernel_input.isEnabled()
    assert view.build_baseline_estimator().get_settings() == {"kernel_size": None}
    view.estimator_combo.setCurrentText(tab0.RANK)
    view.rank_full_trace_check.setChecked(True)
    view.rank_kernel_input.clear()
    assert not view.rank_kernel_input.isEnabled()
    assert view.build_baseline_estimator().get_settings()["kernel_size"] is None

    raw = recording()
    view.tdms_files = ["source.tdms"]
    view.traces_manager = TracesManager()
    trace = Trace(raw.copy(), view.tdms_files[0])
    view.traces_manager.add_trace(trace)
    assert view.denoising_combo.currentText() == "None"
    assert view.denoising_combo.count() == len(denoise.available_filter_methods()) + 1
    view.denoising_combo.setCurrentText("Butterworth")
    assert view.trace_view_combo.currentText() == tab0.DENOISED_DOWNSAMPLED
    assert view.event_view_combo.currentText() == tab0.DENOISED
    assert view.send_format_combo.currentText() == tab0.DENOISED
    for combo in (view.trace_view_combo, view.event_view_combo, view.send_format_combo):
        assert combo.findText(tab0.DENOISED) >= 0
        assert combo.findText(tab0.DENOISED_DOWNSAMPLED) >= 0
    assert view.detect_trace(0)
    assert not any("denois" in key.lower() for key in view.event_rules)
    view.show_event(next(i for i, event in enumerate(view.events)
                         if event.raw_file_coords()[0] < 900 < event.raw_file_coords()[1]))
    event = view.current_event()
    raw_bounds = event.raw_file_coords()
    expected = trace.denoised.copy()
    view.event_corrected_check.setChecked(True)
    monkeypatch.setattr(view, "_confirm_replace_tab1_data", lambda _: True)
    monkeypatch.setattr(view, "warning", lambda msg: pytest.fail(msg))
    for representation, ds in ((tab0.DENOISED, False), (tab0.DENOISED_DOWNSAMPLED, True)):
        view.trace_view_combo.setCurrentText(representation)
        samples, timebase = view.trace_view_data(trace, representation)
        np.testing.assert_allclose(samples, decimate_no_transient(expected, 10) if ds else expected)
        assert len(samples) == len(timebase)
        view.event_view_combo.setCurrentText(representation)
        preview, increment = view.event_view_data(event)
        np.testing.assert_allclose(preview, event.denoised_samples(ds, corrected=True))
        assert increment == (event.time_increment_ds if ds else event.time_increment_raw)
        view.send_format_combo.setCurrentText(representation)
        accepted = view.accepted_events()
        view.on_send_to_tab1_clicked()
        for exported, source in zip(app.plot1.raw_traces_mem, accepted):
            np.testing.assert_allclose(exported, source.denoised_samples(ds, corrected=True))
        assert app.plot1.tab0_event_bounds == [source.limit_indices(ds) for source in accepted]
        assert app.plot1.sample_rate_khz == (100. if ds else 1000.)
        assert app.plot1.numpoints_start_end == (accepted[0].lead_padding_ds if ds else accepted[0].lead_padding_raw)
        app.tab_widget.setCurrentIndex(0)
    for combo in (view.trace_view_combo, view.event_view_combo, view.send_format_combo):
        combo.setCurrentText(tab0.RAW)
    view.denoising_order_input.editingFinished.emit()
    assert all(combo.currentText() == tab0.RAW for combo in
               (view.trace_view_combo, view.event_view_combo, view.send_format_combo))
    view.trace_view_combo.setCurrentText(tab0.DENOISED_DOWNSAMPLED)
    view.downsample_input.setText("4")
    view.downsample_input.editingFinished.emit()
    assert trace.downsample_factor == 4
    view.denoising_combo.setCurrentText("Bessel")
    view.event_view_data(event)
    assert trace.downsample_factor == 4 and event.downsample_factor == 10
    assert not np.allclose(event.denoised, expected[
        (event.file_idx_start - event.lead_padding_ds) * 10:
        (event.file_idx_start - event.lead_padding_ds) * 10 + len(event.raw)
    ])
    assert event.raw_file_coords() == raw_bounds
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    original_events = list(view.events)
    view.denoising_cutoff_input.setText("600")
    assert not view.detect_trace(0, replace_existing=True)
    assert view.events == original_events
    assert len(warnings) == 1 and "half the sample rate" in warnings[0]
    view.denoising_cutoff_input.setText("50")
    view.denoising_combo.setCurrentText("None")
    for combo, expected_mode in ((view.trace_view_combo, tab0.DOWNSAMPLED),
                                 (view.event_view_combo, tab0.RAW),
                                 (view.send_format_combo, tab0.RAW)):
        assert combo.findText(tab0.DENOISED) == -1
        assert combo.currentText() == expected_mode
    np.testing.assert_array_equal(trace.data, raw)
    assert view.event_view_data(event)[0].shape == event.raw.shape


def test_denoised_automatic_detection_skips_excluded_files_and_releases_sources(app, monkeypatch, qtbot):
    view = app.plot0
    # Both phases deliberately scan all included files, rather than resume after the current file.
    view.automatic_append_check.setChecked(False)
    view.continuous_detection_check.setChecked(False)
    view.automatic_plotting_check.setChecked(False)
    view.apply_filtering_check.setChecked(False)
    view.rank_full_trace_check.setChecked(True)
    raw = recording()
    view.tdms_files = ["excluded.tdms", "first.tdms", "second.tdms"]
    view.traces_manager = TracesManager()
    for name in view.tdms_files:
        view.traces_manager.add_trace(Trace(None, name, loader=lambda _: raw.copy()))
    view.traces_manager[0].include = False
    # The three files here hold the same samples rather than consecutive parts
    # of one recording, so joining events between them does not apply.
    view.join_traces_check.setChecked(False)
    view.denoising_combo.setCurrentText("Butterworth")
    monkeypatch.setattr(view, "warning", lambda msg: pytest.fail(msg))
    view.on_detect_all_traces_clicked()
    assert {event.file for event in view.events} == {"first.tdms", "second.tdms"}
    assert view.detected_trace_names == {"first.tdms", "second.tdms"}
    assert all(event.denoised is not None for event in view.events)
    assert not view.traces_manager[2].is_loaded
    view.send_format_combo.setCurrentText(tab0.DENOISED_DOWNSAMPLED)
    monkeypatch.setattr(view, "_confirm_replace_tab1_data", lambda _: True)
    view.on_send_to_tab1_clicked()
    assert len(app.plot1.raw_traces_mem) == len(view.accepted_events())
    assert not view.traces_manager[2].is_loaded
    app.tab_widget.setCurrentIndex(0)
    view.on_clear_events_clicked()
    view.automatic_plotting_check.setChecked(True)
    view.on_detect_all_traces_clicked()
    assert not view.preprocessing_group.isEnabled()
    assert not view.baseline_group.isEnabled()
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert {event.file for event in view.events} == {"first.tdms", "second.tdms"}
    assert view.preprocessing_group.isEnabled() and view.baseline_group.isEnabled()
