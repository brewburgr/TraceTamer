"""Ordinary migration is additive; fitted coordinates use full-event zero."""
from types import MethodType, SimpleNamespace

import numpy as np
import pandas as pd
import pyqtgraph as pg
import pytest
import tables as tb
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QCheckBox, QComboBox, QDialog, QLineEdit, QWidget

from tracetamer import peaks
from tracetamer.tab3_pyqtgraph import ClassVisualizer
from tracetamer.tab4_singletrace import SingleEventViewer


def ordinary_frame():
    return pd.DataFrame({
        "trace_id": [3, 3, 8], "peak_id": [0, 1, 0],
        "peak_position": [12, 15, 10],
        "left_index": [10.25, 13., 5.5], "right_index": [20.75, 19., 15.5],
        "Dataset": ["cut+filtered", "filter_a", "Raw traces"],
        "modified_tab4": ["Original"] * 3,
    }, index=[7, 2, 9])


def origins():
    return pd.DataFrame({"cut_start": [30, 100], "start": [25, 90]}, index=[3, 8])


def test_migration_preserves_relative_values_order_and_fractional_boundaries():
    frame = ordinary_frame()
    before = frame.copy(deep=True)
    normalized = peaks.normalize_peak_df(frame, origins())
    assert normalized.index.tolist() == [7, 2, 9]
    assert normalized.peak_position_abs.tolist() == [42, 45, 110]
    assert normalized.l_index_abs.tolist() == [40.25, 43., 105.5]
    assert normalized.r_index_abs.tolist() == [50.75, 49., 115.5]
    for relative in peaks.ORDINARY_COORDINATE_COLUMNS:
        np.testing.assert_array_equal(normalized[relative], frame[relative])
    pd.testing.assert_frame_equal(frame, before)
    pd.testing.assert_frame_equal(peaks.normalize_peak_df(normalized, origins()), normalized)


@pytest.mark.parametrize("existing", [0, 5, 999])
def test_existing_absolute_cells_are_never_translated_or_replaced(existing):
    frame = ordinary_frame()
    for absolute in peaks.ORDINARY_COORDINATE_COLUMNS.values():
        frame[absolute] = float(existing)
        frame.loc[2, absolute] = np.nan
    normalized = peaks.normalize_peak_df(frame, origins())
    for absolute in peaks.ORDINARY_COORDINATE_COLUMNS.values():
        assert normalized.loc[7, absolute] == existing
        assert normalized.loc[9, absolute] == existing
    assert normalized.loc[2, "peak_position_abs"] == 45
    assert normalized.loc[2, "l_index_abs"] == 43
    # Changing metadata later must not move any existing absolute cell.
    pd.testing.assert_frame_equal(
        peaks.normalize_peak_df(normalized, origins().assign(cut_start=500)), normalized
    )


def test_absolute_only_rows_do_not_require_relative_values_or_metadata():
    frame = pd.DataFrame({"trace_id": [3], "peak_id": [0],
                          "peak_position_abs": [42], "l_index_abs": [40.25], "r_index_abs": [50.75]})
    normalized = peaks.normalize_peak_df(frame, pd.DataFrame())
    assert normalized.at[0, "peak_position_abs"] == 42
    assert normalized.at[0, "l_index_abs"] == 40.25
    assert not set(peaks.ORDINARY_COORDINATE_COLUMNS).intersection(normalized.columns)


def test_complete_absolute_values_do_not_even_resolve_an_origin(monkeypatch):
    frame = peaks.normalize_peak_df(ordinary_frame(), origins())
    def unexpected_lookup(*args):
        pytest.fail("Existing absolute coordinates must not be translated again")
    monkeypatch.setattr(peaks, "trace_cut_start", unexpected_lookup)
    pd.testing.assert_frame_equal(peaks.normalize_peak_df(frame, origins()), frame)


@pytest.mark.parametrize("metadata,expected", [
    (pd.DataFrame({"start": [25]}, index=[3]), 37),
    (pd.DataFrame({"cut_start": [np.nan], "start": [25]}, index=[3]), 37),
    (pd.DataFrame({"cut_start": [np.inf], "start": [25]}, index=[3]), 37),
    (pd.DataFrame(index=[3]), 12),
])
def test_origin_fallback_matches_legacy_resolver(metadata, expected):
    frame = ordinary_frame().iloc[:1]
    assert peaks.normalize_peak_df(frame, metadata).iloc[0].peak_position_abs == expected


@pytest.mark.parametrize("status", ["bigaussian", "gaussian(fallback)", "bigaussian_width_override",
                                    "bigaussian_full_override", "bigaussian_width&segmentlength_override"])
def test_fitted_rows_are_never_migrated_even_in_mixed_frames(status):
    frame = ordinary_frame()
    frame = peaks.normalize_peak_df(frame)
    frame.loc[2, "edit_status"] = status
    normalized = peaks.normalize_peak_df(frame, origins())
    assert normalized.loc[7, "peak_position_abs"] == 42
    assert normalized.loc[2, list(peaks.ORDINARY_COORDINATE_COLUMNS.values())].isna().all()
    assert normalized.loc[2, "peak_position"] == 15
    fitted = peaks.normalize_peak_df(frame.loc[[2]], origins())
    assert not any(column.endswith("_abs") for column in fitted)


def test_dummy_missing_ids_and_missing_values_do_not_block_other_rows():
    frame = ordinary_frame()
    frame.loc[2, "trace_id"] = -1
    frame.loc[9, "trace_id"] = 1000
    frame.loc[7, "left_index"] = np.nan
    normalized = peaks.normalize_peak_df(frame, origins())
    assert normalized.loc[7, "peak_position_abs"] == 42
    assert pd.isna(normalized.loc[7, "l_index_abs"])
    assert normalized.loc[[2, 9], "peak_position_abs"].isna().all()


def test_hdf_round_trip_preserves_nullable_absolute_positions_and_precision(tmp_path):
    frame = ordinary_frame()
    frame.loc[9, "peak_position"] = np.nan
    frame = peaks.normalize_peak_df(frame, origins())
    path = tmp_path / "coordinates.h5"
    with pd.HDFStore(path, "w") as store:
        store.put("/peak_data/demo", peaks.prepare_peak_df_for_hdf(frame), format="table")
        store.put("/trace_metadata/trace_metadata_table", origins())
    original = path.read_bytes()
    with pd.HDFStore(path, "r") as store:
        assert store["/peak_data/demo"].peak_position_abs.dtype == np.dtype("int64")
        loaded = peaks.normalize_saved_peak_df(store, store["/peak_data/demo"])
        loaded_again = peaks.normalize_saved_peak_df(store, loaded)
    columns = ["trace_id", "peak_id", *peaks.ORDINARY_COORDINATE_COLUMNS,
               *peaks.ORDINARY_COORDINATE_COLUMNS.values(), "Dataset", "edit_status"]
    pd.testing.assert_frame_equal(loaded[columns], frame[columns], check_dtype=False)
    pd.testing.assert_frame_equal(loaded_again, loaded)
    assert loaded.loc[7, "l_index_abs"] == 40.25
    assert pd.isna(loaded.loc[9, "peak_position_abs"])
    assert path.read_bytes() == original


def test_outer_merge_fills_only_missing_cells_of_ordinary_rows():
    old = ordinary_frame().iloc[:1]
    current = peaks.normalize_peak_df(ordinary_frame().iloc[1:], origins()).drop(
        columns=list(peaks.ORDINARY_COORDINATE_COLUMNS)
    )
    merged = pd.concat([current, old], ignore_index=True)
    normalized = peaks.normalize_peak_df(merged, origins())
    assert normalized.peak_position_abs.tolist() == [45, 110, 42]
    assert normalized.loc[:1, list(peaks.ORDINARY_COORDINATE_COLUMNS)].isna().all().all()
    assert normalized.at[2, "peak_position"] == 12
    pd.testing.assert_frame_equal(peaks.normalize_peak_df(normalized, origins()), normalized)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("overwrite", [False, True])
def test_peak_analysis_merge_supports_absolute_only_and_legacy_tables(qtbot, monkeypatch, legacy, overwrite):
    existing = peaks.normalize_peak_df(ordinary_frame().iloc[:1], origins())
    new = peaks.normalize_peak_df(ordinary_frame().iloc[[0, 2]], origins()).drop(
        columns=list(peaks.ORDINARY_COORDINATE_COLUMNS)
    )
    new.loc[7, "peak_position_abs"] = 44
    if not legacy:
        existing = existing.drop(columns=list(peaks.ORDINARY_COORDINATE_COLUMNS))
    dialog = QDialog()
    qtbot.addWidget(dialog)
    dialog.parent = SimpleNamespace(
        peak_df=existing, metadata_df=origins(),
        peak_fit_df=pd.DataFrame(columns=peaks.BIGAUSSIAN_FIT_COLUMNS),
        parent=SimpleNamespace(save_peak_df=lambda **kwargs: True),
    )
    dialog.new_peak_fit_df = pd.DataFrame(columns=peaks.BIGAUSSIAN_FIT_COLUMNS)
    dialog.processed_trace_ids = [3, 8]
    original_exec = peaks.QMessageBox.exec
    def select_merge(box):
        action = "overwrite indices" if overwrite else "keep old indices"
        buttons = [button for button in box.buttons() if button.text().startswith("Merge dataframes")
                   and action in button.text()]
        assert len(buttons) == 1
        QTimer.singleShot(0, buttons[0].click)
        return original_exec(box)
    monkeypatch.setattr(peaks.QMessageBox, "exec", select_merge)
    peaks.PeakAnalysisDialog.prompt_peak_df(dialog, new)
    result = dialog.parent.peak_df
    assert len(result) == 2
    assert result.loc[result.trace_id.eq(3), "peak_position_abs"].iloc[0] == (44 if overwrite else 42)
    if legacy:
        assert set(peaks.ORDINARY_COORDINATE_COLUMNS).issubset(result.columns)
    else:
        assert not set(peaks.ORDINARY_COORDINATE_COLUMNS).intersection(result.columns)


def make_analysis_dialog(qtbot, algorithm, trace, cut_start, custom=False):
    dialog = QDialog()
    qtbot.addWidget(dialog)
    owner = SimpleNamespace(
        metadata_df=pd.DataFrame({"category": [0], "start": [20], "stop": [len(trace)],
                                  "cut_start": [cut_start]}, index=[3]),
        current_category=0,
    )
    owner.parent = SimpleNamespace(sample_rate_khz=500., save_peak_df=lambda **kwargs: True)
    dialog.parent = owner
    dialog.algorithm = algorithm
    dialog.selection_dropdown = QComboBox()
    dialog.selection_dropdown.addItem("Current Category")
    dialog.traces_dropdown = QComboBox()
    dialog.traces_dropdown.addItem("Raw traces", "Raw traces")
    dialog.run_peakwidth_checkbox = QCheckBox()
    dialog.run_peakwidth_checkbox.setChecked(custom)
    dialog.maxpeak_input = QLineEdit("None")
    dialog.maxpeakwidth_input = QLineEdit("None")
    dialog.duplicate_tolerance_input = QLineEdit("0")
    dialog.load_selected_trace_source = lambda *args: {"trace_3": trace}
    dialog.get_algorithm_arguments = lambda: (
        {"height": 0.1, "prominence": 0.05, "width": 2}
        if algorithm == peaks.find_peaks else {"prominence": 0.05, "core_mode": "Full trace"}
    )
    for name in ("run_findpeaks", "check_interpeakdistance", "check_peakwidth", "select_peaks",
                 "bigaussian_args_for_trace"):
        setattr(dialog, name, MethodType(getattr(peaks.PeakAnalysisDialog, name), dialog))
    dialog.build_peak_df = peaks.PeakAnalysisDialog.build_peak_df
    def refine(frame, waveform):
        frame = frame.copy()
        frame["left_index"] = 35.25
        frame["right_index"] = 45.75
        return frame
    dialog.apply_custom_peak_limits = refine
    return dialog


@pytest.mark.parametrize("custom", [False, True])
def test_ordinary_analysis_keeps_crop_and_publishes_coordinates_after_refinement(qtbot, custom):
    x = np.arange(140)
    trace = -0.1 - np.exp(-0.5 * ((x - 10) / 3) ** 2) - 0.5 * np.exp(-0.5 * ((x - 70) / 4) ** 2)
    dialog = make_analysis_dialog(qtbot, peaks.find_peaks, trace, 30, custom)
    peaks.PeakAnalysisDialog.run_analysis(dialog)
    frame = dialog.parent.peak_df
    assert len(frame) == 1
    assert not set(peaks.ORDINARY_COORDINATE_COLUMNS).intersection(frame.columns)
    assert frame.at[0, "peak_position_abs"] == 70
    if custom:
        assert frame.at[0, "l_index_abs"] == 65.25
        assert frame.at[0, "r_index_abs"] == 75.75
    else:
        _, properties = peaks.find_peaks(-trace[30:], height=0.1, prominence=0.05, width=2)
        np.testing.assert_allclose(frame.l_index_abs, properties["left_ips"] + 30)
        np.testing.assert_allclose(frame.r_index_abs, properties["right_ips"] + 30)
    np.testing.assert_array_equal(trace, -0.1 - np.exp(-0.5 * ((x - 10) / 3) ** 2)
                                  - 0.5 * np.exp(-0.5 * ((x - 70) / 4) ** 2))


@pytest.mark.parametrize("cut_start", [30, 9999])
def test_bigaussian_analysis_ignores_metadata_origin(qtbot, cut_start):
    x = np.arange(140)
    trace = -0.2 + 0.0002*x - 0.1*np.exp(-0.5*((x-80)/6)**2)
    dialog = make_analysis_dialog(qtbot, peaks.fit_bigaussian_trace, trace, cut_start)
    peaks.PeakAnalysisDialog.run_analysis(dialog)
    frame, fits, _ = peaks.fit_bigaussian_trace(trace, 3, "Raw traces", prominence=0.05,
                                               core_mode="Full trace", sample_rate_khz=500.)
    pd.testing.assert_frame_equal(dialog.parent.peak_df, frame)
    pd.testing.assert_frame_equal(dialog.parent.peak_fit_df, fits)
    assert not any(column.endswith("_abs") for column in frame)


def test_empty_ordinary_analysis_uses_absolute_schema(qtbot):
    dialog = make_analysis_dialog(qtbot, peaks.find_peaks, np.zeros(140), 30)
    peaks.PeakAnalysisDialog.run_analysis(dialog)
    assert dialog.parent.peak_df.empty
    assert dialog.parent.peak_df.columns.tolist() == peaks.PEAK_COLUMNS


def fitted_data(two_peaks=False):
    x = np.arange(240, dtype=float)
    trace = 0.0002*x - 0.25 - 0.08*np.exp(-0.5*((x-80)/7)**2)
    if two_peaks:
        trace -= 0.06*np.exp(-0.5*((x-160)/8)**2)
    frame, fits, overlay = peaks.fit_bigaussian_trace(
        trace, 3, "Raw traces", peak_positions=[80], core_bounds=(20, 210),
        baseline_override=(0.0002, -0.25), prominence=0.01,
    )
    return trace, frame, fits, overlay


def test_both_fitted_overlays_and_handles_use_full_event_zero(qtbot):
    trace, frame, fits, overlay = fitted_data()
    widget = pg.PlotWidget()
    qtbot.addWidget(widget)
    hide = QCheckBox()
    hide.setChecked(True)
    view = SimpleNamespace(
        trace_idx=3, trace_source="Raw traces", peak_df=frame, peak_fit_df=fits,
        peak_plot_slope=True, bigaussian_working_peaks=frame, bigaussian_working_fit=fits.iloc[0].copy(),
        plot_item=widget.getPlotItem(), bigaussian_peak_areas=[], check_hide=hide,
        _override_mode=lambda: 2, on_bigaussian_handle_clicked=lambda *args: None,
        metadata_df=pd.DataFrame({"cut_start": [9999]}, index=[3]),
    )
    view.add_bigaussian_handles = MethodType(SingleEventViewer.add_bigaussian_handles, view)
    SingleEventViewer.plot_bigaussian_overlay(view)
    curves = {item.name(): item.getData() for item in view.plot_item.listDataItems() if item.name()}
    for name, values in [("Fitted baseline", overlay["baseline"]),
                         ("Bi-Gaussian reconstruction", overlay["reconstructed"])]:
        np.testing.assert_array_equal(curves[name][0], overlay["x"])
        np.testing.assert_allclose(curves[name][1], values)
    apex = next(spot for spot in view.bigaussian_handle_spots if spot["data"]["kind"] == "peak_apex")
    assert apex["pos"][0] == frame.at[0, "fit_center"]
    assert view.manual_baseline_points["start"][0] == 20
    assert view.bigaussian_peak_areas[0][:2] == list(peaks.bigaussian_display_bounds(frame.iloc[0], fits.iloc[0]))
    recorded = []
    axes = SimpleNamespace(fill_between=lambda *args, **kwargs: None,
                           plot=lambda x, y, *args, **kwargs: recorded.append((x, y)))
    ClassVisualizer.color_bigaussian_peaks(view, 3, frame.index, axes)
    np.testing.assert_array_equal(recorded[0][0], overlay["x"])
    np.testing.assert_allclose(recorded[0][1], overlay["baseline"])
    np.testing.assert_allclose(recorded[1][1], overlay["reconstructed"])


@pytest.mark.parametrize("kind,x_value", [("width_left", 60.), ("width_right", 100.),
                                           ("core_start", 40.), ("baseline_start", 40.)])
def test_fitted_width_core_and_baseline_drags_use_full_event_samples(kind, x_value):
    _, frame, fits, _ = fitted_data()
    frame.at[0, "fit_center"] = 80.
    fit = fits.iloc[0].copy()
    view = SimpleNamespace(
        bigaussian_drag={"kind": kind, "handle_index": 0, "peak_index": 0},
        custom_vb=SimpleNamespace(mapSceneToView=lambda _: SimpleNamespace(x=lambda: x_value, y=lambda: -0.21)),
        bigaussian_working_fit=fit, bigaussian_working_peaks=frame,
        parent=SimpleNamespace(sample_rate_khz=1000.), bigaussian_handle_spots=[{}],
        bigaussian_handle_item=SimpleNamespace(setData=lambda **kwargs: None),
        manual_baseline_points={"start": [20., -0.246], "end": [210., -0.208]},
    )
    SingleEventViewer.on_bigaussian_handle_moved(view, None)
    if kind.startswith("width_"):
        column = "fit_sigma_left" if kind == "width_left" else "fit_sigma_right"
        assert frame.at[0, column] == pytest.approx(20./np.sqrt(2.*np.log(2.)))
        assert view.bigaussian_handle_spots[0]["pos"][0] == x_value
    elif kind == "core_start":
        np.testing.assert_allclose(view.manual_baseline_points["start"], [40., -0.242])
    else:
        assert fit.core_start == 40.
        assert fit.baseline_slope == pytest.approx(0.002/170.)
        assert fit.baseline_intercept == pytest.approx(-0.21 - fit.baseline_slope*40.)


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_fitted_add_delete_and_refit_keep_full_event_core_and_intercept(mode):
    trace, frame, fits, _ = fitted_data(two_peaks=True)
    view = SimpleNamespace(
        trace_idx=3, trace_source="Raw traces", trace=trace,
        metadata_df=pd.DataFrame({"cut_start": [9999], "start": [20], "stop": [240]}, index=[3]),
        parent=SimpleNamespace(sample_rate_khz=1000.),
        peak_fit_parameters={"core_mode": "Full trace", "prominence": 0.01},
        bigaussian_working_peaks=frame, bigaussian_working_fit=fits.iloc[0].copy(),
        btn_add_peak=SimpleNamespace(setStyleSheet=lambda *args: None),
        plot_trace=lambda **kwargs: None, _override_mode=lambda: mode,
        warning=lambda message: pytest.fail(message),
    )
    view._fit_bigaussian_seeds = MethodType(SingleEventViewer._fit_bigaussian_seeds, view)
    SingleEventViewer.add_bigaussian_peak_at(view, 160)
    assert len(view.bigaussian_working_peaks) == 2
    np.testing.assert_allclose(view.bigaussian_working_peaks.peak_position, [80, 160], atol=1)
    if mode >= 1:
        assert view.bigaussian_working_fit.core_start == 20
        assert view.bigaussian_working_fit.core_end == 210
    if mode == 2:
        assert view.bigaussian_working_fit.baseline_intercept == pytest.approx(-0.25)
        assert view.bigaussian_working_fit.baseline_slope == pytest.approx(0.0002)
    SingleEventViewer.delete_bigaussian_peak(view, view.bigaussian_working_peaks.index[-1])
    assert view.bigaussian_working_peaks.iloc[0].peak_position == 80
    if mode == 2:
        assert view.bigaussian_working_fit.baseline_intercept == pytest.approx(-0.25)


def test_fitted_schema_marker_round_trips_and_old_fits_are_rejected(app, tmp_path):
    path = tmp_path / "fitted.h5"
    app.create_hdf(custom_path=str(path))
    _, frame, fits, _ = fitted_data()
    app.plot3 = SimpleNamespace(peak_df=frame, peak_fit_df=fits, peak_plot_slope=True)
    app.current_tab = 3
    assert app.save_peak_df(name="fitted")
    parent = QWidget()
    parent.parent = app
    dialog = peaks.LoadPeaksDialog(parent)
    loaded, loaded_fits, _ = dialog._read_df("fitted")
    pd.testing.assert_frame_equal(loaded, frame, check_dtype=False)
    pd.testing.assert_frame_equal(loaded_fits, fits, check_dtype=False)
    with pd.HDFStore(path, "a") as store:
        assert store.get_storer("/peak_data/fitted").attrs.coordinate_system == peaks.PEAK_COORDINATE_SYSTEM
        del store.get_storer("/peak_data/fitted").attrs.coordinate_system
    with pytest.raises(ValueError, match="unsupported coordinate"):
        dialog._read_df("fitted")
    app.hdf_filepath = None


def test_baseline_only_fit_saves_reloads_and_plots_without_absolute_aliases(app, qtbot, tmp_path):
    path = tmp_path / "baseline_only.h5"
    app.create_hdf(custom_path=str(path))
    frame, fits, overlay = peaks.fit_bigaussian_trace(
        np.linspace(-0.25, -0.2, 240), 3, "Raw traces", prominence=1., core_bounds=(20, 210)
    )
    assert frame.empty and set(peaks.BIGAUSSIAN_PEAK_COLUMNS).issubset(frame.columns)
    app.current_tab = 3
    app.plot3 = SimpleNamespace(peak_df=frame, peak_fit_df=fits, peak_plot_slope=True)
    assert app.save_peak_df(name="baseline_only")
    parent = QWidget()
    parent.parent = app
    loaded, loaded_fits, _ = peaks.LoadPeaksDialog(parent)._read_df("baseline_only")
    assert loaded.empty and not any(column.endswith("_abs") for column in loaded)
    widget = pg.PlotWidget()
    qtbot.addWidget(widget)
    hide = QCheckBox()
    view = SimpleNamespace(
        trace_idx=3, trace_source="Raw traces", peak_df=loaded, peak_fit_df=loaded_fits,
        peak_plot_slope=True, bigaussian_working_fit=loaded_fits.iloc[0].copy(),
        bigaussian_working_peaks=loaded, bigaussian_peak_indices=loaded.index,
        bigaussian_peak_areas=[], plot_item=widget.getPlotItem(), check_hide=hide,
        _override_mode=lambda: 2, on_bigaussian_handle_clicked=lambda *args: None,
    )
    view.add_bigaussian_handles = MethodType(SingleEventViewer.add_bigaussian_handles, view)
    SingleEventViewer.plot_bigaussian_overlay(view)
    baseline = next(item for item in view.plot_item.listDataItems() if item.name() == "Fitted baseline")
    np.testing.assert_array_equal(baseline.getData()[0], overlay["x"])
    np.testing.assert_allclose(baseline.getData()[1], overlay["baseline"])
    app.hdf_filepath = None


def test_attribute_labels_and_sorting_use_absolute_ordinary_positions():
    frame = peaks.normalize_peak_df(ordinary_frame(), origins())
    frame.loc[7, "peak_position_abs"] = 48
    view = SimpleNamespace(trace_idx=3, trace_source="Raw traces", peak_df=frame)
    peak = frame.loc[7]
    assert SingleEventViewer._format_peak_attribute("peak_position", peak.peak_position, peak) == "Position: 48"
    assert SingleEventViewer._format_peak_attribute("left_index", peak.left_index, peak) == "Left boundary: 40.25"
    assert SingleEventViewer._format_peak_attribute("width", None, peak) == "Width: 10.5"
    frame.loc[2, "Dataset"] = "Raw traces"
    assert SingleEventViewer._current_peak_rows(view).index.tolist() == [2, 7]


@pytest.mark.parametrize("legacy", [False, True])
def test_adding_first_ordinary_peak_preserves_the_analysis_schema(legacy):
    trace = -np.ones(100)
    trace[42] = -5
    def marker(x):
        return {"pos": (x, -1.), "data": {"peak_id": None, "added": True, "modified": True}}
    view = SimpleNamespace(
        trace_idx=3, trace_source="Raw traces", trace=trace, y=trace,
        peak_df=peaks.normalize_peak_df(pd.DataFrame(
            columns=peaks.LEGACY_PEAK_COLUMNS if legacy else peaks.PEAK_COLUMNS
        )),
        peak_fit_df=pd.DataFrame(), bigaussian_working_fit=None,
        metadata_df=pd.DataFrame({"start": [0], "stop": [100], "cut_start": [30]}, index=[3]),
        data_list=[marker(0), marker(100), marker(40), marker(50)],
        parent=SimpleNamespace(sample_rate_khz=1000., plot3=SimpleNamespace()),
        load_data=lambda: None, plot_trace=lambda **kwargs: None,
        warning=lambda message: pytest.fail(message),
    )
    assert SingleEventViewer.update_df(view)
    assert view.peak_df.at[0, "peak_position_abs"] == 42
    assert view.peak_df.at[0, "l_index_abs"] == 40
    if legacy:
        assert view.peak_df.at[0, "peak_position"] == 12
        assert view.peak_df.at[0, "left_index"] == 10
    else:
        assert not set(peaks.ORDINARY_COORDINATE_COLUMNS).intersection(view.peak_df.columns)


@pytest.mark.parametrize("schema", ["fitted", "mixed_legacy", "mixed_new"])
def test_tab4_fitted_edit_save_reload_preserves_full_event_coordinates(
    app, legacy_hdf_path, tmp_path, monkeypatch, schema
):
    mixed = schema != "fitted"
    path = tmp_path / "edited_fit.h5"
    path.write_bytes(legacy_hdf_path.read_bytes())
    app.hdf_filepath = str(path)
    trace, frame, fits, _ = fitted_data()
    frame["trace_id"], fits["trace_id"] = 0, 0
    with tb.open_file(path, "a") as hdf:
        hdf.remove_node("/trace_data/raw_traces/trace_0")
        hdf.create_array("/trace_data/raw_traces", "trace_0", trace)
    metadata = app.load_metadata_df()
    metadata.loc[0, ["start", "stop", "cut_start", "fulllength"]] = [20, 240, 30, 240]
    if mixed:
        ordinary = peaks.normalize_peak_df(pd.DataFrame({
            "trace_id": [0], "peak_id": [7], "peak_position": [130],
            "left_index": [120.], "right_index": [140.], "Dataset": ["Raw traces"],
            "edit_status": ["scipy.find_peaks"],
        }), metadata)
        if schema == "mixed_new":
            ordinary = ordinary.drop(columns=list(peaks.ORDINARY_COORDINATE_COLUMNS))
        frame = pd.concat([frame, ordinary], ignore_index=True)
    with pd.HDFStore(path, "a") as store:
        store.put("/trace_metadata/trace_metadata_table", metadata, format="table")
    app.plot3 = SimpleNamespace(peak_df=frame, peak_fit_df=fits, metadata_df=metadata,
                                peak_plot_slope=True, current_category=0)
    app.current_tab = 3
    assert app.save_peak_df(name="edited_fit")
    app.current_tab = 4
    app.init_tab4()
    view = app.plot4
    monkeypatch.setattr(view, "warning", lambda message: pytest.fail(message))
    view.override_mode_combo.setCurrentIndex(2)
    handle = next(spot for spot in view.bigaussian_handle_spots if spot["data"]["kind"] == "peak_apex")
    view.bigaussian_drag = handle["data"]
    view.custom_vb = SimpleNamespace(mapSceneToView=lambda _: SimpleNamespace(x=lambda: 80.75, y=lambda: -0.31))
    view.on_bigaussian_handle_moved(None)
    view.bigaussian_drag = None
    if mixed:
        view.data_list[2]["pos"] = (151, trace[151])
        view.data_list[2]["data"]["modified"] = True
    assert app.save_hdf()
    view.load_dfs()
    fitted = view.peak_df.loc[peaks.bigaussian_status_mask(view.peak_df)].iloc[0]
    assert fitted.peak_position == 81
    assert fitted.fit_center == 80.75
    assert view.peak_fit_df.iloc[0].core_start == 20
    assert view.peak_fit_df.iloc[0].baseline_intercept == pytest.approx(-0.25)
    assert not hasattr(view, "offset")
    if mixed:
        ordinary = view.peak_df.loc[~peaks.bigaussian_status_mask(view.peak_df)].iloc[0]
        assert ordinary.l_index_abs == 151
        if schema == "mixed_legacy":
            assert ordinary.left_index == 121
        else:
            assert ordinary[list(peaks.ORDINARY_COORDINATE_COLUMNS)].isna().all()
        assert pd.isna(fitted.peak_position_abs)
    else:
        assert not any(column.endswith("_abs") for column in view.peak_df)
    app.hdf_filepath = None


def test_new_ordinary_schema_survives_recalculation_edit_and_hdf_reload(
    app, qtbot, legacy_hdf_path, tmp_path, monkeypatch
):
    path = tmp_path / "new_ordinary.h5"
    path.write_bytes(legacy_hdf_path.read_bytes())
    app.hdf_filepath = str(path)
    trace = -np.ones(100)
    trace[42] = -5
    with tb.open_file(path, "a") as hdf:
        hdf.remove_node("/trace_data/raw_traces/trace_0")
        hdf.create_array("/trace_data/raw_traces", "trace_0", trace)
    metadata = app.load_metadata_df()
    metadata.loc[0, ["category", "start", "stop", "cut_start", "fulllength"]] = [0, 20, 100, 30, 100]
    with pd.HDFStore(path, "a") as store:
        store.put("/trace_metadata/trace_metadata_table", metadata, format="table")
    owner = QWidget()
    qtbot.addWidget(owner)
    owner.parent, owner.metadata_df = app, metadata
    owner.trace_source, owner.current_category = "Raw traces", 0
    owner.peak_df = peaks.normalize_peak_df(pd.DataFrame({
        "trace_id": [0], "peak_id": [0], "peak_position_abs": [41],
        "l_index_abs": [40.25], "r_index_abs": [50.75], "Dataset": ["Raw traces"],
        "edit_status": ["scipy.find_peaks"],
    }))
    owner.peak_fit_df = pd.DataFrame()
    owner.display_traces = lambda: None
    owner.warning = lambda message: pytest.fail(message)
    app.plot3, app.current_tab = owner, 3
    assert ClassVisualizer.recalculate(owner, metadata=False, peak_values=True)
    assert owner.peak_df.at[0, "peak_position_abs"] == 42
    assert not set(peaks.ORDINARY_COORDINATE_COLUMNS).intersection(owner.peak_df.columns)
    assert "peak_position_updated" not in owner.peak_df
    # Other traces arrive out of order; equal IDs from different sources must
    # retain their relative order when Tab 4 commits the edited trace.
    other_peaks = pd.concat([owner.peak_df] * 4, ignore_index=True)
    other_peaks["trace_id"] = [2, 1, 2, 1]
    other_peaks["peak_id"] = [1, 0, 0, 0]
    other_peaks["Dataset"] = ["Raw traces", "Raw traces", "Raw traces", "denoised"]
    owner.peak_df = pd.concat([other_peaks, owner.peak_df], ignore_index=True)
    assert app.save_peak_df(name="new_ordinary")
    app.current_tab = 4
    app.init_tab4()
    view = app.plot4
    monkeypatch.setattr(view, "warning", lambda message: pytest.fail(message))
    view.data_list[2]["pos"] = (41, trace[41])
    view.data_list[2]["data"]["modified"] = True
    assert app.save_hdf()
    view.load_dfs()
    assert list(zip(view.peak_df.trace_id, view.peak_df.peak_id)) == [
        (0, 0), (1, 0), (1, 0), (2, 0), (2, 1),
    ]
    assert view.peak_df.loc[view.peak_df.trace_id == 1, "Dataset"].tolist() == [
        "Raw traces", "denoised",
    ]
    assert view.peak_df.at[0, "l_index_abs"] == 41
    assert view.peak_df.at[0, "peak_position_abs"] == 42
    assert not set(peaks.ORDINARY_COORDINATE_COLUMNS).intersection(view.peak_df.columns)
    assert SingleEventViewer._current_peak_rows(view).iloc[0].peak_position_abs == 42
    view.check_peak_attributes.setChecked(True)
    labels = [item.textItem.toPlainText() for item in view.plot_item.items if isinstance(item, pg.TextItem)]
    assert any("Position: 42" in label for label in labels)
    with pd.HDFStore(path, "r") as store:
        assert not set(peaks.ORDINARY_COORDINATE_COLUMNS).intersection(store["/peak_data/new_ordinary"].columns)
    app.hdf_filepath = None
