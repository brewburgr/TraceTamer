"""Rejected preprocessing rows retain metadata and raw-event review access."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tables as tb
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QLineEdit, QWidget
import pyqtgraph as pg

from tracetamer import misc, peaks
from tracetamer.tab4_singletrace import SingleEventViewer


METRICS = ["Event duration (us)", "Mean event current (nA)",
           "Peak current value (nA)", "Event charge deficit (fC)"]


@pytest.mark.parametrize("previous,expected", [
    (None, (0, 4)), ((1, 3), (1, 3)), ((5, 7), (0, 4)),
])
def test_problem_events_get_fallback_metrics_without_processed_rows(app, previous, expected):
    view = app.plot1
    trace = np.array([-1., -4., -2., -3.])
    view.raw_traces_mem = [trace]
    view.numfiles = 1
    view.threshold = 8
    view.sample_rate_khz = 500.
    view.numpoints_start_end = 10
    view.processing_method = "Duration length"
    view.tab0_event_bounds = [previous] if previous else None
    assert view.filter_cut_normalize_stretch()
    row = view.metadata_df.loc[0]
    assert row["category"] == 12
    assert (row["start"], row["stop"]) == expected
    expected_values = misc.event_metadata(trace, 500., *expected)
    for column in METRICS + ["fulllength", "cut_start"]:
        assert row[column] == expected_values.get(column, expected[0])
    assert np.isnan(view.filtered_mem).all() and np.isnan(view.stretch_mem).all()


def test_length_filtered_event_has_metrics_but_no_processed_row(app):
    view = app.plot1
    view.raw_traces_mem = [np.arange(12, dtype=float) * -.1]
    view.numfiles = 1
    view.threshold = 8
    view.numpoints_start_end = 2
    view.processing_method = "Duration length"
    assert view.filter_cut_normalize_stretch()
    row = view.metadata_df.loc[0]
    assert row["category"] == 11
    assert (row["start"], row["stop"]) == (2, 10)
    assert np.isfinite(row[METRICS].to_numpy(dtype=float)).all()
    assert np.isnan(view.filtered_mem).all() and np.isnan(view.stretch_mem).all()


@pytest.fixture
def review_file(app, legacy_hdf_path, tmp_path):
    path = tmp_path / "review.h5"
    path.write_bytes(legacy_hdf_path.read_bytes())
    with pd.HDFStore(path, "a") as store:
        key = "/trace_metadata/trace_metadata_table"
        metadata = store[key]
        metadata.loc[[0, 1], METRICS + ["start", "stop", "cut_start", "fulllength"]] = np.nan
        metadata.loc[[0, 1, 2], "category"] = [12, 11, 0]
        store.put(key, metadata, format="table", data_columns=True)
    with tb.open_file(path, "a") as hdf:
        processed = hdf.root.trace_data.processed_traces
        # Exercise the old dataset names as well as the current ones.
        hdf.create_array(processed, "length_filtered_traces", processed.filtered_traces[:])
        hdf.create_array(processed, "stretched_length_filtered_traces", processed.stretched_traces[:])
        for node in processed._f_list_nodes():
            for index in (0, 1, 2):
                node[index] = np.nan
        categories = hdf.root.program_attributes.active_categories
        if "cat_12" not in categories:
            category = hdf.create_group(categories, "cat_12")
            category._v_attrs.display_name = "12: Pre-processing problems"
            category._v_attrs.active = False
    app.hdf_filepath = str(path)
    yield path
    app.hdf_filepath = None


def test_legacy_missing_metrics_are_repaired_in_memory_without_rebuilding_arrays(app, review_file):
    with tb.open_file(review_file, "a") as hdf:
        hdf.root.program_attributes._v_attrs.sample_rate_khz = 250.
    app.plot1.sample_rate_khz = 500.  # Read the file's rate, not a stale GUI rate.
    before = review_file.read_bytes()
    metadata = app.load_metadata_df()
    assert metadata.loc[[0, 1], "category"].tolist() == [12, 11]
    assert np.isfinite(metadata.loc[[0, 1], METRICS].to_numpy()).all()
    for index in (0, 1):
        raw = app.load_raw_traces(mode="single", ids=[index])
        assert metadata.at[index, "start"] == 0
        assert metadata.at[index, "stop"] == metadata.at[index, "fulllength"] == len(raw)
        assert metadata.at[index, "Event duration (us)"] == 4 * len(raw)
        assert metadata.at[index, "Mean event current (nA)"] == pytest.approx(raw.mean())
    assert review_file.read_bytes() == before
    with tb.open_file(review_file) as hdf:
        assert np.isnan(hdf.root.trace_data.processed_traces.length_filtered_traces[:3]).all()


@pytest.mark.parametrize("category,index", [(12, 0), (11, 1)])
def test_tab4_reviews_and_edits_filtered_categories_with_full_length_stop(
    app, review_file, monkeypatch, category, index,
):
    app.init_tab3()
    app.plot3.current_category = category
    app.plot3.peak_df_name = "peak_compat_current"
    warnings = []
    monkeypatch.setattr(SingleEventViewer, "warning", lambda self, message: warnings.append(message))
    app.init_tab4(trace_idx=index, init_combo=2)
    view = app.plot4
    assert index in view.trace_indices
    assert view.trace_idx == index
    assert view.metadata_df.at[index, "category"] == category
    assert view.data_list[1]["pos"][0] == len(view.trace)
    view.start_dragging(1)
    assert view.drag_line.value() == len(view.trace)
    view.stop_dragging()
    assert view.update_df(metadata_only=True)
    row = view.metadata_df.loc[index]
    assert row["stop"] == len(view.trace)
    assert row["Mean event current (nA)"] == pytest.approx(view.trace.mean())
    assert row["Event duration (us)"] == misc.samples_to_us(len(view.trace), app.sample_rate_khz)
    assert not warnings
    assert view.prepare_save()
    app.current_tab = 4
    assert app.save_hdf(include_peaks=False)
    assert app.load_metadata_df().at[index, "stop"] == len(view.trace)
    with tb.open_file(review_file) as hdf:
        assert np.isnan(hdf.root.trace_data.processed_traces.length_filtered_traces[index]).all()


def test_single_sample_event_keeps_its_exclusive_stop():
    view = SimpleNamespace(
        trace_idx=0, trace_source="Raw traces", load_trace=lambda _: np.array([-.4]),
        metadata_df=pd.DataFrame({"start": [np.nan], "stop": [np.nan], "cut_start": [np.nan]}),
        peak_df=peaks.normalize_peak_df(pd.DataFrame(columns=peaks.PEAK_COLUMNS)),
        peak_fit_df=pd.DataFrame(), default_colors=["green", "red", "blue", "yellow"],
    )
    SingleEventViewer.load_data(view)
    assert [marker["pos"] for marker in view.data_list] == [(0, -.4), (1, -.4)]
    assert view.metadata_df.at[0, "stop"] == 1


def test_short_event_limit_recalculation_uses_full_length_fallback(qtbot):
    view = QWidget()
    qtbot.addWidget(view)
    trace = np.array([-.4])
    view.parent = SimpleNamespace(sample_rate_khz=500., load_raw_traces=lambda **_: {"trace_0": trace})
    view.trace_idx, view.trace_indices, view.trace_source = 0, [0], "Raw traces"
    view.metadata_df = pd.DataFrame({"category": [12], "start": [0], "stop": [1], "cut_start": [0]})
    view.y = trace
    view.data_list = [{"pos": (0, -.4)}, {"pos": (1, -.4)}]
    view.plot_item = pg.PlotItem()
    view.update_marker_positions = lambda *args, **kwargs: None
    view.warning = lambda message: pytest.fail(message)
    for field, text in [("start_x", "275"), ("start_y", "-0.005"), ("start_xmin", "None"),
                        ("stop_x", "0"), ("stop_y", "-0.12")]:
        setattr(view, field, QLineEdit(text))
    assert SingleEventViewer._apply_recalc(view, trial_only=True)
    assert view.data_list[1]["pos"] == (1, -.4)
    assert SingleEventViewer._apply_recalc(view, current_only=True)
    assert view.metadata_df.at[0, "category"] == 12
    assert view.metadata_df.at[0, "stop"] == 1
    assert view.metadata_df.at[0, "Mean event current (nA)"] == -.4
    assert view.metadata_df.at[0, "Event charge deficit (fC)"] == .8


@pytest.mark.parametrize("selection", [[0], [0, 1], [0, 3], [3, 2]])
def test_selected_trace_heading_warns_for_any_missing_row_even_beyond_display_cap(
    app, review_file, selection,
):
    app.init_tab2()
    panel = app.plot2
    app.selected = selection
    panel.max_traces_box.setText("1")
    panel.update_trace()
    title = panel.trace_view_item.titleLabel.text
    assert "color: red" in title
    assert "one or more of the selected events are not in" in title
    assert "the 2D array used here for plotting" in title
    label = panel.trace_view_item.titleLabel
    assert label.maximumHeight() >= label.itemRect().height()
    assert len(panel.trace_view_item.listDataItems()) == (1 if 3 in selection else 0)
    app.selected = [3]
    panel.update_trace()
    assert "color: red" not in panel.trace_view_item.titleLabel.text


def test_checked_problem_categories_are_visible_and_click_and_lasso_show_warning(app, review_file):
    app.init_tab2()
    panel = app.plot2
    for category, checkbox in panel.checkboxes:
        if category in (11, 12):
            checkbox.setChecked(True)
    panel.update_scatterface()
    visible = {int(point.data()) for scatter in panel.scatterplots for point in scatter.points()}
    assert {0, 1} <= visible
    # Use distinct finite metadata coordinates for deterministic click/drag selection.
    panel.dataset_lowdim1 = np.arange(len(panel.metadata_df), dtype=float)
    panel.dataset_lowdim2 = panel.dataset_lowdim1.copy()
    panel.handle_point_selection(QPointF(0, 0))
    assert app.selected == [0]
    assert "color: red" in panel.trace_view_item.titleLabel.text
    panel.onselect([(-.5, -.5), (1.5, -.5), (1.5, 1.5), (-.5, 1.5)])
    assert set(app.selected) == {0, 1}
    assert "color: red" in panel.trace_view_item.titleLabel.text
