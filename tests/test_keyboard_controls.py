"""Selection clearing must agree with the displayed state and preserve view fitting."""

import numpy as np
import pandas as pd
import pyqtgraph as pg
import pytest
from PyQt6.QtCore import QPointF, Qt

from tracetamer import peaks
from tracetamer.tab1_pyqtgraph import PreprocessingDialog


@pytest.fixture
def selection_view(app, legacy_hdf_path, tmp_path, qtbot):
    path = tmp_path / "keyboard.h5"
    path.write_bytes(legacy_hdf_path.read_bytes())
    app.hdf_filepath = str(path)
    app.init_tab2()
    app.unlock_tabs()
    app.tab_widget.setCurrentIndex(2)
    qtbot.wait(10)
    return app.plot2


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_r_clears_selection_and_cancels_lasso_without_changing_view(
    selection_view, qtbot, mode
):
    view = selection_view
    for _ in range(mode):
        view.toggle_interaction_mode()
    view.parent.selected = [0, 1]
    view.update_trace()
    before = view.metadata_df.copy(deep=True)

    region = pg.PlotDataItem([0, 1, 0], [0, 0, 1])
    highlight = pg.ScatterPlotItem([0], [0])
    label = pg.TextItem("event 0")
    for item in (region, highlight, label):
        view.scatter_plot_item.addItem(item)
    view.selection_regions = [region]
    view.point_highlights = [highlight]
    view.point_labels = [label]
    view.lasso.set_active(True)
    view.lasso.start_selection(QPointF(0, 0))
    view.lasso.update_selection(QPointF(1, 0))
    view.lasso.update_selection(QPointF(0, 1))
    unfinished = view.lasso.region_item
    view.scatter_plot_item.setRange(xRange=(100, 110), yRange=(200, 210), padding=0)
    original_range = view.scatter_plot_item.viewRange()

    qtbot.keyClick(view, Qt.Key.Key_R)
    view.lasso.end_selection()  # Releasing the mouse must not restore a selection.

    assert view.parent.selected == []
    assert view.selection_regions == view.point_highlights == view.point_labels == []
    assert not view.lasso.is_selecting
    assert view.lasso.region_item is None
    for item in (region, highlight, label, unfinished):
        assert item not in view.scatter_plot_item.items
    assert view.trace_view_item.titleLabel.text == "Selected events (n=0)"
    np.testing.assert_allclose(view.scatter_plot_item.viewRange(), original_range)
    assert view.interaction_mode == mode

    # A category key after clearing must not reassign the formerly selected events.
    qtbot.keyClick(view, Qt.Key.Key_7)
    pd.testing.assert_frame_equal(view.metadata_df, before)
    qtbot.keyClick(view, Qt.Key.Key_R)  # Clearing an empty selection is harmless.
    assert view.parent.selected == []


@pytest.mark.parametrize("control", ["keyboard", "button"])
def test_fit_plot_to_trace_preserves_selection(selection_view, qtbot, control):
    view = selection_view
    view.parent.selected = [0, 1]
    view.update_trace()
    before = view.metadata_df.copy(deep=True)
    view.scatter_plot_item.setRange(xRange=(-1000, -900), yRange=(-1000, -900), padding=0)

    if control == "keyboard":
        qtbot.keyClick(view, Qt.Key.Key_V)
    else:
        qtbot.mouseClick(view.btn_reset_view, Qt.MouseButton.LeftButton)

    active = [cat[0] for cat in view.parent.get_categories(onlygetactive=True)]
    mask = view.metadata_df["category"].isin(active).to_numpy()
    for values, limits in zip(
        (view.dataset_lowdim1, view.dataset_lowdim2), view.scatter_plot_item.viewRange()
    ):
        finite = np.asarray(values, dtype=float)[mask]
        finite = finite[np.isfinite(finite)]
        assert limits[0] <= finite.min() <= finite.max() <= limits[1]
    assert view.parent.selected == [0, 1]
    pd.testing.assert_frame_equal(view.metadata_df, before)


def test_tab0_v_fits_both_plots_even_with_clip_to_view_and_automatic_fit_off(app, qtbot):
    view = app.plot0
    samples = np.zeros(1000)
    samples[700] = -10
    view.trace_plot.plot(np.arange(1000), samples)
    view.event_plot.plot(np.arange(100), np.linspace(-5, 5, 100))
    view.reset_view_check.setChecked(False)
    for plot in (view.trace_plot, view.event_plot):
        plot.setRange(xRange=(10, 20), yRange=(-0.1, 0.1), padding=0)
    qtbot.wait(10)

    qtbot.keyClick(view, Qt.Key.Key_V)

    for plot, xmax, ymin, ymax in (
        (view.trace_plot, 999, -10, 0), (view.event_plot, 99, -5, 5)
    ):
        xlimits, ylimits = plot.viewRange()
        assert xlimits[0] <= 0 < xmax <= xlimits[1]
        assert ylimits[0] <= ymin <= ymax <= ylimits[1]
    assert not view.reset_view_check.isChecked()


@pytest.mark.parametrize("preview", ["preprocessing", "peaks"])
def test_v_fits_preview_without_navigating_or_running_analysis(
    selection_view, qtbot, preview, monkeypatch
):
    app = selection_view.parent
    if preview == "preprocessing":
        view = app.plot1
        view.raw_traces_mem = [np.r_[np.zeros(100), -np.ones(200), np.zeros(100)]]
        view.rawfilelengths = [400]
        view.numfiles = 1
        view.tab0_event_bounds = [(100, 300)]
        # This is a preview test, so bypass only the reprocessing confirmation.
        monkeypatch.setattr(PreprocessingDialog, "_check_preprocessing_already_done", lambda _: False)
        dialog = PreprocessingDialog(view)
        plot = dialog.trace_plot
        current = lambda: dialog.current_trace_idx
    else:
        app.init_tab3()
        dialog = peaks.PeakAnalysisDialog(app.plot3)
        plot = dialog.preview_plot
        current = dialog.current_preview_trace_id
    qtbot.addWidget(dialog)
    curves = plot.listDataItems()
    assert curves
    x, y = curves[0].getOriginalDataset()
    before = current()
    plot.setRange(xRange=(-1000, -900), yRange=(-1000, -900), padding=0)

    qtbot.keyClick(dialog, Qt.Key.Key_V)

    xlimits, ylimits = plot.viewRange()
    assert xlimits[0] <= np.nanmin(x) <= np.nanmax(x) <= xlimits[1]
    assert ylimits[0] <= np.nanmin(y) <= np.nanmax(y) <= ylimits[1]
    assert current() == before
