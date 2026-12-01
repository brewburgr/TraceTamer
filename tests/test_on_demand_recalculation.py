"""Page reads and temporary, source-specific recalculation loads."""
from types import SimpleNamespace
import weakref

import numpy as np
import pandas as pd
import pytest
import tables as tb
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication, QCheckBox, QDialogButtonBox, QLineEdit, QWidget

from tracetamer import peaks, tab3_pyqtgraph as tab3
from tracetamer.tab3_pyqtgraph import ClassVisualizer
from tracetamer.tab4_singletrace import SingleEventViewer


@pytest.fixture
def calculation_view(app, qtbot, tmp_path):
    app.create_hdf(custom_path=str(tmp_path / "events.h5"))
    app.plot1.sample_rate_khz = 500.
    samples = -np.ones(100)
    samples[42] = -5.
    with tb.open_file(app.hdf_filepath, "a") as hdf:
        raw = hdf.create_group("/trace_data", "raw_traces")
        denoised = hdf.create_group("/trace_data", "denoised_traces")
        filtered = hdf.create_group(denoised, "filter_a")
        for i in (3, 7):
            hdf.create_array(raw, f"trace_{i}", samples)
            hdf.create_array(filtered, f"trace_{i}", samples * 2)
        hdf.create_array(filtered, "length_filtered_traces", np.zeros((2, 100)))
    view = QWidget()
    qtbot.addWidget(view)
    view.parent = app
    view.trace_source = "Raw traces"
    view.metadata_df = pd.DataFrame({
        "category": [0, 11], "start": [40, 40], "stop": [50, 50], "cut_start": [30, 30],
        "Mean event current (nA)": [0., 0.], "Peak current value (nA)": [0., 0.],
        "Event charge deficit (fC)": [0., 0.],
    }, index=[3, 7])
    view.peak_df = peaks.normalize_peak_df(pd.DataFrame({
        "trace_id": [3, 3, 3, 7], "peak_id": [0, 1, 2, 0],
        "left_index": [10, 10, 10, 10], "right_index": [20, 20, 20, 20],
        "peak_position": [0, 0, 0, 0], "peak_heights": [0., 0., 0., 0.],
        "Dataset": ["Raw traces", "filter_a", "Raw traces", "Raw traces"],
        "edit_status": ["scipy.find_peaks", "scipy.find_peaks", "bigaussian", "scipy.find_peaks"],
    }), view.metadata_df)
    view.peak_df_name = "recalculated"
    view.peak_fit_df = pd.DataFrame({"trace_id": [3], "Dataset": ["Raw traces"], "baseline_intercept": [-1.]})
    view.display_traces = lambda: None
    view.warning = lambda message: pytest.fail(message)
    yield view
    app.hdf_filepath = None


@pytest.mark.parametrize("source", ["Raw traces", "filter_a"])
@pytest.mark.parametrize("metadata,peak_values", [(True, False), (False, True), (True, True)])
def test_recalculation_loads_once_and_releases_waveforms(
    calculation_view, monkeypatch, source, metadata, peak_values
):
    view = calculation_view
    view.trace_source = source
    original_metadata = view.metadata_df.copy(deep=True)
    original_peaks = view.peak_df.copy(deep=True)
    original_fits = view.peak_fit_df.copy(deep=True)
    calls, arrays = [], []
    load = view.parent.load_raw_traces
    def record(**kwargs):
        calls.append(kwargs)
        result = load(**kwargs)
        arrays.extend(weakref.ref(array) for array in result.values())
        return result
    monkeypatch.setattr(view.parent, "load_raw_traces", record)
    assert ClassVisualizer.recalculate(view, metadata, peak_values)
    assert calls == [{"mode": "selected", "ids": [3], "trace_source": source}]
    assert arrays and all(reference() is None for reference in arrays)
    assert not hasattr(view, "traces")
    scale = 1 if source == "Raw traces" else 2
    if metadata:
        assert view.metadata_df.at[3, "Mean event current (nA)"] == pytest.approx(-1.4 * scale)
        assert view.metadata_df.at[3, "Peak current value (nA)"] == -5. * scale
        assert view.metadata_df.at[3, "Event charge deficit (fC)"] == pytest.approx(28. * scale)
        pd.testing.assert_series_equal(view.metadata_df.loc[7], original_metadata.loc[7])
    else:
        pd.testing.assert_frame_equal(view.metadata_df, original_metadata)
    if peak_values:
        row = 0 if source == "Raw traces" else 1
        assert view.peak_df.at[row, "peak_position"] == 12
        assert view.peak_df.at[row, "peak_position_abs"] == 42
        assert "peak_position_updated" not in view.peak_df
        assert view.peak_df.at[row, "peak_heights"] == 5. * scale
        assert view.peak_df.at[row, "integral (fC)"] == 8. * scale
        for unchanged in set(original_peaks.index) - {row}:
            pd.testing.assert_series_equal(
                view.peak_df.loc[unchanged, original_peaks.columns], original_peaks.loc[unchanged]
            )
    else:
        pd.testing.assert_frame_equal(view.peak_df, original_peaks)
    pd.testing.assert_frame_equal(view.peak_fit_df, original_fits)


def test_recalculated_peaks_and_fit_table_save_from_tab3(calculation_view):
    view = calculation_view
    app = view.parent
    app.plot3 = view
    app.current_tab = 3
    assert ClassVisualizer.recalculate(view, metadata=True, peak_values=True)
    assert app.save_hdf()
    with pd.HDFStore(app.hdf_filepath, "r") as store:
        assert store["/peak_data/recalculated"].at[0, "peak_position"] == 12
        assert store["/peak_data/recalculated"].at[0, "peak_position_abs"] == 42
        assert store["/peak_data/recalculated_fits"].at[0, "baseline_intercept"] == -1.
        assert store["/trace_metadata/trace_metadata_table"].at[3, "Event charge deficit (fC)"] == 28.


def test_recalculation_uses_existing_absolute_bounds_and_invalidates_all_positions(calculation_view):
    view = calculation_view
    view.peak_df["peak_position_updated"] = 99
    view.peak_df.loc[0, ["l_index_abs", "r_index_abs"]] = [41., 44.]
    # Relative values deliberately disagree; existing absolute bounds win.
    view.peak_df.loc[0, ["left_index", "right_index"]] = [0., 2.]
    assert ClassVisualizer.recalculate(view, metadata=False, peak_values=True)
    assert view.peak_df.at[0, "peak_position_abs"] == 42
    assert view.peak_df.at[0, "left_index"] == 11
    view.peak_df.loc[0, ["l_index_abs", "r_index_abs"]] = [200., 210.]
    assert ClassVisualizer.recalculate(view, metadata=False, peak_values=True)
    assert view.peak_df.loc[0, ["peak_position", "peak_position_abs", "peak_position_updated"]].isna().all()


def test_recalculation_cancel_keeps_both_tables(calculation_view, monkeypatch):
    view = calculation_view
    before_metadata, before_peaks = view.metadata_df.copy(), view.peak_df.copy()
    original_progress = tab3.QProgressDialog
    def progress(*args, **kwargs):
        dialog = original_progress(*args, **kwargs)
        # Cancel after the first event's values have been computed.
        monkeypatch.setattr(dialog, "setValue", lambda value: dialog.cancel())
        return dialog
    monkeypatch.setattr(tab3, "QProgressDialog", progress)
    assert ClassVisualizer.recalculate(view, True, True) is False
    pd.testing.assert_frame_equal(view.metadata_df, before_metadata)
    pd.testing.assert_frame_equal(view.peak_df, before_peaks)


def test_recalculation_read_error_keeps_tables_and_closes_progress(calculation_view, monkeypatch):
    view = calculation_view
    before = view.peak_df.copy()
    warnings = []
    view.warning = warnings.append
    def fail(**kwargs):
        raise OSError("unreadable events")
    monkeypatch.setattr(view.parent, "load_raw_traces", fail)
    assert ClassVisualizer.recalculate(view, True, True) is False
    assert warnings == ["Could not recalculate events: unreadable events"]
    pd.testing.assert_frame_equal(view.peak_df, before)
    assert not any(dialog.isVisible() for dialog in view.findChildren(tab3.QProgressDialog))


def test_recalculation_dialog_uses_checkboxes_and_one_run(calculation_view):
    view = calculation_view
    calls = []
    view.recalculate = lambda metadata, peak_values: calls.append((metadata, peak_values))
    def choose():
        dialog = QApplication.activeModalWidget()
        checks = dialog.findChildren(QCheckBox)
        buttons = dialog.findChild(QDialogButtonBox)
        run = buttons.button(QDialogButtonBox.StandardButton.Ok)
        assert len(checks) == 2 and all(check.isChecked() for check in checks)
        for check in checks:
            check.setChecked(False)
        assert not run.isEnabled()
        for check in checks:
            check.setChecked(True)
        run.click()
    QTimer.singleShot(0, choose)
    ClassVisualizer.show_recalculation_dialog(view)
    assert calls == [(True, True)]


@pytest.mark.parametrize("source", ["Raw traces", "filter_a"])
def test_page_reads_only_current_ids_and_source(calculation_view, source):
    view = calculation_view
    view.trace_source = source
    view.metadata_df = pd.DataFrame({"category": [0, 0, 0]}, index=[3, 5, 7])
    view.current_category, view.current_page, view.traceoffset = 0, 0, 0
    view.sqrtnum_traces_to_show = 1
    calls = []
    load = view.parent.load_raw_traces
    def record(**kwargs):
        calls.append(kwargs)
        return load(**kwargs)
    view.parent.load_raw_traces = record
    for page, expected in [(0, [3]), (1, []), (2, [7]), (0, [3])]:
        view.current_page = page
        ClassVisualizer.prepare_traces_to_display(view)
        assert calls[-1] == {"mode": "selected", "ids": [[3], [5], [7]][page], "trace_source": source}
        assert view.indices_to_display == expected
        assert len(view.traces_to_display) == len(expected)
    assert not hasattr(view, "traces")


def test_entering_tab3_never_reads_the_full_source(app, legacy_hdf_path, tmp_path, monkeypatch):
    path = tmp_path / "pages.h5"
    path.write_bytes(legacy_hdf_path.read_bytes())
    app.hdf_filepath = str(path)
    calls = []
    load = app.load_raw_traces
    def record(**kwargs):
        assert kwargs.get("mode") == "selected"
        calls.append(kwargs)
        return load(**kwargs)
    monkeypatch.setattr(app, "load_raw_traces", record)
    app.init_tab3()
    view = app.plot3
    assert calls and not hasattr(view, "traces")
    view.sqrtnum_traces_to_show = 2
    view.display_traces()
    assert len(calls[-1]["ids"]) <= 4
    view.current_page = 1
    view.display_traces()
    assert len(calls[-1]["ids"]) <= 4
    assert not hasattr(view, "traces")
    app.hdf_filepath = None


def test_tab4_boundary_recalculation_loads_its_own_source(calculation_view):
    view = calculation_view
    # A misleading Tab 3 cache must never be consulted.
    view.parent.plot3 = SimpleNamespace(traces={"trace_3": np.zeros(100)})
    view.trace_source = "filter_a"
    view.trace_indices = [3]
    for name, value in [("start_x", "41"), ("start_y", "-3"),
                        ("start_xmin", "None"), ("stop_x", "55"), ("stop_y", "-5")]:
        setattr(view, name, QLineEdit(value))
    assert SingleEventViewer._apply_recalc(view, current_only=True)
    assert view.metadata_df.at[3, "start"] == 41
    assert view.metadata_df.at[3, "stop"] == 42
    assert view.metadata_df.at[3, "Event duration (us)"] == 2.
    assert not hasattr(view, "traces")


def test_export_reads_only_requested_events_from_active_source(calculation_view, tmp_path, monkeypatch):
    view = calculation_view
    view.trace_source = "filter_a"
    calls, plotted = [], []
    load = view.parent.load_raw_traces
    def record(**kwargs):
        calls.append(kwargs)
        return load(**kwargs)
    monkeypatch.setattr(view.parent, "load_raw_traces", record)
    view.plot_trace = lambda ax, trace, **kwargs: plotted.append(trace.copy())
    target = tmp_path / "events.svg"
    ClassVisualizer.save_traces_to_file(
        view, str(target), 72, [3], False, False, False, True, 1., textsizefactor=1.
    )
    assert target.exists()
    assert calls == [{"mode": "selected", "ids": [3], "trace_source": "filter_a"}]
    assert len(plotted) == 1 and plotted[0][42] == -10.
    assert not hasattr(view, "traces")
