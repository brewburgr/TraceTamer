"""Event timing is staged before preprocessing and saved in the existing column."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import tables as tb
from PyQt6.QtWidgets import QDialog, QMessageBox

from tracetamer import tab1_pyqtgraph as tab1
from support import navigation_setup, padded_event


@pytest.fixture
def view(app, monkeypatch, tmp_path):
    view = app.plot1
    view.datapath = str(tmp_path)
    view.file_names = [str(tmp_path / "events.tdms")]
    view.raw_traces_mem = [np.zeros(400), np.zeros(600), np.zeros(2)]
    view.rawfilelengths = [400, 600, 2]
    view.on_traces_loaded()
    view.threshold = 500
    view.numpoints_start_end = 50
    view.processing_method = "Duration length"
    monkeypatch.setattr(view, "plot_timestamps", lambda: None)
    monkeypatch.setattr(view, "warning", lambda msg: pytest.fail(msg))
    return view


def statistics(path, **columns):
    pd.DataFrame(columns).to_csv(path, sep="\t", index=False)
    return str(path)


@pytest.mark.parametrize("mode", ["auto", "select", "jamie"])
def test_statistics_choices_stage_times_without_hdf(view, monkeypatch, tmp_path, qtbot, mode):
    path = statistics(tmp_path / "Event statistics.dat", **{
        "Time in file/s": [0.1, 0.2, 0.3], "File number": [1, 2, 4],
        "Event timestamp (s)": [1.1, 2.2, 3.3],
    })
    monkeypatch.setattr(view.parent, "create_hdf", lambda **kw: pytest.fail("Created HDF early"))
    monkeypatch.setattr(view.parent, "save_hdf", lambda: pytest.fail("Saved HDF early"))
    monkeypatch.setattr(tab1.QFileDialog, "getOpenFileName", lambda *args: (path, ""))
    view.sample_rate_khz = 100.0
    dialog = tab1.EventTimestampsDialog(view)
    qtbot.addWidget(dialog)
    dialog.recording_duration.setValue(3.0)
    {"auto": dialog.auto_button, "select": dialog.select_button,
     "jamie": dialog.jamie_button}[mode].click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    np.testing.assert_allclose(view.timestamps, [1.1, 2.2, 3.3] if mode == "jamie" else [0.1, 3.2, 9.3])
    assert not hasattr(view, "metadata_df")
    assert view.parent.hdf_filepath is None
    assert not list(tmp_path.glob("*.h5"))


@pytest.mark.parametrize("representation", ["Raw", "Downsampled"])
def test_tab0_times_follow_exported_accepted_events(app, monkeypatch, representation):
    first = padded_event("first", "trace_0.tdms", factor=2)
    rejected = padded_event("rejected", "trace_0.tdms", factor=2)
    rejected.reject = True
    last = padded_event("last", "trace_1.tdms", factor=2)
    tab0 = app.plot0
    navigation_setup(tab0, [first, rejected, last], count=2)
    tab0.event_manager.experiment_time_offsets.update({"trace_0.tdms": 10., "trace_1.tdms": 20.})
    expected = [tab0.event_manager.experiment_time_bounds(event)[0] for event in (first, last)]
    if representation == "Downsampled":
        expected = np.asarray(expected) * 2
    monkeypatch.setattr(tab0, "_confirm_replace_tab1_data", lambda _: True)
    tab0.send_format_combo.setCurrentText(representation)
    tab0.on_send_to_tab1_clicked()
    view = app.plot1
    assert view.timestamps is None
    assert view.numfiles == 2
    # Changing review state/timing later cannot scramble the events already sent.
    tab0.event_manager.experiment_time_offsets.clear()
    first.reject = True
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    monkeypatch.setattr(view, "plot_timestamps", lambda: None)
    monkeypatch.setattr(tab1.EventTimestampsDialog, "exec", lambda _: pytest.fail("Wrong timestamp source"))
    assert view.load_or_create_event_timestamps()
    np.testing.assert_allclose(view.timestamps, expected)
    assert len(warnings) == 1 and "full trace" in warnings[0][2]
    assert view.parent.hdf_filepath is None


def test_missing_tab0_metadata_keeps_existing_times(view, monkeypatch):
    view.tab0_event_timestamps = [1., None, 3.]
    view.timestamps = np.array([4., 5., 6.])
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    assert not view.load_or_create_event_timestamps()
    np.testing.assert_array_equal(view.timestamps, [4., 5., 6.])
    assert "no experiment timing" in warnings[0]


@pytest.mark.parametrize("columns", [
    {"Event timestamp (s)": [1., 2.]},
    {"Event timestamp (s)": [1., np.nan, 3.]},
    {"Event timestamp (s)": [1., "bad", 3.]},
    {"other": [1., 2., 3.]},
])
def test_invalid_statistics_do_not_replace_staged_times(view, monkeypatch, tmp_path, columns):
    path = statistics(tmp_path / "invalid.dat", **columns)
    view.timestamps = np.array([4., 5., 6.])
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    assert not view.load_timestamp_statistics(path, direct=True)
    assert len(warnings) == 1
    np.testing.assert_array_equal(view.timestamps, [4., 5., 6.])


@pytest.mark.parametrize("numbers", [[1., 0., 3.], [1., 2.5, 3.], [1., np.inf, 3.]])
def test_invalid_file_numbers_are_rejected(view, monkeypatch, tmp_path, numbers):
    path = statistics(tmp_path / "invalid.dat", **{
        "Time in file/s": [0.1, 0.2, 0.3], "File number": numbers,
    })
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    assert not view.load_timestamp_statistics(path)
    assert view.timestamps is None and warnings


def test_auto_detection_reports_ambiguous_or_missing_statistics(view, monkeypatch, tmp_path):
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    statistics(tmp_path / "Analysis parameters.dat", setting=[1])
    assert view.find_timestamp_statistics() is None
    first = statistics(tmp_path / "one.dat", **{"Time in file/s": [0.1], "File number": [1]})
    assert view.find_timestamp_statistics() == first
    statistics(tmp_path / "two.dat", **{"Time in file/s": [0.1], "File number": [1]})
    assert view.find_timestamp_statistics() is None
    assert len(warnings) == 2


def test_loading_new_events_clears_old_timing_and_aligns_skipped_rows(view, tmp_path):
    view.timestamps = np.array([4., 5., 6.])
    view.tab0_event_timestamps = [4., 5., 6.]
    view.raw_traces_mem = [np.zeros(400), None, np.zeros(400)]
    view.rawfilelengths = [400, 0, 400]
    view.on_traces_loaded()
    assert view.timestamps is None and view.tab0_event_timestamps is None
    path = statistics(tmp_path / "jamie.dat", **{"Event timestamp (s)": [10., 20., 30.]})
    assert view.load_timestamp_statistics(path, direct=True)
    np.testing.assert_array_equal(view.timestamps, [10., 30.])


def test_timestamps_survive_processing_and_hdf_round_trip(view, tmp_path):
    view.timestamps = np.array([10.25, 20.5, 30.75])
    assert view.filter_cut_normalize_stretch()
    assert view.metadata_df["category"].tolist() == [0, 11, 12]
    assert view.parent.hdf_filepath is None
    assert view.write_data_to_hdf()
    with pd.HDFStore(view.parent.hdf_filepath, mode="r") as store:
        metadata = store["/trace_metadata/trace_metadata_table"]
    np.testing.assert_array_equal(metadata["Timestamps"], view.timestamps)
    with tb.open_file(view.parent.hdf_filepath) as hdf:
        attrs = hdf.root.program_attributes._v_attrs
        assert not {"timestamps", "tab0_event_timestamps", "tab0_event_bounds"} & set(attrs._f_list("user"))
    view.timestamps = None
    view.import_hdf_data()
    np.testing.assert_array_equal(view.timestamps, [10.25, 20.5, 30.75])
    assert view.tab0_event_timestamps is None


def test_cancel_preprocessing_does_not_create_hdf(view, monkeypatch):
    monkeypatch.setattr(tab1.PreprocessingDialog, "exec", lambda _: QDialog.DialogCode.Rejected)
    monkeypatch.setattr(view.parent, "create_hdf", lambda **kw: pytest.fail("Created HDF early"))
    view.on_process_data_clicked()
    assert view.parent.hdf_filepath is None
    view.preprocessing_dialog.close()


def test_final_process_action_saves_the_staged_array(view, qtbot):
    view.timestamps = np.array([10., 20., 30.])
    dialog = tab1.PreprocessingDialog(view)
    qtbot.addWidget(dialog)
    dialog.algorithm_combo.setCurrentIndex(0)
    assert view.parent.hdf_filepath is None
    dialog.apply_btn.click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    with pd.HDFStore(view.parent.hdf_filepath, mode="r") as store:
        metadata = store["/trace_metadata/trace_metadata_table"]
    np.testing.assert_array_equal(metadata["Timestamps"], [10., 20., 30.])


def test_create_hdf_preserves_existing_analysis_in_target_folder(app, tmp_path):
    existing = tmp_path / f"Analysis_{datetime.now():%d%b%y}.h5"
    existing.write_bytes(b"keep existing analysis")
    app.create_hdf(folder=str(tmp_path))
    assert app.hdf_filepath != str(existing)
    assert existing.read_bytes() == b"keep existing analysis"


@pytest.mark.parametrize("times", [[1.], [1., 1.], [3., 1., 2.]])
def test_interval_histogram_handles_small_duplicate_or_unordered_data(view, times):
    view.timestamps = np.array(times)
    tab1.LoadAndHistPyQtGraph.plot_timestamps(view)
    np.testing.assert_array_equal(view.timestamps, times)
    dialog = getattr(view, "timestamp_plot_dialog", None)
    if dialog is not None:
        assert isinstance(dialog, QDialog)
        assert dialog.parent() is view
        dialog.close()


@pytest.mark.parametrize("load_first", [True, False])
def test_manual_rate_scales_complete_statistics_timeline(view, tmp_path, load_first):
    path = statistics(tmp_path / "events.dat", **{
        "Time in file/s": [2.0787, 1.0666, 2.356], "File number": [1, 2, 2],
    })
    original = np.array([2.0787, 4.0666, 5.356])
    if load_first:
        assert view.load_timestamp_statistics(path, duration=3.)
    view.set_sample_rate(250.)
    if not load_first:
        assert view.load_timestamp_statistics(path, duration=3.)
    np.testing.assert_allclose(view.timestamps, 4 * original)
    # Reloading statistics must not compound the multiplier.
    assert view.load_timestamp_statistics(path, duration=3.)
    np.testing.assert_allclose(view.timestamps, 4 * original)


def test_rate_updates_all_processed_rows_and_round_trips(view):
    view.timestamps = np.array([2.0787, 4.0666, 5.356])
    assert view.filter_cut_normalize_stretch()
    before = view.metadata_df.copy(deep=True)
    assert view.write_data_to_hdf()
    view.set_sample_rate(250.)
    for column in ("Event duration (us)", "Event charge deficit (fC)", "Timestamps"):
        np.testing.assert_allclose(view.metadata_df[column], before[column] * 4, equal_nan=True)
    for column in ("start", "stop", "cut_start", "Mean event current (nA)"):
        pd.testing.assert_series_equal(view.metadata_df[column], before[column])
    view.parent.current_tab = 1
    assert view.parent.save_hdf()
    with tb.open_file(view.parent.hdf_filepath) as hdf:
        assert hdf.root.program_attributes._v_attrs.sample_rate_khz == 250.
    view.sample_rate_khz = 1000.
    view.import_hdf_data()
    assert view.sample_rate_khz == 250.
    np.testing.assert_allclose(view.timestamps, before["Timestamps"] * 4)


def test_tdms_rate_updates_all_traces_events_and_file_offsets(app, monkeypatch):
    view = app.plot0
    events = [padded_event("first", "trace_0.tdms", factor=2),
              padded_event("last", "trace_1.tdms", factor=2)]
    navigation_setup(view, events, count=2)
    for index, trace in enumerate(view.traces_manager):
        trace.experiment_time_offset = index * 3.
    view._update_event_manager_timing(view.event_manager)
    original = [view.event_manager.experiment_time_bounds(event)[0] for event in events]
    view.time_increment_input.setText("4e-6")
    assert all(trace.time_increment == 4e-6 for trace in view.traces_manager)
    assert all(event.time_increment_raw == 4e-6 and event.time_increment_ds == 8e-6
               for event in events)
    np.testing.assert_allclose(
        [view.event_manager.experiment_time_bounds(event)[0] for event in events],
        np.array(original) * 4,
    )
    view.reorder_events()  # Rebuilding the manager cannot lose the clock multiplier.
    assert view.event_manager.experiment_time_offsets["trace_1.tdms"] == 12.
    monkeypatch.setattr(view, "_confirm_replace_tab1_data", lambda _: True)
    view.send_format_combo.setCurrentText("Downsampled")
    view.on_send_to_tab1_clicked()
    np.testing.assert_allclose(app.plot1.tab0_event_timestamps, np.array(original) * 8)
    app.plot1.set_sample_rate(62.5)
    assert all(trace.time_increment == 8e-6 for trace in view.traces_manager)
    np.testing.assert_allclose(app.plot1.tab0_event_timestamps, np.array(original) * 16)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    monkeypatch.setattr(app.plot1, "plot_timestamps", lambda: None)
    assert app.plot1.load_or_create_event_timestamps()
    np.testing.assert_allclose(app.plot1.timestamps, np.array(original) * 16)


def test_abf_acquisition_clock_is_excluded_from_tdms_rate_changes(app):
    from types import SimpleNamespace
    view = app.plot0
    events = [padded_event("tdms", "trace_0.tdms"), padded_event("abf", "trace_1.tdms")]
    navigation_setup(view, events, count=2)
    view.abf_sources[events[1].file] = SimpleNamespace(increment=1e-6)
    view.event_manager.experiment_time_offsets.update({events[0].file: 3., events[1].file: 6.})
    view.set_tdms_time_increment(4e-6)
    assert events[0].time_increment_raw == 4e-6
    assert events[1].time_increment_raw == 1e-6
    assert view.event_manager.experiment_time_offsets[events[1].file] == 6.


def test_increment_display_rounds_floating_point_tail(app):
    view = app.plot0
    view.time_increment_input.setText("9.999999999999999e-8")
    view.format_time_increment()
    assert view.time_increment_input.text() == "1e-07"


def test_histogram_dialog_survives_statistics_loader_closing(view, tmp_path, monkeypatch, qtbot):
    from PyQt6.QtCore import QTimer
    path = statistics(tmp_path / "events.dat", **{"Event timestamp (s)": [1., 2., 3.]})
    monkeypatch.setattr(tab1.QFileDialog, "getOpenFileName", lambda *args: (path, ""))
    monkeypatch.setattr(view, "plot_timestamps",
                        lambda: tab1.LoadAndHistPyQtGraph.plot_timestamps(view))
    preprocessing = QDialog(view)
    qtbot.addWidget(preprocessing)
    preprocessing.open()
    loader = tab1.EventTimestampsDialog(view, preprocessing)
    qtbot.addWidget(loader)
    QTimer.singleShot(0, loader.jamie_button.click)
    assert loader.exec() == QDialog.DialogCode.Accepted
    plot = view.timestamp_plot_dialog
    qtbot.addWidget(plot)
    assert plot.parentWidget() is preprocessing
    assert plot.isVisible()
    plot.accept()
    assert preprocessing.isVisible()
