from pathlib import Path

import numpy as np
import pandas as pd
import tables as tb
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication, QDialog, QPushButton

from tracetamer import tab1_pyqtgraph


EXPECTED_TDMS_LENGTHS = [
    1258,
    1365,
    1372,
    1591,
    1465,
    1546,
    1425,
    1607,
    1031,
    12646,
]


def load_test_tdms(app, monkeypatch, testdata_dir):
    monkeypatch.setattr(
        tab1_pyqtgraph.QFileDialog,
        "getExistingDirectory",
        lambda *args: str(testdata_dir),
    )
    app.plot1.on_load_data_clicked()


def test_checked_in_tdms_events_load_through_the_production_loader(
    app, monkeypatch, testdata_dir
):
    load_test_tdms(app, monkeypatch, testdata_dir)

    assert app.plot1.data_loaded
    assert app.plot1.numfiles == 10
    assert app.plot1.rawfilelengths == EXPECTED_TDMS_LENGTHS
    assert app.plot1.threshold == 2 * int(np.median(EXPECTED_TDMS_LENGTHS))
    assert all(trace.ndim == 1 for trace in app.plot1.raw_traces_mem)
    assert all(Path(name).suffix == ".tdms" for name in app.plot1.file_names)


def test_checked_in_tdms_data_preprocesses_and_writes_current_schema(
    app, monkeypatch, testdata_dir, tmp_path
):
    load_test_tdms(app, monkeypatch, testdata_dir)
    app.plot1.threshold = 2057
    app.plot1.numpoints_start_end = 250
    app.plot1.processing_method = "Duration length"

    assert app.plot1.filter_cut_normalize_stretch()
    assert not app.plot0.sending_blocked
    output = tmp_path / "analysis.h5"
    app.create_hdf(custom_path=str(output))
    assert not app.plot0.sending_blocked
    assert app.plot1.write_data_to_hdf()
    assert app.plot0.sending_blocked
    assert app.tab_widget.isTabEnabled(0) and app.plot0.isEnabled()
    warnings = []
    monkeypatch.setattr(app.plot0, "warning", warnings.append)
    app.plot0.on_send_to_tab1_clicked()
    assert len(warnings) == 1 and "Pre-processing has already completed" in warnings[0]
    assert app.hdf_session.destination == output
    assert app.hdf_filepath == app.hdf_session.path

    with tb.open_file(output, mode="r") as hdf_file:
        assert len(hdf_file.root.trace_data.raw_traces._v_children) == 10
        processed = hdf_file.root.trace_data.processed_traces
        assert processed.length_filtered_traces.shape == (10, 2057)
        assert processed.stretched_length_filtered_traces.shape == (10, 2057)
        assert hdf_file.root.program_attributes._v_attrs.processed
    with pd.HDFStore(output, mode="r") as store:
        metadata = store["/trace_metadata/trace_metadata_table"]
        assert len(metadata) == 10
        assert metadata.loc[:8, "category"].eq(0).all()
        assert metadata.loc[9, "category"] == 11


def test_failed_preprocessing_write_does_not_block_sending(app, monkeypatch, tmp_path):
    app.create_hdf(custom_path=str(tmp_path / "failed.h5"))
    def fail_write(_):
        raise OSError("cannot write traces")
    monkeypatch.setattr(app.plot1, "write_raw_traces_to_hdf", fail_write)
    warnings = []
    monkeypatch.setattr(app.plot1, "warning", warnings.append)
    assert app.plot1.write_data_to_hdf() is False
    assert warnings == ["Failed to write data to HDF: cannot write traces"]
    assert not app.plot0.sending_blocked


def test_tdms_file_selection_loads_only_selected_events(app, monkeypatch, testdata_dir):
    selected = sorted(testdata_dir.glob("*.tdms"))[:2]
    monkeypatch.setattr(
        tab1_pyqtgraph.QFileDialog, "getOpenFileNames",
        lambda *args: ([str(path) for path in selected], ""),
    )
    app.plot1.on_load_data_tdms_files_clicked()

    assert app.plot1.data_loaded
    assert app.plot1.numfiles == 2
    assert app.plot1.file_names == [str(path) for path in selected]
    assert all(trace.ndim == 1 for trace in app.plot1.raw_traces_mem)


def test_load_events_dialog_routes_each_source_and_cancel(app, monkeypatch, qtbot):
    view = app.plot1
    calls = []
    monkeypatch.setattr(view, "on_load_data_tdms_files_clicked", lambda: calls.append("files"))
    monkeypatch.setattr(view, "on_load_data_clicked", lambda tdms=True: calls.append("folder" if tdms else "hdf"))
    monkeypatch.setattr(view, "on_load_data_numpy_clicked", lambda: calls.append("numpy"))

    for label, expected in [
        ("TDMS events (select files)", "files"),
        ("TDMS events (folder)", "folder"),
        ("NumPy events (NPZ/NPY)", "numpy"),
        ("Custom HDF5 events (current_data)", "hdf"),
        ("Cancel", None),
    ]:
        def click_choice(text=label):
            dialog = QApplication.activeModalWidget()
            assert isinstance(dialog, QDialog)
            next(button for button in dialog.findChildren(QPushButton) if button.text() == text).click()

        before = list(calls)
        QTimer.singleShot(0, click_choice)
        view.btn_load_data.click()
        assert calls == before + ([expected] if expected else [])


def test_cancel_tdms_file_picker_keeps_loaded_events(app, monkeypatch, testdata_dir):
    load_test_tdms(app, monkeypatch, testdata_dir)
    original = app.plot1.raw_traces_mem
    monkeypatch.setattr(tab1_pyqtgraph.QFileDialog, "getOpenFileNames", lambda *args: ([], ""))
    app.plot1.on_load_data_tdms_files_clicked()
    assert app.plot1.raw_traces_mem is original
    assert app.plot1.numfiles == 10
