"""Failed writes must preserve the previous analysis and remain retryable."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tables as tb
from PyQt6.QtGui import QCloseEvent

from tracetamer import hdf_saving
from tracetamer import main
from tracetamer import peaks
from tracetamer.tab4_singletrace import SingleEventViewer


def assert_no_working_files(folder):
    assert not list(folder.glob(".*.tmp.h5"))


@pytest.mark.parametrize("existing", [False, True])
def test_staged_write_failure_preserves_destination(tmp_path, existing):
    target = tmp_path / "analysis.h5"
    if existing:
        target.write_bytes(b"previous analysis")
    with pytest.raises(OSError, match="disk full"):
        with hdf_saving.staged_hdf_save(target, target if existing else None) as working:
            Path(working).write_bytes(b"incomplete update")
            raise OSError("disk full")
    if existing:
        assert target.read_bytes() == b"previous analysis"
    else:
        assert not target.exists()
    assert_no_working_files(tmp_path)


@pytest.mark.parametrize("failure", ["copy", "replace"])
def test_staged_filesystem_failure_preserves_both_files(tmp_path, monkeypatch, failure):
    source, target = tmp_path / "source.h5", tmp_path / "target.h5"
    source.write_bytes(b"source analysis")
    target.write_bytes(b"previous destination")
    def fail(*args, **kwargs):
        raise OSError("filesystem failure")
    if failure == "copy":
        monkeypatch.setattr(hdf_saving.shutil, "copyfile", fail)
    else:
        monkeypatch.setattr(hdf_saving.os, "replace", fail)
    with pytest.raises(OSError, match="filesystem failure"):
        with hdf_saving.staged_hdf_save(target, source) as working:
            Path(working).write_bytes(b"new analysis")
    assert source.read_bytes() == b"source analysis"
    assert target.read_bytes() == b"previous destination"
    assert_no_working_files(tmp_path)


@pytest.fixture
def prepared_view(app, tmp_path, monkeypatch):
    view = app.plot1
    view.datapath = str(tmp_path)
    view.raw_traces_mem = [np.r_[np.zeros(100), np.full(800, -0.2), np.zeros(100)]]
    view.rawfilelengths = [1000]
    view.numfiles = 1
    view.file_names = [str(tmp_path / "event.tdms")]
    view.on_traces_loaded()
    view.threshold = 1500
    view.numpoints_start_end = 100
    view.processing_method = "Duration length"
    assert view.filter_cut_normalize_stretch()
    view.test_warnings = []
    monkeypatch.setattr(view, "warning", view.test_warnings.append)
    monkeypatch.setattr(app, "warning", view.test_warnings.append)
    return view


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("stage", [
    "write_raw_traces_to_hdf", "write_filtered_traces_to_hdf",
    "write_stretched_traces_to_hdf", "write_metadata_to_hdf", "analysis_params",
    "write_program_attributes_to_hdf", "write_histogram_data_to_hdf",
    "write_duration_data_to_hdf",
])
def test_preprocessing_failure_is_atomic_and_retryable(
    prepared_view, tmp_path, monkeypatch, existing, stage
):
    view, app = prepared_view, prepared_view.parent
    target = tmp_path / "analysis.h5"
    original_path = None
    before = None
    if existing:
        app.create_hdf(custom_path=str(target))
        original_path = str(target)
        before = target.read_bytes()
    else:
        monkeypatch.setattr(app, "new_hdf_path", lambda folder: str(target))
    original_writer = getattr(view, stage)
    def fail(*args, **kwargs):
        raise OSError("injected stage failure")
    monkeypatch.setattr(view, stage, fail)
    assert view.write_data_to_hdf() is False
    assert app.hdf_filepath == original_path
    assert not app.plot0.sending_blocked
    assert view.btn_load_data.isEnabled() and app.load_button.isEnabled()
    assert not app.tab_widget.isTabEnabled(2)
    assert "injected stage failure" in view.test_warnings[-1]
    if existing:
        assert target.read_bytes() == before
    else:
        assert not target.exists()
    assert_no_working_files(tmp_path)
    monkeypatch.setattr(view, stage, original_writer)
    assert view.write_data_to_hdf()
    assert app.hdf_session.destination == target
    assert app.hdf_filepath == app.hdf_session.path
    assert app.plot0.sending_blocked
    with tb.open_file(target) as hdf:
        assert hdf.root.program_attributes._v_attrs.processed
        assert len(hdf.root.trace_data.raw_traces._v_children) == 1
        assert not {"tab0_event_bounds", "timestamps"} & set(
            hdf.root.program_attributes._v_attrs._f_list("user")
        )
    assert_no_working_files(tmp_path)


def test_individual_raw_event_failure_aborts_save(prepared_view, monkeypatch, tmp_path):
    view = prepared_view
    original = tb.File.create_carray
    def fail_raw(self, where, name, *args, **kwargs):
        if name == "trace_0":
            raise OSError("raw dataset failed")
        return original(self, where, name, *args, **kwargs)
    monkeypatch.setattr(tb.File, "create_carray", fail_raw)
    assert view.write_data_to_hdf() is False
    assert "Failed to write raw event 0" in view.test_warnings[-1]
    assert view.parent.hdf_filepath is None
    assert not list(tmp_path.glob("*.h5"))


def test_real_histogram_failure_aborts_save(prepared_view, monkeypatch, tmp_path):
    original = tb.File.create_carray
    def fail_histogram(self, where, name, *args, **kwargs):
        if name == "allpoints_hist_filtered":
            raise OSError("histogram dataset failed")
        return original(self, where, name, *args, **kwargs)
    monkeypatch.setattr(tb.File, "create_carray", fail_histogram)
    assert prepared_view.write_data_to_hdf() is False
    assert "histogram dataset failed" in prepared_view.test_warnings[-1]
    assert prepared_view.parent.hdf_filepath is None
    assert not list(tmp_path.glob("*.h5"))


@pytest.mark.parametrize("saveas", [False, True])
@pytest.mark.parametrize("failure", ["dna", "metadata", "replace"])
def test_normal_save_failure_preserves_file_path_and_save_as_destination(
    prepared_view, tmp_path, monkeypatch, saveas, failure
):
    view, app = prepared_view, prepared_view.parent
    source = tmp_path / "original.h5"
    app.create_hdf(custom_path=str(source))
    app.current_tab = 1
    before = source.read_bytes()
    target = tmp_path / "save_as.h5"
    target.write_bytes(b"existing Save As destination")
    title = app.windowTitle()
    monkeypatch.setattr(main.QFileDialog, "getSaveFileName", lambda *a: (str(target), ""))
    if failure == "dna":
        def fail(**kwargs):
            with tb.open_file(app.hdf_filepath, "a") as hdf:
                hdf.root.program_attributes._v_attrs.xpeak_DNA = -99.
            raise OSError("DNA write failed")
        monkeypatch.setattr(view, "persist_dna_level", fail)
    elif failure == "metadata":
        original = pd.HDFStore.put
        def fail(self, *args, **kwargs):
            original(self, *args, **kwargs)
            raise OSError("metadata write failed")
        monkeypatch.setattr(pd.HDFStore, "put", fail)
    else:
        def fail(*args):
            raise PermissionError("destination is locked")
        monkeypatch.setattr(hdf_saving.os, "replace", fail)
    assert app.save_hdf(saveas=saveas) is False
    assert source.read_bytes() == before
    assert target.read_bytes() == b"existing Save As destination"
    assert app.hdf_filepath == str(source) and app.windowTitle() == title
    assert view.test_warnings
    assert_no_working_files(tmp_path)


@pytest.mark.parametrize("same_path", [False, True])
def test_save_as_commits_metadata_and_preserves_unrelated_data(
    prepared_view, tmp_path, monkeypatch, same_path
):
    view, app = prepared_view, prepared_view.parent
    source = tmp_path / "original.h5"
    app.create_hdf(custom_path=str(source))
    with tb.open_file(source, "a") as hdf:
        hdf.create_array("/peak_data", "existing", np.arange(3))
    before = source.read_bytes()
    target = source if same_path else tmp_path / "copy.h5"
    app.current_tab = 1
    monkeypatch.setattr(main.QFileDialog, "getSaveFileName", lambda *a: (str(target), ""))
    assert app.save_hdf(saveas=True)
    assert app.hdf_filepath == str(target)
    with pd.HDFStore(target, "r") as store:
        pd.testing.assert_frame_equal(store["/trace_metadata/trace_metadata_table"], view.metadata_df)
    with tb.open_file(target) as hdf:
        np.testing.assert_array_equal(hdf.root.peak_data.existing[:], np.arange(3))
    if not same_path:
        assert source.read_bytes() == before
    assert_no_working_files(tmp_path)


def test_failed_tab_save_keeps_user_on_current_tab(app, monkeypatch):
    app.tab_widget.setCurrentIndex(1)
    monkeypatch.setattr(app, "save_hdf", lambda: False)
    app.tab_widget.setCurrentIndex(0)
    assert app.current_tab == 1 and app.tab_widget.currentIndex() == 1


def test_missing_source_cannot_be_silently_recreated(app, tmp_path, monkeypatch):
    missing = tmp_path / "missing.h5"
    app.hdf_filepath = str(missing)
    warnings = []
    monkeypatch.setattr(app, "warning", warnings.append)
    assert app.save_hdf() is False
    assert app.hdf_filepath == str(missing)
    assert not missing.exists() and warnings
    assert_no_working_files(tmp_path)


def test_cancel_save_as_keeps_current_file(app, tmp_path, monkeypatch):
    target = tmp_path / "analysis.h5"
    app.create_hdf(custom_path=str(target))
    before = target.read_bytes()
    monkeypatch.setattr(main.QFileDialog, "getSaveFileName", lambda *a: ("", ""))
    assert app.save_hdf(saveas=True) is False
    assert app.hdf_filepath == str(target) and target.read_bytes() == before
    assert_no_working_files(tmp_path)


def test_failed_peak_save_cancels_close(app, monkeypatch, tmp_path):
    app.create_hdf(custom_path=str(tmp_path / "analysis.h5"))
    app.current_tab = 4
    app.plot4 = SimpleNamespace(update_df=lambda: None)
    monkeypatch.setattr(app, "save_peak_df", lambda **kw: False)
    monkeypatch.setattr(app, "warning", lambda message: None)
    monkeypatch.setattr(main.QMessageBox, "question", lambda *a: main.QMessageBox.StandardButton.Yes)
    event = QCloseEvent()
    main.App.closeEvent(app, event)
    assert not event.isAccepted()


def test_peak_save_failure_keeps_original_table_and_name(app, legacy_hdf_path, tmp_path, monkeypatch):
    target = tmp_path / "peaks.h5"
    target.write_bytes(legacy_hdf_path.read_bytes())
    before = target.read_bytes()
    app.hdf_filepath = str(target)
    with pd.HDFStore(target, "r") as store:
        frame = peaks.normalize_saved_peak_df(store, store["/peak_data/peak_compat_legacy"])
    app.plot3 = SimpleNamespace(
        peak_df=frame, peak_df_name="previous", peak_fit_df=pd.DataFrame({"x": [1.]})
    )
    app.current_tab = 3
    warnings = []
    monkeypatch.setattr(app, "warning", warnings.append)
    def fail(*args):
        raise OSError("fit table write failed")
    monkeypatch.setattr(peaks, "prepare_peak_fit_df_for_hdf", fail)
    assert app.save_peak_df(name="peak_compat_legacy") is False
    assert target.read_bytes() == before
    assert app.plot3.peak_df_name == "previous"
    assert "fit table write failed" in warnings[-1]
    assert_no_working_files(tmp_path)


@pytest.mark.parametrize("failure", ["peaks", "metadata"])
def test_manual_update_does_not_report_success_after_failure(monkeypatch, failure):
    view = SimpleNamespace(
        update_df=lambda: None,
        _save_peak_df_to_hdf=lambda **kw: failure != "peaks",
        parent=SimpleNamespace(save_hdf=lambda **kw: failure != "metadata"),
    )
    monkeypatch.setattr(main.QMessageBox, "information", lambda *a: pytest.fail("False success message"))
    assert SingleEventViewer.manual_update_df(view) is False


def test_combined_peak_and_metadata_save_rolls_back_together(
    app, legacy_hdf_path, tmp_path, monkeypatch
):
    target = tmp_path / "combined.h5"
    target.write_bytes(legacy_hdf_path.read_bytes())
    before = target.read_bytes()
    app.hdf_filepath = str(target)
    with pd.HDFStore(target, "r") as store:
        frame = peaks.normalize_saved_peak_df(store, store["/peak_data/peak_compat_legacy"])
        metadata = store["/trace_metadata/trace_metadata_table"]
    app.plot3 = SimpleNamespace(peak_df_name="previous")
    app.plot4 = SimpleNamespace(
        peak_df=frame, peak_df_name="peak_compat_legacy",
        peak_fit_df=pd.DataFrame(), metadata_df=metadata,
    )
    app.current_tab = 4
    warnings = []
    monkeypatch.setattr(app, "warning", warnings.append)
    original = pd.HDFStore.put
    def fail_metadata(self, key, *args, **kwargs):
        original(self, key, *args, **kwargs)
        if key == "/trace_metadata/trace_metadata_table":
            raise OSError("metadata failed after saving peaks")
    monkeypatch.setattr(pd.HDFStore, "put", fail_metadata)
    assert app.save_hdf(include_peaks=True) is False
    assert "metadata failed after saving peaks" in warnings[-1]
    assert target.read_bytes() == before
    assert app.hdf_filepath == str(target)
    assert app.plot3.peak_df_name == "previous"
    assert app.plot4.peak_df_name == "peak_compat_legacy"
    assert_no_working_files(tmp_path)
