from datetime import datetime

import pandas as pd
import pytest
import tables as tb

from tracetamer import main


@pytest.mark.parametrize("tab", [0, 1])
@pytest.mark.parametrize("continue_restart", [False, True])
def test_restart_without_hdf_confirms_before_discarding_progress(app, monkeypatch, tab, continue_restart):
    app.tab_widget.setCurrentIndex(tab)
    files = ["recording.tdms"]
    app.plot0.tdms_files = files
    dialogs, launches, closes = [], [], []
    buttons = main.QMessageBox.StandardButton

    def confirm(*args):
        dialogs.append(args)
        return buttons.Yes if continue_restart else buttons.No

    monkeypatch.setattr(main.QMessageBox, "question", confirm)
    monkeypatch.setattr(main.QtCore.QProcess, "startDetached", lambda *args: launches.append(args))
    monkeypatch.setattr(app, "close", lambda: closes.append(True))
    monkeypatch.setattr(app, "save_hdf", lambda: pytest.fail("No HDF5 file to save"))
    monkeypatch.setattr(app, "warning", lambda msg: pytest.fail(msg))

    app.reset_button.click()

    assert len(dialogs) == 1
    _, _, text, choices, default = dialogs[0]
    assert "HDF5 file has not been created yet" in text
    assert "Tab 1" in text and "event extraction" in text
    assert choices == buttons.Yes | buttons.No
    assert default == buttons.No
    assert launches == ([(main.sys.executable, main.sys.orig_argv[1:])] if continue_restart else [])
    assert closes == ([True] if continue_restart else [])
    assert app.plot0.tdms_files is files
    assert app.hdf_filepath is None


@pytest.mark.parametrize("saved", [False, True])
def test_restart_with_hdf_requires_successful_save(app, monkeypatch, saved):
    app.hdf_filepath = "analysis.h5"
    calls, warnings = [], []
    monkeypatch.setattr(app, "save_hdf", lambda: calls.append("save") or saved)
    monkeypatch.setattr(main.QtCore.QProcess, "startDetached", lambda *args: calls.append("restart"))
    monkeypatch.setattr(app, "close", lambda: calls.append("close"))
    monkeypatch.setattr(app, "warning", warnings.append)
    monkeypatch.setattr(main.QMessageBox, "question", lambda *args: pytest.fail("HDF5 already exists"))

    app.reset_program()

    assert calls == (["save", "restart", "close"] if saved else ["save"])
    assert warnings == ([] if saved else ["Save failed. Reset cancelled."])


def test_application_starts_with_current_controls(app):
    assert app.windowTitle() == "TraceTamer"
    assert [app.tab_widget.tabText(i) for i in range(5)] == [
        "Tab 0: Event extraction",
        "Tab 1: Histograms, HDF5 creation",
        "Tab 2: 2D Representation",
        "Tab 3: Class overview & Peak analysis",
        "Tab 4: Single event viewer",
    ]
    assert app.tab_widget.isTabEnabled(0)
    assert app.tab_widget.isTabEnabled(1)
    assert not any(app.tab_widget.isTabEnabled(i) for i in range(2, 5))
    assert app.load_button.text() == "Load HDF"
    assert app.save_hdf_button.text() == "Save HDF5"
    assert app.save_button.text().startswith("Save HDF")
    buttons = app.centralWidget().layout().itemAt(0).layout()
    assert [buttons.itemAt(i).widget() for i in range(3)] == [
        app.load_button, app.save_hdf_button, app.save_button,
    ]
    assert app.plot0.btn_select_input.text() == "Load traces"
    assert app.plot1.btn_load_data.text() == "Load events"
    assert app.plot1.btn_process.text() == "Refine event limits and create HDF5"


def test_window_title_follows_input_folder_and_hdf_context(app, monkeypatch, tmp_path):
    view = app.plot0
    folder = tmp_path / "recordings"
    view.tdms_files = [str(folder / "source.tdms")]
    view.update_input_file_details(folder)
    assert app.windowTitle() == f"{app.base_title} - {folder}"
    assert view.current_folder_label.toolTip() == f"Current folder: {folder}"

    app.hdf_filepath = str(tmp_path / "analysis.h5")
    monkeypatch.setattr(app, "save_hdf", lambda: True)
    monkeypatch.setattr(app.plot1, "import_hdf_data", lambda: None)
    app.update_window_title()
    assert app.windowTitle() == f"{app.base_title} - {folder}"
    app.tab_widget.setCurrentIndex(1)
    assert app.windowTitle() == f"{app.base_title} - analysis.h5"
    app.tab_widget.setCurrentIndex(0)
    assert app.windowTitle() == f"{app.base_title} - {folder}"
    view.on_clear_files_clicked()
    assert app.windowTitle() == f"{app.base_title} - analysis.h5"
    app.hdf_filepath = None
    app.update_window_title()
    assert app.windowTitle() == app.base_title


def test_create_hdf_builds_current_top_level_schema(app, tmp_path):
    path = tmp_path / "new_analysis.h5"

    app.create_hdf(custom_path=str(path))

    assert app.hdf_filepath == str(path)
    with tb.open_file(path, mode="r") as hdf_file:
        assert set(hdf_file.root._v_children) == {
            "peak_data",
            "program_attributes",
            "trace_data",
            "trace_metadata",
        }
        attributes = hdf_file.root.program_attributes._v_attrs
        assert attributes.processed == 0
        assert datetime.fromisoformat(attributes.CreationDate)
    app.hdf_filepath = None


def test_save_hdf_reports_failure(app, monkeypatch, tmp_path):
    app.create_hdf(custom_path=str(tmp_path / "unwritable.h5"))
    messages = []
    monkeypatch.setattr(app, "warning", messages.append)

    class BrokenStore:
        def __init__(self, *args, **kwargs):
            raise OSError("cannot write")

    monkeypatch.setattr(main.pd, "HDFStore", BrokenStore)

    assert app.save_hdf() is False
    assert messages == ["Failed to save updated DF: cannot write"]
    app.hdf_filepath = None


def test_save_hdf_updates_metadata_in_a_temporary_legacy_copy(
    app, legacy_hdf_path, tmp_path
):
    destination = tmp_path / "legacy_copy.h5"
    destination.write_bytes(legacy_hdf_path.read_bytes())
    app.hdf_filepath = str(destination)
    app.plot1.import_hdf_data()
    assert app.plot0.sending_blocked
    assert app.tab_widget.isTabEnabled(0)
    app.plot1.metadata_df.loc[0, "category"] = 7
    app.current_tab = 1

    assert app.save_hdf() is True

    with pd.HDFStore(destination, mode="r") as store:
        assert store["/trace_metadata/trace_metadata_table"].loc[0, "category"] == 7
    with tb.open_file(destination, mode="r") as hdf_file:
        assert len(hdf_file.root.trace_data.raw_traces._v_children) == 10
        assert hasattr(hdf_file.root.trace_data.processed_traces, "cut_traces")
    app.hdf_filepath = None
