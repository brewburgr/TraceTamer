from datetime import datetime

import pandas as pd
import tables as tb

import main


def test_application_starts_with_current_controls(app):
    assert app.windowTitle() == "Interactive Plot GUI"
    assert [app.tab_widget.tabText(i) for i in range(4)] == [
        "Load and Histogram",
        "2D Representation",
        "Class overview & Peak analysis",
        "Single event viewer",
    ]
    assert app.tab_widget.isTabEnabled(0)
    assert not any(app.tab_widget.isTabEnabled(i) for i in range(1, 4))
    assert app.load_button.text() == "Load HDF"
    assert app.save_button.text().startswith("Save HDF")
    assert app.plot1.btn_load_data.text() == "Load Data"
    assert app.plot1.btn_process.text() == "Pre-process data"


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


def test_save_hdf_reports_failure(app, monkeypatch):
    app.hdf_filepath = "unwritable.h5"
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
    app.plot1.metadata_df.loc[0, "category"] = 7

    assert app.save_hdf() is True

    with pd.HDFStore(destination, mode="r") as store:
        assert store["/trace_metadata/trace_metadata_table"].loc[0, "category"] == 7
    with tb.open_file(destination, mode="r") as hdf_file:
        assert len(hdf_file.root.trace_data.raw_traces._v_children) == 10
        assert hasattr(hdf_file.root.trace_data.processed_traces, "cut_traces")
    app.hdf_filepath = None
