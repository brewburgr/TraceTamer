from pathlib import Path

import numpy as np
import pandas as pd
import tables as tb

import tab1_pyqtgraph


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
    output = tmp_path / "analysis.h5"
    app.create_hdf(custom_path=str(output))
    assert app.plot1.write_data_to_hdf()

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
