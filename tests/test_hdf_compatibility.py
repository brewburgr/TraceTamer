import hashlib

import numpy as np
import pandas as pd
import pytest
import tables as tb


LEGACY_HDF_NAMES = ["Analysis_25Mar25.h5", "Analysis_26Mar25.h5"]
LEGACY_PROCESSED_DATASETS = {
    "cut_traces",
    "filtered_traces",
    "normalized_traces",
    "stretched_traces",
}
EXPECTED_METADATA_COLUMNS = [
    "category",
    "Event duration (us)",
    "Mean event current (nA)",
    "Peak current value (nA)",
    "Event charge deficit (fC)",
    "fulllength",
    "start",
    "stop",
    "cut_start",
    "Timestamps",
]


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("filename", LEGACY_HDF_NAMES)
def test_legacy_hdf_files_load_without_modification(
    app, testdata_dir, tmp_path, filename
):
    source = testdata_dir / filename
    digest_before = file_digest(source)
    working_copy = tmp_path / filename
    working_copy.write_bytes(source.read_bytes())
    app.hdf_filepath = str(working_copy)

    app.plot1.import_hdf_data()
    metadata = app.load_metadata_df()
    raw_traces = app.load_raw_traces()
    processed_options = set(app.get_processed_trace_options())

    assert metadata.shape == (10, 10)
    assert list(metadata.columns) == EXPECTED_METADATA_COLUMNS
    assert list(raw_traces) == [f"trace_{index}" for index in range(10)]
    assert processed_options == LEGACY_PROCESSED_DATASETS
    assert app.plot1.numfiles == 10
    assert app.plot1.data_loaded
    assert file_digest(source) == digest_before


def test_legacy_raw_trace_modes_preserve_requested_trace_ids(app, legacy_hdf_path):
    app.hdf_filepath = str(legacy_hdf_path)

    selected = app.load_raw_traces(mode="selected", ids=[9, 1])
    single = app.load_raw_traces(mode="single", ids=[2])

    assert list(selected) == ["trace_9", "trace_1"]
    assert len(selected["trace_9"]) == 12646
    assert len(selected["trace_1"]) == 1365
    assert single.shape == (1372,)


@pytest.mark.parametrize("dataset", sorted(LEGACY_PROCESSED_DATASETS))
def test_each_legacy_processed_dataset_remains_loadable(
    app, legacy_hdf_path, dataset
):
    app.hdf_filepath = str(legacy_hdf_path)

    traces = app.load_processed_traces(trace_type=dataset)

    assert traces.shape == (10, 2057)
    assert np.issubdtype(traces.dtype, np.number)


def test_legacy_categories_and_attributes_remain_readable(app, legacy_hdf_path):
    app.hdf_filepath = str(legacy_hdf_path)

    categories = app.get_categories()

    assert [category[0] for category in categories] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11]
    assert categories[0][1] == "0: Unassigned"
    with tb.open_file(legacy_hdf_path, mode="r") as hdf_file:
        attributes = hdf_file.root.program_attributes._v_attrs
        assert attributes.processed
        assert attributes.numfiles == 10
        assert attributes.threshold == 2057
        assert attributes.sample_rate_khz == 1000.0


def test_legacy_peak_table_is_present_and_readable(testdata_dir):
    path = testdata_dir / "Analysis_26Mar25.h5"

    with pd.HDFStore(path, mode="r") as store:
        peak_data = store["/peak_data/peak_df_1"]

    assert len(peak_data) == 4
    assert {"trace_id", "peak_id", "peak_position"}.issubset(peak_data.columns)
