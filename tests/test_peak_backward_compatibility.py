from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tables as tb
from PyQt6.QtWidgets import QWidget

from tracetamer import peaks
from tracetamer.tab3_pyqtgraph import ClassVisualizer
from tracetamer.tab4_singletrace import SingleEventViewer


class RecordingAxes:
    def __init__(self):
        self.fills = []

    def fill_between(self, x, bottom, top, **kwargs):
        self.fills.append((np.asarray(x), np.asarray(bottom), np.asarray(top)))


def marker_view(frame, metadata, trace, trace_id):
    return SimpleNamespace(
        trace_idx=trace_id, trace_source="Raw traces",
        metadata_df=metadata.copy(deep=True), peak_df=peaks.normalize_peak_df(frame, metadata),
        peak_fit_df=pd.DataFrame(), default_colors=["green", "red", "blue", "yellow"],
        load_trace=lambda _: trace,
    )


@pytest.mark.parametrize("dataset", ["cut+filtered", None, ""])
def test_legacy_source_matching_preserves_saved_data(dataset):
    legacy = pd.DataFrame({
        "trace_id": [3], "peak_id": [0], "peak_position": [117],
        "left_index": [89], "right_index": [145],
        "Dataset": [dataset], "modified_tab4": ["Original"],
    })
    original = legacy.copy(deep=True)
    normalized = peaks.normalize_peak_df(legacy)
    assert peaks.peak_dataset_mask(normalized, "Raw traces").tolist() == [True]
    assert peaks.peak_dataset_mask(normalized, "filter_a").tolist() == [False]
    pd.testing.assert_frame_equal(legacy, original)
    assert normalized.at[0, "peak_position"] == 117
    assert normalized.at[0, "edit_status"] == "scipy.find_peaks"


def test_named_denoised_sources_stay_separate():
    frame = pd.DataFrame({"Dataset": ["cut+filtered", "Raw traces", "filter_a", "filter_b", None]})
    assert peaks.peak_dataset_mask(frame, "Raw traces").tolist() == [True, True, False, False, True]
    assert peaks.peak_dataset_mask(frame, "filter_a").tolist() == [False, False, True, False, False]
    without_dataset = frame.drop(columns="Dataset")
    assert peaks.peak_dataset_mask(without_dataset, "Raw traces").all()
    assert not peaks.peak_dataset_mask(without_dataset, "filter_a").any()


@pytest.mark.parametrize("cut_start", [252, np.nan, None])
def test_both_tabs_use_saved_cut_origin_without_changing_it(qapp, cut_start):
    metadata = pd.DataFrame({"start": [241], "stop": [500], "cut_start": [cut_start]}, index=[3])
    offset = 252 if pd.notna(cut_start) else 241
    frame = peaks.normalize_peak_df(pd.DataFrame({
        "trace_id": [3], "peak_id": [0], "peak_position": [117],
        "left_index": [89], "right_index": [145],
        "Dataset": ["cut+filtered"], "modified_tab4": ["Original"],
    }))
    trace = -np.ones(700)
    view = marker_view(frame, metadata, trace, 3)
    SingleEventViewer.load_data(view)
    assert not hasattr(view, "offset")
    assert [point["pos"][0] for point in view.data_list[2:]] == [89 + offset, 145 + offset]
    assert len(SingleEventViewer._current_peak_rows(view)) == 1
    pd.testing.assert_frame_equal(view.metadata_df, metadata)
    pd.testing.assert_frame_equal(view.peak_df, peaks.normalize_peak_df(frame, metadata))
    axes = RecordingAxes()
    ClassVisualizer.color_peaks(view, trace, 3, axes)
    np.testing.assert_array_equal(axes.fills[0][0], np.arange(89 + offset, 146 + offset))
    # Revisiting the event must not add the offset again.
    SingleEventViewer.load_data(view)
    assert view.data_list[2]["pos"][0] == 89 + offset


def test_bulk_update_uses_cut_start_and_leaves_other_sources_untouched(qtbot):
    trace = -np.ones(100)
    trace[42] = -5
    frame = peaks.normalize_peak_df(pd.DataFrame({
        "trace_id": [3.0, 3.0], "peak_id": [0, 0], "peak_position": [12, 80],
        "left_index": [10, 75], "right_index": [20, 90],
        "Dataset": ["cut+filtered", "filter_a"], "modified_tab4": ["Original", "Original"],
    }))
    view = QWidget()
    qtbot.addWidget(view)
    view.peak_df = frame
    view.trace_source = "Raw traces"
    view.metadata_df = pd.DataFrame({"category": [0], "cut_start": [30], "start": [25]}, index=[3])
    view.parent = SimpleNamespace(sample_rate_khz=1000,
                                  load_raw_traces=lambda **kw: {"trace_3": trace})
    view.warning = lambda message: pytest.fail(message)
    view.display_traces = lambda: None
    other = frame.loc[1].copy()
    for _ in range(2):
        assert ClassVisualizer.recalculate(view, metadata=False, peak_values=True)
        assert view.peak_df.at[0, "peak_position"] == 12
        assert view.peak_df.at[0, "peak_position_abs"] == 42
        assert view.peak_df.at[0, "peak_heights"] == 5
        pd.testing.assert_series_equal(view.peak_df.loc[1, other.index], other)


@pytest.mark.parametrize("status,position,height,expected", [
    ("Shifted", -28, -5, 12),
    ("Added", -28, 5, 12),
    ("Original", -28, -5, -28),
    ("Shifted", -27, -5, -27),
    ("Shifted", -28, -4, -28),
    ("Shifted", 12, -5, 12),
])
def test_legacy_position_repair_requires_verified_error(tmp_path, status, position, height, expected):
    path = tmp_path / "legacy_editor.h5"
    raw = -np.ones(100)
    raw[42] = -5
    with tb.open_file(path, "w") as hdf_file:
        hdf_file.create_group("/", "trace_data")
        hdf_file.create_group("/trace_data", "raw_traces")
        hdf_file.create_array("/trace_data/raw_traces", "trace_3", raw)
    frame = pd.DataFrame({
        "trace_id": [3], "peak_id": [0], "peak_position": [position],
        "peak_heights": [height], "left_index": [10], "right_index": [20],
        "modified_tab4": [status], "Dataset": ["cut+filtered"],
    })
    with pd.HDFStore(path, "a") as store:
        store.put("/trace_metadata/trace_metadata_table", pd.DataFrame({
            "cut_start": [30], "start": [25],
        }, index=[3]))
        store.put("/peak_data/legacy", frame)
    original_bytes = path.read_bytes()
    with pd.HDFStore(path, "r") as store:
        normalized = peaks.normalize_saved_peak_df(store, store["/peak_data/legacy"])
    assert normalized.at[0, "peak_position"] == expected
    assert normalized.at[0, "peak_position_abs"] == expected + 30
    assert normalized.at[0, "l_index_abs"] == 40
    assert normalized.at[0, "r_index_abs"] == 50
    assert normalized.at[0, "left_index"] == 10
    assert normalized.at[0, "right_index"] == 20
    assert normalized.at[0, "peak_heights"] == height
    assert path.read_bytes() == original_bytes


def test_legacy_repair_skips_missing_trace_and_metadata(tmp_path):
    path = tmp_path / "incomplete.h5"
    frame = pd.DataFrame({
        "trace_id": [3], "peak_id": [0], "peak_position": [-18],
        "peak_heights": [-5], "left_index": [10], "right_index": [20],
        "modified_tab4": ["Shifted"],
    })
    with pd.HDFStore(path, "w") as store:
        store.put("/peak_data/legacy", frame)
        assert peaks.normalize_saved_peak_df(store, frame).at[0, "peak_position"] == -18
        store.put("/trace_metadata/trace_metadata_table", pd.DataFrame({"cut_start": [30]}, index=[3]))
        assert peaks.normalize_saved_peak_df(store, frame).at[0, "peak_position"] == -18


def test_paired_hdf_tables_load_and_plot_identically(app, legacy_hdf_path, monkeypatch):
    app.hdf_filepath = str(legacy_hdf_path)
    parent = QWidget()
    parent.parent = app
    parent.metadata_df = app.load_metadata_df()
    dialog = peaks.LoadPeaksDialog(parent)
    monkeypatch.setattr(peaks.QMessageBox, "information", lambda *args: None)
    warnings = []
    monkeypatch.setattr(peaks.QMessageBox, "warning", lambda *args: warnings.append(args))
    assert dialog.run() == "Load2"
    assert not warnings
    results = []
    for name in ("peak_compat_legacy", "peak_compat_current"):
        assert dialog.load_df(name)
        frame = parent.peak_df.copy(deep=True)
        assert len(frame) == 21
        assert peaks.peak_dataset_mask(frame, "Raw traces").all()
        markers, fills = [], []
        for trace_id in frame.trace_id.unique():
            trace = app.load_raw_traces(mode="single", ids=[int(trace_id)])
            view = marker_view(frame, parent.metadata_df, trace, int(trace_id))
            SingleEventViewer.load_data(view)
            axes = RecordingAxes()
            ClassVisualizer.color_peaks(view, trace, int(trace_id), axes)
            assert len(axes.fills) == len(view.peak_indices)
            markers.extend(point["pos"] for point in view.data_list[2:])
            fills.extend(axes.fills)
        results.append((frame, markers, fills))
    old, new = results
    pd.testing.assert_frame_equal(old[0].drop(columns="Dataset"), new[0].drop(columns="Dataset"), check_dtype=False)
    np.testing.assert_array_equal(old[1], new[1])
    for old_fill, new_fill in zip(old[2], new[2]):
        for old_values, new_values in zip(old_fill, new_fill):
            np.testing.assert_array_equal(old_values, new_values)
    assert len(old[2]) == 21


def test_peak_save_reload_keeps_legacy_coordinates_and_provenance(app, legacy_hdf_path, tmp_path):
    path = tmp_path / "save_roundtrip.h5"
    path.write_bytes(legacy_hdf_path.read_bytes())
    app.hdf_filepath = str(path)
    with pd.HDFStore(path, "r") as store:
        frame = peaks.normalize_saved_peak_df(store, store["/peak_data/peak_compat_legacy"])
    app.plot3 = SimpleNamespace(peak_df=frame, peak_fit_df=pd.DataFrame())
    app.current_tab = 3
    assert app.save_peak_df(name="roundtrip")
    with pd.HDFStore(path, "r") as store:
        for column in ("trace_id", "peak_id", "peak_position"):
            assert store["/peak_data/roundtrip"][column].dtype == np.dtype("int64")
    parent = QWidget()
    parent.parent = app
    reloaded, _, _ = peaks.LoadPeaksDialog(parent)._read_df("roundtrip")
    pd.testing.assert_frame_equal(reloaded, frame, check_dtype=False)
    assert peaks.peak_dataset_mask(reloaded, "Raw traces").all()
    app.hdf_filepath = None


def test_bigaussian_fit_uses_full_event_coordinates_without_migration():
    frame, fits, overlay = peaks.fit_bigaussian_trace(
        -0.2 + 0.001 * np.arange(150) - np.exp(-0.5 * ((np.arange(150) - 80) / 8) ** 2),
        3, "Raw traces", n_peaks=1, prominence=0.1, core_bounds=(20, 130),
        baseline_override=(0.001, -0.2),
    )
    metadata = pd.DataFrame({"cut_start": [30]}, index=[3])
    normalized = peaks.normalize_peak_df(frame, metadata)
    pd.testing.assert_frame_equal(normalized, frame)
    assert not any(column.endswith("_abs") for column in normalized)
    assert normalized.at[0, "peak_position"] == 80
    assert fits.at[0, "core_start"] == 20
    assert fits.at[0, "core_end"] == 130
    np.testing.assert_allclose(overlay["baseline"], 0.001 * overlay["x"] - 0.2)


def test_historical_float_peak_table_loads_with_integer_ids_and_positions(app, legacy_hdf_path):
    app.hdf_filepath = str(legacy_hdf_path)
    parent = QWidget()
    parent.parent = app
    with pd.HDFStore(legacy_hdf_path, "r") as store:
        historical = store["/peak_data/peak_df_2"]
    frame, _, _ = peaks.LoadPeaksDialog(parent)._read_df("peak_df_2")
    for column in ("trace_id", "peak_id", "peak_position"):
        assert pd.api.types.is_integer_dtype(frame[column])
        np.testing.assert_array_equal(frame[column], historical[column])


def test_dragged_fit_apex_keeps_integer_position_and_fractional_centre():
    frame, fits, _ = peaks.fit_bigaussian_trace(
        -np.exp(-0.5 * ((np.arange(100) - 50) / 8) ** 2),
        3, "Raw traces", n_peaks=1, prominence=0.1, core_mode="Full trace",
    )
    view = SimpleNamespace(
        bigaussian_drag={"kind": "peak_apex", "peak_index": 0, "handle_index": 0},
        custom_vb=SimpleNamespace(mapSceneToView=lambda _: SimpleNamespace(x=lambda: 80.75, y=lambda: -1.0)),
        bigaussian_working_fit=fits.iloc[0].copy(), bigaussian_working_peaks=frame,
        parent=SimpleNamespace(sample_rate_khz=1000), bigaussian_handle_spots=[{}],
        bigaussian_handle_item=SimpleNamespace(setData=lambda **kwargs: None),
    )
    SingleEventViewer.on_bigaussian_handle_moved(view, None)
    assert pd.api.types.is_integer_dtype(view.bigaussian_working_peaks["peak_position"])
    assert view.bigaussian_working_peaks.at[0, "peak_position"] == 81
    assert view.bigaussian_working_peaks.at[0, "fit_center"] == 80.75
