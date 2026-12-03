"""Timing, sparse-page redraws and immediate saves from the repair list."""
from datetime import datetime, timedelta
from types import MethodType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tables as tb
from matplotlib.figure import Figure

from tracetamer import peaks, tab0_pyqtgraph, tab2_pyqtgraph
from tracetamer.extractor_utils import abf_reader
from tracetamer.extractor_utils.traces import traces_manager_from_filelist
from tracetamer.tab3_pyqtgraph import ClassVisualizer


def test_abf_headers_and_sweep_gaps_feed_internal_timestamps(monkeypatch):
    start = datetime(2025, 7, 7, 12)
    def header(path):
        return SimpleNamespace(
            abfDateTime=start + timedelta(seconds=30 if path == 'b.abf' else 0),
            channelList=[0], adcUnits=['nA'], sweepCount=2, sweepList=[0, 1],
            dataSecPerPoint=1e-4, sweepIntervalSec=5.,
        )
    monkeypatch.setattr(abf_reader, 'open_abf', header)
    manager = traces_manager_from_filelist(['a.abf', 'b.abf'], lazy=True)
    assert [trace.experiment_time_offset for trace in manager] == [0., 5., 30., 35.]
    assert all(not trace.is_loaded for trace in manager)
    assert all(trace.time_increment == 1e-4 for trace in manager)


def test_measurement_date_uses_earlier_file_time_and_survives_hdf(app, monkeypatch, tmp_path):
    view = app.plot0
    view._measurement_source = 'first.abf'
    monkeypatch.setattr(tab0_pyqtgraph.os, 'stat', lambda path: SimpleNamespace(
        st_mtime=1700000000., st_birthtime=1700000200.))
    date = view.measurement_start_date()
    assert datetime.fromisoformat(date).timestamp() == 1700000000.
    monkeypatch.undo()
    path = tmp_path / 'dated.h5'
    app.create_hdf(custom_path=str(path))
    app.plot1.Measurement_start_date = date
    assert app.save_hdf()
    with tb.open_file(path) as hdf:
        attrs = hdf.root.program_attributes._v_attrs
        assert attrs.Measurement_start_date == date
        assert attrs.CreationDate != date
    monkeypatch.setattr(app.plot1, 'plot_allpoints_histogram', lambda **kwargs: None)
    app.plot1.import_hdf_data()
    assert app.plot1.Measurement_start_date == date
    app.plot1.raw_traces_mem = [np.zeros(50)]
    app.plot1.rawfilelengths = [50]
    app.plot1.on_traces_loaded()
    assert app.plot1.Measurement_start_date is None


def test_sparse_subplot_cells_are_created_when_returning_to_a_full_page():
    fig = Figure()
    no = SimpleNamespace(isChecked=lambda: False)
    view = SimpleNamespace(
        fig=fig, ax0=fig.add_subplot(), sqrtnum_traces_to_show=2,
        axcontainer=np.full((2, 2), None, dtype=object), countcap=1,
        dna_level_checkbox=no, same_scale_checkbox=no, same_scale_x_checkbox=no,
        shade_duration_checkbox=no, color_peaks_checkbox=no, current_category=0,
        indices_to_display=list(range(4)), traces_to_display=[np.zeros(8)] * 4,
        metadata_df=pd.DataFrame(index=range(4)), parent=SimpleNamespace(selected=[]),
        plot_trace=lambda *args, **kwargs: None,
    )
    view.create_single_subplot = MethodType(ClassVisualizer.create_single_subplot, view)
    ClassVisualizer.create_subplots(view, replot_only=True)
    assert len(fig.axes) == 2
    view.countcap = 4
    ClassVisualizer.create_subplots(view, replot_only=True)
    assert len(fig.axes) == 5
    ClassVisualizer.create_subplots(view, replot_only=True)
    assert len(fig.axes) == 5


@pytest.fixture(params=[False, True], ids=['protected', 'session'])
def peak_view(app, legacy_hdf_path, tmp_path, monkeypatch, request):
    path = tmp_path / 'edited.h5'
    path.write_bytes(legacy_hdf_path.read_bytes())
    app.hdf_filepath = str(path)
    frame = peaks.normalize_peak_df(pd.DataFrame({
        'trace_id': [0], 'peak_id': [7], 'peak_position': [30],
        'left_index': [20], 'right_index': [40], 'peak_heights': [0.1],
        'Dataset': ['Raw traces'], 'edit_status': ['scipy.find_peaks'],
    }))
    with pd.HDFStore(path, 'a') as store:
        store.put('/peak_data/repair', peaks.prepare_peak_df_for_hdf(frame), format='table')
    if request.param:
        assert app.start_hdf_session(path)
    app.plot3 = SimpleNamespace(peak_df_name='repair', current_category=0)
    app.current_tab = 4
    app.init_tab4()
    view = app.plot4
    monkeypatch.setattr(view, 'warning', lambda msg: pytest.fail(msg))
    yield view
    app.hdf_filepath = None


def test_tab4_noncontiguous_peak_ids_save_and_can_be_edited_twice(peak_view):
    view = peak_view
    for shift in [1, 2]:
        marker = view.data_list[2]
        pos = int(marker['pos'][0]) + shift
        marker['pos'] = (pos, view.y[pos])
        marker['data']['modified'] = True
        assert view.parent.save_hdf()
        with pd.HDFStore(view.parent.hdf_filepath, 'r') as store:
            saved = store['/peak_data/repair']
        assert len(saved) == 1
        assert saved.iloc[0]['l_index_abs'] == pos
        assert saved.iloc[0]['left_index'] == pos - peaks.trace_cut_start(view.metadata_df, view.trace_idx)
        assert saved.iloc[0]['edit_status'] == 'Shifted in Tab4'


def test_deleting_last_peak_round_trips_an_empty_analysis(peak_view):
    view = peak_view
    view.remove_peak(2)
    assert view.parent.save_hdf()
    assert len(view.scatter_plot.points()) == len(view.data_list) == 2
    with pd.HDFStore(view.parent.hdf_filepath, 'r') as store:
        assert store['/peak_data/repair'].empty
        assert peaks.load_peak_attributes(store, 'repair')['plot_slope'] is False
    view.load_dfs()
    assert view.peak_df.empty


def test_tab4_category_assignment_commits_peak_edits(peak_view):
    view = peak_view
    marker = view.data_list[2]
    pos = int(marker['pos'][0]) + 1
    marker['pos'] = (pos, view.y[pos])
    marker['data']['modified'] = True
    view.assign_current_event_category(10)
    assert view.metadata_df.at[0, 'category'] == 10
    assert view.peak_df.iloc[0]['l_index_abs'] == pos
    assert view.peak_df.iloc[0]['left_index'] == pos - peaks.trace_cut_start(view.metadata_df, view.trace_idx)
    assert view.parent.save_hdf()
    assert view.parent.load_metadata_df().at[0, 'category'] == 10


@pytest.mark.parametrize('save_ok', [True, False])
def test_embedding_save_persists_immediately_or_retains_result(app, legacy_hdf_path, tmp_path, monkeypatch, save_ok):
    path = tmp_path / 'embedding.h5'
    path.write_bytes(legacy_hdf_path.read_bytes())
    app.hdf_filepath = str(path)
    app.init_tab2()
    app.current_tab = 2
    view = app.plot2
    result = np.arange(len(view.metadata_df) * 2, dtype=float).reshape(-1, 2)
    result[-1] = np.nan
    view.compute_embedding(result[:-1], 'PCA', np.arange(len(result)) < len(result) - 1, 2)
    monkeypatch.setattr(tab2_pyqtgraph.QInputDialog, 'getText', lambda *a, **kw: ('saved', True))
    if not save_ok:
        monkeypatch.setattr(app, 'save_hdf', lambda: False)
    assert view.save_current_embedding() is save_ok
    assert hasattr(view, 'embedding_result') is (not save_ok)
    with pd.HDFStore(path, 'r') as store:
        metadata = store['/trace_metadata/trace_metadata_table']
    if save_ok:
        np.testing.assert_allclose(metadata[['saved dim1', 'saved dim2']], result, equal_nan=True)
    else:
        assert 'saved dim1' not in metadata and 'saved dim1' not in view.metadata_df
    app.hdf_filepath = None
