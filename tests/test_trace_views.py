from types import SimpleNamespace

import h5py
import numpy as np

from tracetamer.tab3_pyqtgraph import ClassVisualizer
from tracetamer.tab4_singletrace import SingleEventViewer


def test_tab3_raw_source_uses_numeric_trace_order(app, legacy_hdf_path):
    app.hdf_filepath = str(legacy_hdf_path)
    view = SimpleNamespace(parent=app)

    traces = ClassVisualizer.load_trace_source(view, "Raw traces")

    assert list(traces) == [f"trace_{index}" for index in range(10)]
    assert len(traces["trace_9"]) == 12646


def test_tab3_last_page_jumps_to_final_non_empty_page():
    calls = []
    focus_calls = []
    view = SimpleNamespace(
        sqrtnum_traces_to_show=4,
        total_traces=34,
        traceoffset=0,
        current_page=0,
        display_traces=lambda **kwargs: calls.append(kwargs),
        canvas=SimpleNamespace(setFocus=lambda: focus_calls.append(True)),
    )

    ClassVisualizer.last_page(view, None)

    assert view.current_page == 2
    assert calls == [{"replot_only": True}]
    assert focus_calls == [True]


def test_tab4_raw_source_requests_only_the_selected_trace():
    calls = []

    def load_raw_traces(mode, ids):
        calls.append((mode, ids))
        return np.arange(5)

    view = SimpleNamespace(
        trace_source="Raw traces",
        parent=SimpleNamespace(load_raw_traces=load_raw_traces),
    )

    trace = SingleEventViewer.load_trace(view, 3)

    np.testing.assert_array_equal(trace, np.arange(5))
    assert calls == [("single", [3])]


def test_tab4_loads_a_named_denoised_trace_on_demand(tmp_path):
    path = tmp_path / "analysis.h5"
    expected = np.linspace(0.0, -0.2, 7)
    with h5py.File(path, mode="w") as hdf_file:
        group = hdf_file.require_group("/trace_data/denoised_traces/filter_a")
        group.create_dataset("trace_4", data=expected)
    view = SimpleNamespace(
        trace_source="filter_a",
        parent=SimpleNamespace(hdf_filepath=str(path)),
    )

    trace = SingleEventViewer.load_trace(view, 4)

    np.testing.assert_array_equal(trace, expected)
