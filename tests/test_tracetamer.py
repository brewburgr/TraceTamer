"""Focused regression tests for the current TraceTamer implementation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PyQt6.QtCore import QThread

import main
import denoise
import tab2_pyqtgraph
from main import App
from tab2_pyqtgraph import (
    EmbeddingWorker,
    TraceVisualizerPyQtGraph,
    available_embedding_methods,
)


@pytest.fixture
def app(qtbot):
    window = App()
    qtbot.addWidget(window)
    return window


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
    assert app.plot1.btn_load_data_numpy.text() == "Load Data (NPZ/NPY)"
    assert app.plot1.btn_process.text() == "Pre-process data"
    assert "Calculate timestamps" in app.plot1.btn_timestamps.text()


def test_numpy_archive_loads_each_entry_as_a_trace(app, monkeypatch, tmp_path):
    archive_path = tmp_path / "traces.npz"
    traces = {
        "first": np.arange(4, dtype=float),
        "second": np.arange(6, dtype=float),
    }
    np.savez(archive_path, **traces)
    monkeypatch.setattr(
        "tab1_pyqtgraph.QFileDialog.getOpenFileName",
        lambda *args: (str(archive_path), "NumPy Archives (*.npz)"),
    )

    app.plot1.on_load_data_numpy_clicked()

    assert app.plot1.data_loaded
    assert app.plot1.numfiles == 2
    assert app.plot1.rawfilelengths == [4, 6]
    np.testing.assert_array_equal(app.plot1.raw_traces_mem[0], traces["first"])
    np.testing.assert_array_equal(app.plot1.raw_traces_mem[1], traces["second"])


@pytest.mark.parametrize("ragged", [False, True])
def test_numpy_array_loads_each_outer_entry_as_a_trace(
    app, monkeypatch, tmp_path, ragged
):
    archive_path = tmp_path / "traces.npy"
    expected = [
        np.arange(4, dtype=float),
        np.arange(6 if ragged else 4, dtype=float),
    ]
    stored = np.array(expected, dtype=object) if ragged else np.stack(expected)
    np.save(archive_path, stored)
    monkeypatch.setattr(
        "tab1_pyqtgraph.QFileDialog.getOpenFileName",
        lambda *args: (str(archive_path), "NumPy Files (*.npz *.npy)"),
    )

    app.plot1.on_load_data_numpy_clicked()

    assert app.plot1.data_loaded
    assert app.plot1.numfiles == 2
    assert app.plot1.rawfilelengths == [len(trace) for trace in expected]
    for actual, expected_trace in zip(app.plot1.raw_traces_mem, expected):
        np.testing.assert_array_equal(actual, expected_trace)


def test_save_hdf_reports_failure(app, monkeypatch):
    app.hdf_filepath = "unwritable.h5"
    messages = []
    monkeypatch.setattr(app, "warning", messages.append)

    class BrokenStore:
        def __init__(self, *args, **kwargs):
            raise OSError("cannot write")

    monkeypatch.setattr(main.pd, "HDFStore", BrokenStore)
    assert app.save_hdf() is False
    assert "cannot write" in messages[0]
    app.hdf_filepath = None


def test_embedding_worker_returns_result_without_blocking_gui(qtbot):
    class Estimator:
        def fit_transform(self, data):
            return data[:, :2] * 2

    thread = QThread()
    worker = EmbeddingWorker(Estimator(), np.arange(12).reshape(3, 4))
    worker.moveToThread(thread)
    thread.started.connect(worker.run)

    with qtbot.waitSignal(worker.finished, timeout=2000) as signal:
        thread.start()
    thread.quit()
    thread.wait(2000)

    np.testing.assert_array_equal(
        signal.args[0], np.array([[0, 2], [8, 10], [16, 18]])
    )


def test_cancelled_embedding_worker_discards_result():
    class Estimator:
        def fit_transform(self, data):
            return data

    worker = EmbeddingWorker(Estimator(), np.ones((2, 2)))
    worker.cancelled = True
    results = []
    worker.finished.connect(results.append)
    worker.run()
    assert results == [None]


def test_deleted_embedding_thread_is_treated_as_stopped(qtbot):
    holder = SimpleNamespace(embedding_thread=QThread(), embedding_worker=object())
    holder.embedding_thread.deleteLater()
    qtbot.wait(10)

    assert not TraceVisualizerPyQtGraph.embedding_is_running(holder)
    assert holder.embedding_thread is None
    assert holder.embedding_worker is None


@pytest.mark.parametrize(
    ("module", "package", "method_function", "optional", "fallback"),
    [
        (denoise, "pywt", denoise.available_filter_methods, "Stationary wavelet", "Bessel"),
        (tab2_pyqtgraph, "phate", available_embedding_methods, "PHATE", "t-SNE"),
    ],
)
def test_optional_methods_are_preferred_only_when_installed(
    monkeypatch, module, package, method_function, optional, fallback
):
    original_find_spec = module.importlib.util.find_spec

    def installed(name):
        if name == package:
            return object()
        return original_find_spec(name)

    monkeypatch.setattr(module.importlib.util, "find_spec", installed)
    assert method_function()[0] == optional

    monkeypatch.setattr(
        module.importlib.util,
        "find_spec",
        lambda name: None if name == package else original_find_spec(name),
    )
    methods = method_function()
    assert methods[0] == fallback
    assert optional not in methods


def test_embedding_result_reinserts_nan_rows():
    fake = SimpleNamespace(
        traces=np.ones((4, 5)),
        metadata_df=pd.DataFrame({"Mean event current (nA)": [1.0, 2.0, 3.0, 4.0]}),
        init_comboboxes=lambda **kwargs: None,
        update_scatterface=lambda **kwargs: None,
        current_embedding_label=lambda dimension: f"embedding dim{dimension}",
    )
    included = np.array([True, False, True, False])
    result = np.array([[1.0, 2.0], [3.0, 4.0]])

    TraceVisualizerPyQtGraph.compute_embedding(
        fake, result, "PCA", included, dimension_count=2
    )

    assert fake.embedding_result.shape == (4, 2)
    np.testing.assert_array_equal(fake.embedding_result[included], result)
    assert np.isnan(fake.embedding_result[~included]).all()


def test_embedding_result_rejects_wrong_shape():
    fake = SimpleNamespace(traces=np.ones((3, 4)))
    with pytest.raises(ValueError, match="Expected result shape"):
        TraceVisualizerPyQtGraph.compute_embedding(
            fake,
            np.ones((1, 2)),
            "PCA",
            np.array([True, False, True]),
            dimension_count=2,
        )
