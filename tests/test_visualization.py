import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PyQt6.QtCore import QThread

from tracetamer import tab2_pyqtgraph
from tracetamer.tab2_pyqtgraph import EmbeddingWorker, TraceVisualizerPyQtGraph


def _thread_stack_bytes():
    """The stack the calling thread actually has, straight from pthreads."""
    import ctypes
    import ctypes.util

    libc = ctypes.CDLL(ctypes.util.find_library("pthread") or "libc.dylib")
    libc.pthread_get_stacksize_np.restype = ctypes.c_size_t
    libc.pthread_self.restype = ctypes.c_void_p
    return libc.pthread_get_stacksize_np(ctypes.c_void_p(libc.pthread_self()))


@pytest.mark.skipif(not sys.platform.startswith("darwin"),
                    reason="pthread_get_stacksize_np is a macOS call")
def test_worker_threads_get_a_stack_the_jit_can_compile_on(qtbot):
    """A QThread's own default is far too small for numba to compile in.

    CPython asks for 16 MB for its threads; QThread takes the platform
    default, 512 KB on macOS and 1 MB on Windows. The first UMAP run compiles
    its kernels through numba's LLVM back end, which needs more than that and
    walks off the end of the stack -- killing the process on the guard page,
    with no exception to catch. Nothing here can assert against a crash, so
    assert the condition that prevents it.
    """
    from PyQt6.QtCore import QObject, pyqtSignal

    class Probe(QObject):
        measured = pyqtSignal(int)

        def run(self):
            self.measured.emit(_thread_stack_bytes())

    def stack_of(thread):
        probe = Probe()
        probe.moveToThread(thread)
        seen = []
        thread.started.connect(probe.run)
        probe.measured.connect(seen.append)
        probe.measured.connect(thread.quit)
        thread.start()
        qtbot.waitUntil(lambda: bool(seen), timeout=10000)
        thread.wait()
        return seen[0]

    bare = QThread()
    assert bare.stackSize() == 0, "a plain QThread asks for the platform default"
    assert stack_of(bare) < 2 * 1024 * 1024, (
        "precondition: the default really is too small to compile in"
    )

    sized = QThread()
    sized.setStackSize(tab2_pyqtgraph.WORKER_STACK_BYTES)
    assert stack_of(sized) >= tab2_pyqtgraph.WORKER_STACK_BYTES


def test_embedding_thread_reserves_that_stack_before_it_starts(app, legacy_hdf_path, qtbot,
                                                               monkeypatch):
    """The thread that runs UMAP is the one that has to carry the compiler."""
    app.hdf_filepath = str(legacy_hdf_path)
    app.init_tab2()
    panel = app.plot2
    panel.embedding_method_combo.setCurrentText("UMAP")
    panel.embedding_parameter_boxes[0].setText("5")
    panel.selected_only_check.setChecked(False)
    panel.traces = np.random.default_rng(0).normal(size=(len(panel.metadata_df), 12))
    warnings = []
    monkeypatch.setattr(panel, "warning", warnings.append)

    panel.run_embedding()
    assert warnings == []
    assert panel.embedding_thread.stackSize() == tab2_pyqtgraph.WORKER_STACK_BYTES
    qtbot.waitUntil(lambda: not panel.embedding_is_running(), timeout=180000)
    panel.discard_current_embedding()


def test_clustering_thread_reserves_that_stack_too(app, legacy_hdf_path, qtbot, monkeypatch):
    """Clustering takes whichever estimator is chosen, so it needs it as well.

    Only the step that writes the categories back is stubbed out, because the
    analysis file this fixture points at is checked in. Letting the rest of
    `clustering_finished` run matters: it is what shuts the thread down, and a
    QThread still running when its parent is destroyed aborts the process.
    """
    app.hdf_filepath = str(legacy_hdf_path)
    app.init_tab2()
    panel = app.plot2
    rows = len(panel.metadata_df)
    panel.dataset_lowdim1 = np.random.default_rng(1).normal(size=rows)
    panel.dataset_lowdim2 = np.random.default_rng(2).normal(size=rows)
    warnings = []
    monkeypatch.setattr(panel, "warning", warnings.append)
    applied = []
    monkeypatch.setattr(panel, "apply_clustering_result", applied.append)

    panel.run_clustering()
    if warnings:
        pytest.skip(f"clustering unavailable in this fixture: {warnings[0]}")
    assert panel.clustering_thread.stackSize() == tab2_pyqtgraph.WORKER_STACK_BYTES
    qtbot.waitUntil(lambda: not panel.clustering_is_running(), timeout=60000)
    assert applied, "the worker should have produced labels"


def test_legacy_hdf_initializes_current_tab2(app, legacy_hdf_path):
    app.hdf_filepath = str(legacy_hdf_path)

    app.init_tab2()

    assert app.plot2.initialized
    assert app.plot2.metadata_df.shape[0] == 10
    assert app.plot2.traces.shape == (10, 2057)
    assert app.plot2.dim1_combo.count() > 0
    assert app.plot2.dim2_combo.count() > 0
    assert app.plot2.embedding_method_combo.currentText() == "t-SNE"
    assert app.plot2.btn_run_method.text() == "Run t-SNE"
    assert app.plot2.lrtext_label.text() == "Learning rate:"
    assert app.plot2.lasso_mode_label.text() == "Interaction mode (F):"
    assert app.plot2.btn_lasso.text() == "Navigation"


def test_interaction_button_uses_descriptive_mode_names(app, legacy_hdf_path):
    app.hdf_filepath = str(legacy_hdf_path)
    app.init_tab2()

    expected = [
        (1, "Multi-event selection"),
        (2, "Single-event selection"),
        (0, "Navigation"),
    ]
    for mode, button_text in expected:
        app.plot2.toggle_interaction_mode()
        assert app.plot2.interaction_mode == mode
        assert app.plot2.btn_lasso.text() == button_text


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


def test_embedding_methods_fall_back_when_phate_is_unavailable(monkeypatch):
    original_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        tab2_pyqtgraph.importlib.util,
        "find_spec",
        lambda name: None if name == "phate" else original_find_spec(name),
    )

    assert tab2_pyqtgraph.available_embedding_methods() == ["t-SNE", "UMAP", "Isomap", "PCA"]


@pytest.mark.parametrize("neighbours,min_dist", [("1", "0.1"), ("10", "0.1"), ("5", "-0.1"), ("5", "1.1"), ("5", "nan")])
def test_umap_rejects_invalid_parameters(neighbours, min_dist):
    values = [neighbours, min_dist, "euclidean"]
    fake = SimpleNamespace(embedding_parameter_boxes=[SimpleNamespace(text=lambda v=v: v) for v in values])
    with pytest.raises(ValueError):
        TraceVisualizerPyQtGraph.create_embedding_estimator(fake, "UMAP", 10, 2)


def test_umap_worker_preserves_excluded_rows_and_metadata(app, legacy_hdf_path, qtbot, monkeypatch):
    app.hdf_filepath = str(legacy_hdf_path)
    app.init_tab2()
    panel = app.plot2
    panel.embedding_method_combo.setCurrentText("UMAP")
    assert [label.text() for label in panel.embedding_parameter_labels] == [
        "Neighbours:", "Minimum distance:", "Metric:"
    ]
    assert [box.text() for box in panel.embedding_parameter_boxes] == ["15", "0.1", "euclidean"]
    panel.embedding_parameter_boxes[0].setText("5")
    panel.selected_only_check.setChecked(False)
    panel.traces = np.random.default_rng(42).normal(size=(len(panel.metadata_df), 12))
    panel.traces[-1] = np.nan
    original_metadata = panel.metadata_df.copy(deep=True)
    warnings = []
    monkeypatch.setattr(panel, "warning", warnings.append)
    panel.run_embedding()
    qtbot.waitUntil(lambda: not panel.embedding_is_running(), timeout=180000)

    assert len(warnings) == 1 and "1 selected event(s)" in warnings[0]
    assert panel.current_embedding_method == "UMAP"
    assert panel.embedding_result.shape == (len(original_metadata), 2)
    assert np.isfinite(panel.embedding_result[:-1]).all()
    assert np.isnan(panel.embedding_result[-1]).all()
    assert panel.labeldim1 == "current UMAP dim1"
    pd.testing.assert_frame_equal(panel.metadata_df, original_metadata)
    panel.discard_current_embedding()


@pytest.mark.parametrize("solver", ["auto", "arpack", "dense"])
def test_isomap_uses_legacy_controls_and_embeds_curved_data(solver):
    fake = SimpleNamespace(
        embedding_parameter_boxes=[
            SimpleNamespace(text=lambda: "5"),
            SimpleNamespace(text=lambda: "manhattan"),
            SimpleNamespace(text=lambda: solver),
        ]
    )
    angles = np.linspace(0, np.pi, 30)
    data = np.column_stack((np.cos(angles), np.sin(angles), angles / 10))

    estimator = TraceVisualizerPyQtGraph.create_embedding_estimator(
        fake, "Isomap", len(data), 2
    )
    result = estimator.fit_transform(data)

    assert estimator.n_neighbors == 5
    assert estimator.metric == "manhattan"
    assert estimator.eigen_solver == solver
    assert result.shape == (len(data), 2)
    assert np.isfinite(result).all()
    assert estimator.reconstruction_error() >= 0


@pytest.mark.parametrize("neighbours", ["0", "10", "-1"])
def test_isomap_rejects_neighbour_counts_outside_selected_events(neighbours):
    fake = SimpleNamespace(
        embedding_parameter_boxes=[
            SimpleNamespace(text=lambda: neighbours),
            SimpleNamespace(text=lambda: "euclidean"),
            SimpleNamespace(text=lambda: "auto"),
        ]
    )
    with pytest.raises(ValueError, match="Neighbours must be between 1 and 9"):
        TraceVisualizerPyQtGraph.create_embedding_estimator(fake, "Isomap", 10, 2)


def test_isomap_panel_shows_three_legacy_controls(app, legacy_hdf_path):
    app.hdf_filepath = str(legacy_hdf_path)
    app.init_tab2()
    panel = app.plot2

    panel.embedding_method_combo.setCurrentText("Isomap")

    assert [label.text() for label in panel.embedding_parameter_labels] == [
        "Neighbours:", "Metric:", "Eigen solver:"
    ]
    assert [box.text() for box in panel.embedding_parameter_boxes] == [
        "5", "minkowski", "auto"
    ]
    assert panel.btn_run_method.text() == "Run Isomap"


def test_isomap_worker_preserves_excluded_rows_and_metadata(
    app, legacy_hdf_path, qtbot, monkeypatch
):
    app.hdf_filepath = str(legacy_hdf_path)
    app.init_tab2()
    panel = app.plot2
    panel.embedding_method_combo.setCurrentText("Isomap")
    panel.selected_only_check.setChecked(False)
    angles = np.linspace(0, np.pi, len(panel.metadata_df))
    panel.traces = np.column_stack((np.cos(angles), np.sin(angles), angles / 10))
    panel.traces[-1] = np.nan
    metadata_before = panel.metadata_df.copy(deep=True)
    warnings = []
    monkeypatch.setattr(panel, "warning", warnings.append)

    panel.run_embedding()
    qtbot.waitUntil(lambda: panel.embedding_thread is None, timeout=10000)

    assert len(warnings) == 1 and "1 selected event(s)" in warnings[0]
    assert panel.current_embedding_method == "Isomap"
    assert panel.embedding_result.shape == (len(metadata_before), 2)
    assert np.isfinite(panel.embedding_result[:-1]).all()
    assert np.isnan(panel.embedding_result[-1]).all()
    assert panel.btn_run_method.isEnabledTo(panel)
    pd.testing.assert_frame_equal(panel.metadata_df, metadata_before)


def test_embedding_result_reinserts_nan_rows():
    fake = SimpleNamespace(
        traces=np.ones((4, 5)),
        metadata_df=pd.DataFrame(
            {"Mean event current (nA)": [1.0, 2.0, 3.0, 4.0]}
        ),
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


def test_custom_weighting_changes_only_requested_columns():
    fake = SimpleNamespace(
        custom_weighting_check=SimpleNamespace(isChecked=lambda: True),
        weighting_start_box=SimpleNamespace(text=lambda: "1"),
        weighting_width_box=SimpleNamespace(text=lambda: "2"),
        weighting_factor_box=SimpleNamespace(text=lambda: "3"),
    )
    data = np.ones((2, 5))

    weighted = TraceVisualizerPyQtGraph.apply_custom_weighting(fake, data)

    np.testing.assert_array_equal(weighted[:, 1:3], 3)
    np.testing.assert_array_equal(weighted[:, [0, 3, 4]], 1)
    np.testing.assert_array_equal(data, 1)
