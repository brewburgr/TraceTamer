import importlib.util
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PyQt6.QtCore import QThread

import tab2_pyqtgraph
from tab2_pyqtgraph import EmbeddingWorker, TraceVisualizerPyQtGraph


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
    assert app.plot2.lasso_mode_label.text() == (
        "Toggle interaction mode:\n"
        "multi-event selection/\n"
        "single-event selection/\n"
        "navigation (press F):"
    )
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

    assert tab2_pyqtgraph.available_embedding_methods() == ["t-SNE", "PCA"]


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
