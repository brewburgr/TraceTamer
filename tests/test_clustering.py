"""Clustering current plot coordinates through the existing category framework."""

from threading import Event
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tables as tb
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import QMessageBox

from tracetamer import main
from tracetamer import tab2_pyqtgraph as tab2


@pytest.fixture
def clustered_view(app, legacy_hdf_path, tmp_path, monkeypatch):
    path = tmp_path / "clustering.h5"
    path.write_bytes(legacy_hdf_path.read_bytes())
    with pd.HDFStore(path, mode="a") as store:
        metadata = store["/trace_metadata/trace_metadata_table"]
        metadata["category"] = [0] * 6 + [3] * 3 + [11]
        metadata["Event duration (us)"] = [0, .02, .04, 5, 5.02, 5.04, 10, 10.02, 10.04, np.nan]
        metadata["Mean event current (nA)"] = [0, .01, -.01, 5, 5.01, 4.99, 0, .01, -.01, np.nan]
        store.put("/trace_metadata/trace_metadata_table", metadata, format="table", data_columns=True)
    with tb.open_file(path, mode="r+") as hdf:
        hdf.root.program_attributes.active_categories.cat_3._v_attrs.active = False
    app.hdf_filepath = str(path)
    app.unlock_tabs()
    app.init_tab2()
    view = app.plot2
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    view.test_warnings = warnings
    yield view
    if view.clustering_is_running():
        view.cancel_clustering()
        view.clustering_thread.quit()
        view.clustering_thread.wait(5000)
    app.hdf_filepath = None


def run_and_wait(view, qtbot):
    view.run_clustering()
    qtbot.waitUntil(lambda: getattr(view, "clustering_thread", None) is None, timeout=10000)


@pytest.mark.parametrize("method", ["DBSCAN", "HDBSCAN", "KMeans"])
def test_algorithms_assign_only_checked_categories_and_save_normally(clustered_view, qtbot, method):
    view = clustered_view
    before = view.metadata_df.copy(deep=True)
    view.clustering_method_combo.setCurrentText(method)
    view.clustering_count_box.setValue(3 if method != "KMeans" else 2)
    if method == "DBSCAN":
        view.clustering_parameter_boxes[1].setText("3")
    if method == "HDBSCAN":
        view.clustering_parameter_boxes[0].setText("2")
        view.clustering_parameter_boxes[1].setText("2")
    run_and_wait(view, qtbot)
    assert not view.test_warnings
    assert set(view.metadata_df.loc[:5, "category"]) == {1, 2}
    pd.testing.assert_frame_equal(view.metadata_df.loc[6:], before.loc[6:])
    pd.testing.assert_frame_equal(view.metadata_df.drop(columns="category"), before.drop(columns="category"))
    names = {number: name for number, name, active in view.parent.get_categories()}
    assert names[1] == f"1: {method.lower()}_1"
    assert names[2] == f"2: {method.lower()}_2"
    if method != "KMeans":
        # Both test clusters fit: cleanup removes the empty trash category.
        assert 9 not in names
    # Like manual assignments, event metadata is saved by the normal save path.
    view.parent.current_tab = 2
    assert view.parent.save_hdf()
    reloaded = view.parent.load_metadata_df()
    np.testing.assert_array_equal(reloaded["category"], view.metadata_df["category"])
    with tb.open_file(view.parent.hdf_filepath) as hdf:
        assert not any("clustering" in name for name in hdf.root.program_attributes._v_attrs._f_list("user"))


@pytest.mark.parametrize("method", ["DBSCAN", "HDBSCAN"])
def test_density_cap_keeps_largest_clusters_and_uses_last_free_slot_for_trash(method):
    labels = np.array([0, 0, 1, 1, 1, 1, 2, -1])
    assigned, names = tab2.clustering_category_plan(labels, method, [2, 4, 7, 9], 3)
    np.testing.assert_array_equal(assigned, [4, 4, 2, 2, 2, 2, 9, 9])
    assert set(names) == {2, 4, 9}
    assert names[9] == f"{method.lower()}_trash"
    assigned, names = tab2.clustering_category_plan(labels, method, [2, 4, 7, 9], 1)
    assert (assigned == 9).all() and set(names) == {9}


def test_capacity_tracks_assignments_and_all_mode(clustered_view):
    view = clustered_view
    assert view.clustering_selected_only_check.isChecked()
    assert view.clustering_count_box.maximum() == 8
    assert 3 not in view.clustering_slots()
    # Empty, named category 1 is available; occupied category 3 is protected.
    assert 1 in view.clustering_slots()
    view.metadata_df["category"] = [*range(1, 10), 0]
    view.update_category_counts()
    assert view.clustering_count_box.maximum() == 0
    assert "max 0" in view.clustering_count_label.text()
    assert not view.btn_run_clustering.isEnabled()
    view.clustering_selected_only_check.setChecked(False)
    assert view.clustering_count_box.maximum() == 10
    assert view.btn_run_clustering.isEnabled()


@pytest.mark.parametrize("confirm", [False, True])
def test_all_categories_warn_before_overriding_and_keep_nonfinite_events(clustered_view, qtbot, monkeypatch, confirm):
    view = clustered_view
    # Fallback metrics make the excluded event plottable, but its waveform row
    # remains unavailable to automatic clustering.
    assert np.isfinite(view.metadata_df.loc[9, [view.labeldim1, view.labeldim2]].to_numpy(dtype=float)).all()
    assert not np.isfinite(view.traces[9]).all()
    before = view.metadata_df.copy(deep=True)
    questions = []
    def answer(*args):
        questions.append(args)
        return QMessageBox.StandardButton.Yes if confirm else QMessageBox.StandardButton.No
    monkeypatch.setattr(QMessageBox, "question", answer)
    view.clustering_method_combo.setCurrentText("DBSCAN")
    view.clustering_selected_only_check.setChecked(False)
    view.clustering_count_box.setValue(3)
    view.clustering_parameter_boxes[1].setText("3")
    run_and_wait(view, qtbot)
    assert len(questions) == 1
    assert questions[0][-1] == QMessageBox.StandardButton.No
    if confirm:
        assert set(view.metadata_df.loc[:8, "category"]) == {0, 1, 9}
        assert view.metadata_df.loc[9, "category"] == 11
        assert 10 not in set(view.metadata_df["category"])
    else:
        pd.testing.assert_frame_equal(view.metadata_df, before)


def test_normalization_is_per_axis_and_constant_axes_are_zero():
    data = np.array([[100, -2], [200, 0], [300, 2]], dtype=float)
    before = data.copy()
    np.testing.assert_allclose(tab2.normalize_clustering_coordinates(data), [[0, 0], [.5, .5], [1, 1]])
    np.testing.assert_array_equal(data, before)
    np.testing.assert_array_equal(tab2.normalize_clustering_coordinates(np.array([[4., 10], [4, 20]])), [[0, 0], [0, 1]])


@pytest.mark.parametrize("normalize", [False, True])
def test_clustering_uses_current_axes_and_normalizes_only_included_copy(clustered_view, monkeypatch, qtbot, normalize):
    view = clustered_view
    view.dataset_lowdim1 = np.array([100, 200, 300, 400, 500, 600, -9999, 9999, 99999, np.nan])
    view.dataset_lowdim2 = np.array([4] * 10, dtype=float)
    originals = (view.dataset_lowdim1.copy(), view.dataset_lowdim2.copy())
    metadata = view.metadata_df.copy(deep=True)
    inputs = []
    class Estimator:
        def fit_predict(self, data):
            inputs.append(data.copy())
            return np.array([0, 0, 0, 1, 1, 1])
    monkeypatch.setattr(view, "build_clustering_estimator", lambda *args: Estimator())
    view.clustering_normalize_check.setChecked(normalize)
    run_and_wait(view, qtbot)
    expected = np.column_stack((originals[0][:6], originals[1][:6]))
    if normalize:
        expected = np.column_stack((np.linspace(0, 1, 6), np.zeros(6)))
    np.testing.assert_allclose(inputs[0], expected)
    np.testing.assert_array_equal(view.dataset_lowdim1, originals[0])
    np.testing.assert_array_equal(view.dataset_lowdim2, originals[1])
    pd.testing.assert_frame_equal(view.metadata_df.drop(columns="category"), metadata.drop(columns="category"))
    with pd.HDFStore(view.parent.hdf_filepath, mode="r") as store:
        saved = store["/trace_metadata/trace_metadata_table"]
        pd.testing.assert_frame_equal(saved.drop(columns="category"), metadata.drop(columns="category"))
        pd.testing.assert_frame_equal(saved, view.metadata_df)


@pytest.mark.parametrize("method,values", [
    ("DBSCAN", ["nan", "5", "euclidean"]),
    ("DBSCAN", ["0", "5", "euclidean"]),
    ("DBSCAN", [".5", "0", "euclidean"]),
    ("DBSCAN", [".5", "5", "precomputed"]),
    ("HDBSCAN", ["1", "None", "eom"]),
    ("HDBSCAN", ["2", "99", "eom"]),
    ("HDBSCAN", ["2", "2", "other"]),
    ("KMeans", ["random", "0", "300"]),
    ("KMeans", ["random", "10", "0"]),
    ("KMeans", ["not centres", "10", "300"]),
])
def test_invalid_parameters_do_not_change_events(clustered_view, method, values):
    view = clustered_view
    view.clustering_method_combo.setCurrentText(method)
    for box, value in zip(view.clustering_parameter_boxes, values):
        box.setText(value)
    before = view.metadata_df.copy(deep=True)
    view.run_clustering()
    assert view.test_warnings
    assert not view.clustering_is_running()
    pd.testing.assert_frame_equal(view.metadata_df, before)


def test_kmeans_manual_centres_use_current_coordinate_space(clustered_view, qtbot):
    view = clustered_view
    view.clustering_method_combo.setCurrentText("KMeans")
    view.clustering_count_box.setValue(2)
    for box, value in zip(view.clustering_parameter_boxes, ["[[0, 0], [5, 5]]", "1", "300"]):
        box.setText(value)
    run_and_wait(view, qtbot)
    assert not view.test_warnings
    assert view.metadata_df.loc[:2, "category"].eq(1).all()
    assert view.metadata_df.loc[3:5, "category"].eq(2).all()


@pytest.mark.parametrize("action", ["cancel", "axes", "category", "error", "save_error", "exit", "close"])
def test_late_failed_or_cancelled_results_preserve_assignments(clustered_view, monkeypatch, qtbot, action):
    view = clustered_view
    started, release = Event(), Event()
    before = view.metadata_df.copy(deep=True)
    path = view.parent.hdf_filepath
    original_bytes = open(path, "rb").read()
    class Estimator:
        def fit_predict(self, data):
            started.set()
            assert release.wait(5)
            if action == "error":
                raise ValueError("simulated estimator failure")
            return np.array([0, 0, 0, 1, 1, 1])
    monkeypatch.setattr(view, "build_clustering_estimator", lambda *args: Estimator())
    view.run_clustering()
    qtbot.waitUntil(started.is_set)
    if action == "cancel":
        view.cancel_clustering()
    elif action == "axes":
        view.labeldim1 = "changed axis"
    elif action == "category":
        view.metadata_df.loc[0, "category"] = 3
        before = view.metadata_df.copy(deep=True)
    elif action == "save_error":
        original = tab2.tb.open_file
        def fail_save(*args, **kwargs):
            if kwargs.get("mode") == "r+":
                raise OSError("simulated write failure")
            return original(*args, **kwargs)
        monkeypatch.setattr(tab2.tb, "open_file", fail_save)
    elif action == "exit":
        monkeypatch.setattr(view.parent, "save_hdf", lambda: True)
        view.on_exit()
    elif action == "close":
        close_calls = []
        monkeypatch.setattr(view.parent, "close", lambda: close_calls.append(True))
        event = QCloseEvent()
        main.App.closeEvent(view.parent, event)
        assert not event.isAccepted()
        assert not close_calls
        assert view.clustering_worker.cancelled
    release.set()
    qtbot.waitUntil(lambda: view.clustering_thread is None)
    if action == "close":
        qtbot.waitUntil(lambda: bool(close_calls))
        assert close_calls == [True]
    pd.testing.assert_frame_equal(view.metadata_df, before)
    assert open(path, "rb").read() == original_bytes
    assert bool(view.test_warnings) == (action in {"axes", "category", "error", "save_error"})


def test_worker_cancellation_discards_result():
    worker = tab2.ClusteringWorker(SimpleNamespace(fit_predict=lambda data: np.zeros(2, dtype=int)), np.ones((2, 2)))
    worker.cancelled = True
    results = []
    worker.finished.connect(results.append)
    worker.run()
    assert results == [None]


def test_dialog_defaults_and_empty_category_cleanup(clustered_view):
    view = clustered_view
    assert view.clustering_method_combo.currentText() == "HDBSCAN"
    assert view.clustering_reuse_empty_check.isChecked()
    view.btn_open_clustering.click()
    assert view.clustering_dialog.isVisible()
    view.clustering_reuse_empty_check.setChecked(False)
    assert view.clustering_count_box.maximum() == 0  # Legacy fixture defines all numbered categories.
    before = view.metadata_df.copy(deep=True)
    view.btn_delete_empty_categories.click()
    assert {number for number, *_ in view.parent.get_categories()} == {0, 3, 11}
    assert view.clustering_count_box.maximum() == 8
    pd.testing.assert_frame_equal(view.metadata_df, before)
    view.clustering_dialog.close()


def test_repeated_clustering_cleans_previous_empty_categories(clustered_view, qtbot):
    view = clustered_view
    view.clustering_method_combo.setCurrentText("KMeans")
    view.clustering_count_box.setValue(2)
    for _ in range(4):
        run_and_wait(view, qtbot)
        occupied = set(view.metadata_df["category"])
        categories = {number for number, *_ in view.parent.get_categories()}
        assert categories == occupied | {0}
        assert len(categories & set(range(1, 10))) == 3
        assert not view.test_warnings


def test_cleanup_failure_preserves_clustering_assignments_and_names(clustered_view, qtbot, monkeypatch):
    view = clustered_view
    before = view.metadata_df.copy(deep=True)
    categories = view.parent.get_categories()
    def fail_cleanup(*args):
        raise OSError("simulated cleanup failure")
    monkeypatch.setattr(view.parent, "delete_empty_categories", fail_cleanup)
    view.clustering_method_combo.setCurrentText("KMeans")
    view.clustering_count_box.setValue(2)
    run_and_wait(view, qtbot)
    pd.testing.assert_frame_equal(view.metadata_df, before)
    assert view.parent.get_categories() == categories
    assert "simulated cleanup failure" in view.test_warnings[0]
