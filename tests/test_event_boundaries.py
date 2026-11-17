from types import SimpleNamespace

import numpy as np
import pytest
import tables as tb
from PyQt6.QtWidgets import QDialog, QMessageBox

from tracetamer.extractor_utils.events import EventRules, EventManager
from tracetamer.extractor_utils.event_detection import EventExtractor
from tracetamer.extractor_utils.traces import Trace, TracesManager, walk_edge_to_threshold
from tracetamer.extractor_utils.utils import fix_gaps, get_lims
from tracetamer.tab1_pyqtgraph import PreprocessingDialog, THRESHOLD_PARAMETER_KEYS


def raw_detection(sigma=2.0, factor=10):
    raw = np.ones(400)
    raw[98:101] = 0.99
    raw[101:152] = 0.8
    raw[152:158] = 0.99
    trace = Trace(raw, "raw.tdms").set_time_increment(1e-6)
    rules = EventRules(["decimate factor", "dip tolerance", "event padding", "edge noise sigma"],
                       [factor, 3, 40, sigma])
    estimator = SimpleNamespace(estimate_baseline=lambda arr: np.ones_like(arr))
    extractor = EventExtractor(TracesManager(), rules, estimator)
    return trace, list(extractor.process_trace(trace).events.values())[0]


@pytest.mark.parametrize("maxgap", [3, 11, 31])
def test_gap_closing_keeps_runs_that_reach_a_trace_edge(maxgap):
    """A blockade still under way at a trace edge keeps its full extent.

    Left to itself scipy counts everything beyond the array as not-an-event,
    so the closing erodes maxgap // 2 samples off any run touching an edge and
    deletes a shorter one outright -- which is exactly the population that
    carries on into the neighbouring file.
    """
    length = 200
    for start, stop in ((0, 40), (length - 40, length)):
        mask = np.zeros(length, bool)
        mask[start:stop] = True
        assert get_lims(fix_gaps(mask, maxgap=maxgap)).tolist() == [[start, stop - 1]]
    for index in (0, length - 1):
        mask = np.zeros(length, bool)
        mask[index] = True
        assert get_lims(fix_gaps(mask, maxgap=maxgap)).tolist() == [[index, index]]


@pytest.mark.parametrize("maxgap", [3, 11, 31])
def test_gap_closing_leaves_an_edge_that_is_clear_clear(maxgap):
    """Counting the outside as an event instead would be the opposite mistake."""
    length = 200
    assert get_lims(fix_gaps(np.zeros(length, bool), maxgap=maxgap)).tolist() == []
    mask = np.zeros(length, bool)
    mask[maxgap + 5:maxgap + 15] = True
    assert get_lims(fix_gaps(mask, maxgap=maxgap)).tolist() == [[maxgap + 5, maxgap + 14]]


@pytest.mark.parametrize("gap,joined", [(10, True), (11, False)])
def test_gap_closing_still_joins_only_gaps_narrower_than_the_window(gap, joined):
    """A window of N fills gaps of up to N-1 samples, edges notwithstanding."""
    mask = np.zeros(200, bool)
    mask[50:60] = True
    mask[60 + gap:70 + gap] = True
    expected = [[50, 69 + gap]] if joined else [[50, 59], [60 + gap, 69 + gap]]
    assert get_lims(fix_gaps(mask, maxgap=11)).tolist() == expected


@pytest.mark.parametrize("at_end", [False, True])
def test_short_blockade_against_a_trace_edge_is_still_detected(at_end):
    """Too short to survive the edge erosion, so it never reached refinement."""
    raw = np.ones(4000)
    if at_end:
        raw[-30:] = 0.8
    else:
        raw[:30] = 0.8
    trace = Trace(raw, "edge.tdms").set_time_increment(1e-6)
    rules = EventRules(["decimate factor", "dip tolerance", "event padding", "edge noise sigma"],
                       [10, 11, 40, 2.0])
    estimator = SimpleNamespace(estimate_baseline=lambda arr: np.ones_like(arr))
    extractor = EventExtractor(TracesManager(), rules, estimator)
    events = list(extractor.process_trace(trace).events.values())
    assert len(events) == 1
    start, end = events[0].raw_file_coords()
    assert (end == len(raw) - 1) if at_end else (start == 0)


@pytest.mark.parametrize("factor", [1, 2, 10])
@pytest.mark.parametrize("sigma,expected", [(0.5, (97, 158)), (2., (100, 152))])
def test_raw_noise_refinement_retains_sub_decimation_boundaries(factor, sigma, expected):
    trace, event = raw_detection(sigma, factor)
    assert event.raw_file_coords() == expected
    start, stop = event.limit_indices(downsampled=False)
    assert stop - start == expected[1] - expected[0] + 1
    np.testing.assert_array_equal(event.raw[start:stop], trace.data[expected[0]:expected[1] + 1])
    assert event.filter_values()["duration"] == pytest.approx(stop - start)
    assert event.raw[start] >= 0.99 and event.raw[stop - 1] >= 0.99


def test_raw_noise_refinement_waits_past_transients_hidden_by_downsampling():
    raw = np.ones(400)
    raw[100:151] = 0.8
    raw[[97, 154]] = 0.8
    trace = Trace(raw, "transients.tdms").set_time_increment(1e-6)
    trace.downsample(10)
    trace.set_baseline(np.ones_like(trace.downsampled))
    trace.baseline_removed = np.zeros_like(trace.downsampled)
    trace.baseline_removed[11:15] = -0.2
    rules = EventRules(["event padding"], [40])
    extractor = EventExtractor(TracesManager(), rules, None)
    # Five raw samples must settle; the isolated raw excursions reset the run.
    assert extractor.refine_ends(trace, 11, 14) == (96, 155)


@pytest.mark.parametrize("seed,direction,expected", [(0, -1, 0), (19, 1, 19)])
def test_raw_noise_refinement_clamps_at_trace_edges(seed, direction, expected):
    trace = Trace(-np.ones(20), "edge.tdms").set_time_increment(1e-6)
    trace.downsample(1)
    trace.set_baseline(np.zeros_like(trace.downsampled))
    extractor = EventExtractor(TracesManager(), EventRules([], []), None)
    bounds = extractor.refine_ends(trace, seed, seed)
    assert bounds[0 if direction < 0 else 1] == expected


@pytest.mark.parametrize("sigma,expected", [(1., (94, 156)), (3., (99, 151))])
def test_refinement_uses_local_raw_noise_around_detection_baseline(sigma, expected):
    raw = np.tile([0.99, 1.01], 200)
    raw[95:100] -= 0.04
    raw[100:151] -= 0.2
    raw[151:156] -= 0.04
    trace = Trace(raw, "noisy.tdms").set_time_increment(1e-6)
    trace.downsample(10)
    trace.set_baseline(np.ones_like(trace.downsampled))
    rules = EventRules(["event padding", "edge noise sigma"], [40, sigma])
    extractor = EventExtractor(TracesManager(), rules, None)
    assert extractor.refine_ends(trace, 10, 15) == expected


@pytest.mark.parametrize("factor", [1, 10])
def test_refinement_does_not_treat_long_event_plateau_as_baseline(factor):
    raw = np.tile([0.999, 1.001], 550)
    raw[100:900] -= 0.2
    trace = Trace(raw, "long.tdms").set_time_increment(1e-6)
    trace.downsample(factor)
    baseline = np.ones_like(trace.downsampled)
    trace.set_baseline(baseline)
    extractor = EventExtractor(TracesManager(), EventRules(["event padding"], [40]), None)
    # Both seeds and their adjacent noise windows are still inside the blockade.
    assert extractor.refine_ends(trace, 200 // factor, 600 // factor) == (99, 900)
    assert trace.baseline is baseline


def test_shallow_tail_reaches_existing_baseline_without_reestimating_it():
    raw = np.tile([0.999, 1.001], 550)
    raw[100:500] -= 0.2
    raw[500:900] -= 0.05  # Below baseline, but above the detection threshold.
    trace = Trace(raw, "tail.tdms").set_time_increment(1e-6)
    estimates = []
    def estimate(data):
        estimates.append(True)
        return np.ones_like(data)
    rules = EventRules(["decimate factor", "event padding"], [1, 40])
    extractor = EventExtractor(TracesManager(), rules, SimpleNamespace(estimate_baseline=estimate))
    events = list(extractor.process_trace(trace).events.values())
    assert estimates == [True]
    assert len(events) == 1
    assert events[0].raw_file_coords() == (99, 900)


def test_edge_refinement_follows_interpolated_drifting_detection_baseline():
    positions = np.arange(400)
    baseline_raw = 1 + positions * .002
    raw = baseline_raw + np.tile([-.001, .001], 200)
    raw[100:251] -= .4
    trace = Trace(raw, "drifting.tdms").set_time_increment(1e-6)
    trace.downsample(10)
    trace.set_baseline(baseline_raw[::10])
    extractor = EventExtractor(TracesManager(), EventRules(["event padding"], [40]), None)
    assert extractor.refine_ends(trace, 11, 24) == (99, 251)


def test_edge_refinement_requires_the_detection_baseline():
    trace = Trace(np.zeros(20), "unprepared.tdms").set_time_increment(1e-6)
    trace.downsample(1)
    extractor = EventExtractor(TracesManager(), EventRules([], []), None)
    with pytest.raises(ValueError, match="detection baseline"):
        extractor.refine_ends(trace, 5, 15)


def test_simple_walk_stops_at_first_crossing_without_waiting_for_settling():
    trace = np.array([0., -0.02, 0., -0.02, -0.2, -0.02, 0., -0.02, 0.])
    assert walk_edge_to_threshold(trace, 4, -1) == 2
    assert walk_edge_to_threshold(trace, 4, 1) == 6
    assert walk_edge_to_threshold(-np.ones(7), 3, -1) == 0
    assert walk_edge_to_threshold(-np.ones(7), 3, 1) == 6


def test_raw_walk_tracks_interpolated_baseline():
    baseline = np.array([1., 2., 3.])
    raw = np.linspace(1., 3., 21)
    raw[7:15] -= 0.1
    assert walk_edge_to_threshold(raw, 10, -1, baseline=baseline, baseline_factor=10) == 6
    assert walk_edge_to_threshold(raw, 10, 1, baseline=baseline, baseline_factor=10) == 15


@pytest.mark.parametrize("representation", ["Raw", "Downsampled"])
def test_export_and_preview_keep_exact_incoming_limits(app, monkeypatch, representation):
    view = app.plot0
    trace, event = raw_detection()
    view.tdms_files = [trace.name]
    view.traces_manager = TracesManager()
    view.traces_manager.add_trace(trace)
    manager = EventManager()
    manager.add_event(event)
    view.set_events(manager, detected_traces=(0,), rules={})
    view.send_format_combo.setCurrentText(representation)
    monkeypatch.setattr(view, "_confirm_replace_tab1_data", lambda _: True)
    view.on_send_to_tab1_clicked()
    expected = event.limit_indices(downsampled=representation == "Downsampled")
    assert app.plot1.tab0_event_bounds == [expected]
    assert app.plot1.trace_sources == ["raw.tdms:100-152"]
    assert view._event_span(event) == pytest.approx((100e-6, 152e-6))
    dialog = PreprocessingDialog(app.plot1)
    assert dialog.previous_bounds() == expected
    assert str(expected[0]) in dialog.previous_limits_label.text()
    assert dialog.apply_btn.isEnabled()
    assert dialog.threshold_start_x == app.plot1.numpoints_start_end + 10
    assert int(dialog.threshold_start_x_input.text()) == app.plot1.numpoints_start_end + 10
    dialog.close()


@pytest.fixture
def preprocessing_view(app):
    trace = np.zeros(400)
    trace[96:100] = -0.01
    trace[100:300] = -0.2
    trace[300:304] = -0.01
    view = app.plot1
    view.raw_traces_mem = [trace.copy(), trace.copy()]
    view.rawfilelengths = [400, 400]
    view.numfiles = 2
    view.threshold = 1000
    view.tab0_event_bounds = [(95, 305), (94, 306)]
    return view


@pytest.fixture
def dialog(preprocessing_view, qtbot, request):
    if not getattr(request, "param", True):
        preprocessing_view.tab0_event_bounds = None
    widget = PreprocessingDialog(preprocessing_view)
    qtbot.addWidget(widget)
    return widget


@pytest.mark.parametrize("dialog", [False], indirect=True)
def test_preprocessing_dropdown_defaults_to_threshold_and_shows_one_parameter_page(dialog):
    assert dialog.algorithm_combo.count() == 4
    assert dialog.algorithm_combo.currentData() == "Threshold"
    assert dialog.algorithm_stack.currentWidget() is dialog.threshold_group
    assert dialog.trial_btn.text().replace("&&", "&") == "Trial on current event & select algorithm"
    assert not dialog.apply_btn.isEnabled()
    assert not dialog.algorithm_selected


@pytest.mark.parametrize("method,expected", [
    ("Duration length", (20, 380)), ("Threshold", (95, 299)),
    ("Simple threshold", (95, 305)), ("Local baseline noise", (99, 301)),
])
def test_trial_and_apply_use_the_same_selected_algorithm(dialog, monkeypatch, method, expected):
    view = dialog.parent
    dialog.length_points_input.setText("20")
    dialog.noise_fields["noise_window"].setText("25")
    dialog.algorithm_combo.setCurrentIndex(dialog.algorithm_combo.findData(method))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: pytest.fail("An algorithm was selected"))
    monkeypatch.setattr(dialog, "warning", lambda msg: pytest.fail(msg))
    monkeypatch.setattr(view, "write_data_to_hdf", lambda progress_dialog=None: True)
    dialog.trial_btn.click()
    assert dialog.preview_bounds == expected
    assert dialog.algorithm_selected
    dialog.apply_btn.click()
    assert view.processing_method == method
    assert tuple(view.metadata_df.loc[0, ["start", "stop"]]) == expected
    assert dialog.result() == QDialog.DialogCode.Accepted


@pytest.mark.parametrize("confirm", [False, True])
def test_only_unselected_incoming_limits_raise_warning(dialog, monkeypatch, confirm):
    view = dialog.parent
    before = view.metadata_df if hasattr(view, "metadata_df") else None
    questions = []
    def answer(*args):
        questions.append(args)
        return QMessageBox.StandardButton.Yes if confirm else QMessageBox.StandardButton.No
    monkeypatch.setattr(QMessageBox, "question", answer)
    monkeypatch.setattr(view, "write_data_to_hdf", lambda progress_dialog=None: True)
    dialog.apply_btn.click()
    assert len(questions) == 1 and "most accurate" in questions[0][2]
    assert questions[0][-1] == QMessageBox.StandardButton.No
    if confirm:
        assert view.processing_method == "Tab0 limits"
        assert tuple(view.metadata_df.loc[0, ["start", "stop"]]) == (95, 305)
        assert tuple(view.metadata_df.loc[1, ["start", "stop"]]) == (94, 306)
    else:
        assert getattr(view, "metadata_df", None) is before
        assert not hasattr(view, "processing_method")


def test_dropdown_selection_without_trial_does_not_raise_incoming_warning(dialog, monkeypatch):
    view = dialog.parent
    dialog.algorithm_combo.setCurrentIndex(3)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: pytest.fail("Explicit selection"))
    monkeypatch.setattr(view, "write_data_to_hdf", lambda progress_dialog=None: True)
    dialog.apply_btn.click()
    assert view.processing_method == "Simple threshold"


def test_invalid_trial_does_not_modify_parent_limits_or_settings(dialog, monkeypatch):
    view = dialog.parent
    warnings = []
    monkeypatch.setattr(dialog, "warning", warnings.append)
    dialog.simple_threshold_input.setText("nan")
    dialog.algorithm_combo.setCurrentIndex(3)
    dialog.trial_btn.click()
    assert warnings and not hasattr(view, "processing_method")
    dialog.apply_btn.click()
    assert len(warnings) == 2 and not hasattr(view, "simple_threshold")


@pytest.mark.parametrize("dialog", [True, False], indirect=True)
@pytest.mark.parametrize("failure,dummy_bounds", [
    ("missing_stop", (95, 105)),
    ("missing_start", (260, 270)),
    ("reversed", (310, 320)),
    ("equal", (299, 309)),
])
def test_threshold_failure_uses_same_fallback_in_trial_and_batch(
    dialog, monkeypatch, failure, dummy_bounds
):
    view = dialog.parent
    if failure == "missing_stop":
        dialog.threshold_stop_y_input.setText("-1")
    elif failure == "missing_start":
        dialog.threshold_start_y_input.setText("1")
    else:
        dialog.threshold_start_xmin_input.setText("310" if failure == "reversed" else "299")
    expected = view.tab0_event_bounds or [dummy_bounds, dummy_bounds]
    monkeypatch.setattr(dialog, "warning", lambda msg: pytest.fail(msg))
    monkeypatch.setattr(view, "write_data_to_hdf", lambda progress_dialog=None: True)
    dialog.trial_btn.click()
    assert dialog.preview_bounds == expected[0]
    dialog.apply_btn.click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert view.metadata_df["category"].tolist() == [0, 0]
    for index, bounds in enumerate(expected):
        assert tuple(view.metadata_df.loc[index, ["start", "stop"]]) == bounds
        assert view.metadata_df.loc[index, "Event duration (us)"] == bounds[1] - bounds[0]


@pytest.mark.parametrize("trace_len,previous,expected", [
    (40, (30, 20), (30, 40)),  # Invalid incoming limits cannot replace failed limits.
    (40, (0, 41), (30, 40)),
    (7, None, (0, 7)),  # Clamp the dummy width to the samples actually available.
    (0, None, (0, 0)),
])
def test_dummy_threshold_width_stays_inside_trace(app, trace_len, previous, expected):
    assert app.plot1.calculate_event_bounds(
        np.zeros(trace_len), "Threshold", settings={"threshold_start_x": 100},
        previous_bounds=previous,
    ) == expected


def test_threshold_crossing_at_sample_zero_remains_valid(app):
    trace = np.array([0., -0.2, -0.2, -0.2, 0.])
    assert app.plot1.calculate_event_bounds(
        trace, "Threshold", settings={"threshold_start_x": 2}, previous_bounds=(1, 4)
    ) == (0, 3)


def test_grouped_settings_round_trip_without_saving_incoming_limits(preprocessing_view, tmp_path):
    view = preprocessing_view
    view.processing_method = "Local baseline noise"
    view.noise_sigma = 1.5
    view.noise_window = 100
    view.noise_settling = 7
    view.simple_threshold = -0.008
    view.detection_parameters = {
        "threshold": -0.1, "decimate factor": 10,
        "filters": {"duration": {"min": 10., "max": 100.}},
    }
    path = tmp_path / "boundary_settings.h5"
    view.write_program_attributes_to_hdf(str(path))
    with tb.open_file(path) as hdf:
        attrs = hdf.root.program_attributes._v_attrs
        import json
        settings = json.loads(attrs.threshold_parameters)
        assert settings["processing_method"] == "Local baseline noise"
        assert settings["threshold"] == 1000
        assert settings["simple_threshold"] == -0.008
        assert json.loads(attrs.detection_parameters) == view.detection_parameters
        assert not set((*THRESHOLD_PARAMETER_KEYS, "tab0_event_bounds")) & set(attrs._f_list("user"))
    assert view.tab0_event_bounds == [(95, 305), (94, 306)]
    view.noise_sigma = 9
    view.detection_parameters = None
    manager = view.parent.plot0.event_manager
    rules = view.parent.plot0.event_rules
    view.parent.hdf_filepath = str(path)
    view.import_hdf_data()
    assert view.noise_sigma == 1.5 and view.noise_settling == 7
    assert view.tab0_event_bounds is None
    assert view.detection_parameters["decimate factor"] == 10
    assert view.parent.plot0.event_manager is manager
    assert view.parent.plot0.event_rules is rules


def test_legacy_settings_load_without_restoring_tab0_bounds(preprocessing_view, tmp_path):
    view = preprocessing_view
    path = tmp_path / "legacy_settings.h5"
    with tb.open_file(path, mode="w") as hdf:
        group = hdf.create_group("/", "program_attributes")
        group._v_attrs.threshold = 700
        group._v_attrs.noise_sigma = 1.5
        group._v_attrs.simple_threshold = -0.008
        group._v_attrs.tab0_event_bounds = [(1, 2)]
    before = path.read_bytes()
    view.parent.hdf_filepath = str(path)
    view.import_hdf_data()
    assert view.threshold == 700 and view.noise_sigma == 1.5
    assert view.simple_threshold == -0.008
    assert view.tab0_event_bounds is None
    assert view.detection_parameters is None
    assert path.read_bytes() == before


def test_loading_new_traces_clears_incoming_tab0_limits(preprocessing_view, monkeypatch, tmp_path):
    view = preprocessing_view
    path = tmp_path / "new.npy"
    np.save(path, np.zeros((2, 100)))
    monkeypatch.setattr("tracetamer.tab1_pyqtgraph.QFileDialog.getOpenFileName", lambda *args: (str(path), ""))
    view.on_load_data_numpy_clicked()
    assert view.tab0_event_bounds is None
