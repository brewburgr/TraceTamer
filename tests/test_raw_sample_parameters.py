"""Raw-sample controls convert at the detector boundary and show physical time."""

import numpy as np

from tracetamer import tab0_pyqtgraph as tab0
from tracetamer.extractor_utils.traces import Trace, TracesManager


def test_raw_defaults_preserve_previous_detector_settings(app):
    view = app.plot0
    assert view.estimator_combo.currentText() == tab0.RANK
    assert view.rank_kernel_input.text() == view.morph_kernel_input.text() == "10000"
    assert view.dip_tolerance_input.text() == "110"
    assert view.morph_smoothing_input.text() == "50"
    assert view.build_rules()["dip tolerance"] == 11
    assert view.build_rules()["event padding"] == 250
    assert view.build_baseline_estimator().get_settings() == {"kernel_size": 1000, "rank": 50.}
    view.estimator_combo.setCurrentText(tab0.MORPHOLOGICAL)
    assert view.build_baseline_estimator().get_settings() == {"kernel_size": 1000, "smoothing": 5.}


def test_raw_windows_round_up_and_gaussian_width_remains_fractional(app):
    view = app.plot0
    view.rank_kernel_input.setText("1001")
    view.morph_kernel_input.setText("120")
    view.dip_tolerance_input.setText("120")
    view.morph_smoothing_input.setText("55")
    for factor, rank_window, morph_window, gap_window, sigma in (
        (10, 101, 12, 13, 5.5), (4, 251, 30, 31, 13.75),
    ):
        view.downsample_input.setText(str(factor))
        assert view.build_rules()["dip tolerance"] == gap_window
        assert view.build_rules()["event padding"] == 250
        view.estimator_combo.setCurrentText(tab0.RANK)
        assert view.build_baseline_estimator().get_settings()["kernel_size"] == rank_window
        view.estimator_combo.setCurrentText(tab0.MORPHOLOGICAL)
        assert view.build_baseline_estimator().get_settings() == {
            "kernel_size": morph_window, "smoothing": sigma,
        }
        assert view.rank_kernel_input.text() == "1001"
        assert view.dip_tolerance_input.text() == "120"


def test_shared_time_note_and_parameter_tooltips_update_from_time_increment(app):
    view = app.plot0
    view.rank_kernel_input.setText("1000")
    assert view.sample_time_label.text() == "1000 raw samples = 1 ms"
    assert view.sample_time_label.parentWidget() is view.baseline_group
    assert not view.estimator_stack.isAncestorOf(view.sample_time_label)
    view.time_increment_input.setText("2e-6")
    assert view.sample_time_label.text() == "1000 raw samples = 2 ms"
    assert "250 raw samples = 0.5 ms" in view.event_padding_input.toolTip()
    view.dip_tolerance_input.setText("120")
    assert "120 raw samples = 0.24 ms" in view.dip_tolerance_input.toolTip()
    assert "13 downsampled samples = 130 raw samples = 0.26 ms" in view.dip_tolerance_input.toolTip()
    view.downsample_input.setText("4")
    assert "31 downsampled samples = 124 raw samples" in view.dip_tolerance_input.toolTip()
    view.time_increment_input.clear()
    assert view.sample_time_label.text() == "1000 raw samples = ? ms"
    view.rank_kernel_input.clear()
    assert "Enter valid" in view.rank_kernel_input.toolTip()


def test_raw_parameters_feed_real_detection_and_keep_raw_event_bounds(app):
    view = app.plot0
    view.estimator_combo.setCurrentText(tab0.RANK)
    view.continuous_detection_check.setChecked(False)
    view.filter_new_events_check.setChecked(False)
    # Keep the downsampled trace longer than the rank-filter window.
    raw = 1.0 + np.random.default_rng(0).normal(0.0, 1e-4, 20000)
    raw[700:800] -= 0.5
    view.tdms_files = ["synthetic.tdms"]
    view.traces_manager = TracesManager()
    view.traces_manager.add_trace(Trace(raw, view.tdms_files[0]))
    view.rank_kernel_input.setText("5010")
    view.dip_tolerance_input.setText("30")
    view.event_padding_input.setText("100")
    assert view.detect_trace(0)
    assert len(view.events) == 1
    # The coarse end seed is at 800; the existing outward walk starts at 801.
    assert view.events[0].raw_file_coords() == (699, 801)
    assert view.trace_detection_settings["synthetic.tdms"]["estimator kernel_size"] == 501
    assert view.trace_detection_settings["synthetic.tdms"]["dip tolerance"] == 3
