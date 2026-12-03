from types import SimpleNamespace

import numpy as np
import pytest
import pyqtgraph as pg
import tables as tb
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QGroupBox, QPushButton

from tracetamer.extractor_utils import abf_reader
from tracetamer import tab0_pyqtgraph as tab0
from tracetamer import main
from tracetamer.extractor_utils.events import Event, EventManager, EventRules
from tracetamer.extractor_utils.event_detection import EventExtractor
from tracetamer.extractor_utils.baseline import MorphologicalEstimator
from tracetamer.extractor_utils.traces import Trace, TracesManager, traces_manager_from_filelist
from support import make_event, padded_event, navigation_setup, mock_detection


@pytest.fixture(autouse=True)
def fail_on_unexpected_extractor_warning(request, monkeypatch):
    if "app" in request.fixturenames:
        app = request.getfixturevalue("app")
        monkeypatch.setattr(app.plot0, "warning", lambda message: pytest.fail(message))


@pytest.mark.parametrize("remaining", [0, 1])
def test_noncontinuous_reject_stops_at_trace_end_and_accept_restores(app, monkeypatch, remaining):
    view = app.plot0
    events = [make_event(f"Event {index + 1}", "trace_0.tdms", start=10 + 30 * index)
              for index in range(remaining + 1)]
    navigation_setup(view, events)
    rejected = view.events[-1]
    monkeypatch.setattr(view, "build_extractor", lambda: pytest.fail("Navigation must not detect"))
    view.on_reject_event_clicked()
    assert view.current_trace_idx == 0
    assert view.current_event() is rejected and rejected.reject
    assert view.event_manager.events[rejected.name] is rejected
    view.on_next_event_clicked()
    assert view.current_trace_idx == 0 and len(view.events) == remaining + 1
    view.on_accept_event_clicked()
    assert not rejected.reject and view.current_event() is rejected


def test_arrows_revisit_rejected_event_across_traces(app, monkeypatch):
    view = app.plot0
    navigation_setup(view, [make_event("Event 1", "trace_0.tdms"),
                            make_event("Event 2", "trace_1.tdms")], detected=(0, 1))
    monkeypatch.setattr(view, "build_extractor", lambda: pytest.fail("Existing events need no detection"))
    view.show_event(0)
    view.on_reject_event_clicked()
    assert view.current_trace_idx == 0
    view.on_next_event_clicked()
    assert view.current_trace_idx == 1
    view.on_prev_event_clicked()
    assert view.current_event().reject
    assert "Rejected event" in view.event_plot.plotItem.titleLabel.text


def test_continuous_reject_can_continue_past_empty_next_trace(app, monkeypatch):
    view = app.plot0
    navigation_setup(view, [make_event("Event 1", "trace_0.tdms")])
    mock_detection(monkeypatch, view, empty=("trace_1.tdms",))
    view.continuous_detection_check.setChecked(True)
    view.on_reject_event_clicked()
    assert view.current_trace_idx == 2
    assert view.current_event().file == "trace_2.tdms"
    assert len(view.events) == 2 and view.events[0].reject
    assert "trace_1.tdms" in view.detected_trace_names


def continuous_load_setup(view, monkeypatch, tmp_path, empty=(), count=4):
    sources = [str(tmp_path / f"trace_{index}.tdms") for index in range(count)]
    view.trace_view_combo.setCurrentText(tab0.RAW)
    view.show_baseline_check.setChecked(False)
    def manager_for_files(names, lazy, progress_callback=None):
        manager = TracesManager()
        for name in names:
            manager.add_trace(Trace(None, name, loader=lambda _: -np.ones(200)))
        return manager
    monkeypatch.setattr(tab0, "traces_manager_from_filelist", manager_for_files)
    monkeypatch.setattr(tab0.QFileDialog, "getOpenFileNames", lambda *args: (sources, ""))
    monkeypatch.setattr(tab0.QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
    monkeypatch.setattr(tab0.os, "listdir", lambda _: [f"trace_{i}{suffix}" for i in range(count)
                                                      for suffix in (".tdms", ".tdms_index")])
    mock_detection(monkeypatch, view, empty=tuple(sources[index] for index in empty))
    extractor = view.build_extractor()
    original_process = extractor.process_trace
    calls = []
    def process(trace, manager):
        calls.append(trace.get_name())
        original_process(trace, manager)
    extractor.process_trace = process
    return sources, calls


@pytest.mark.parametrize("handler", ["on_select_files_clicked", "on_select_folder_clicked"])
@pytest.mark.parametrize("continuous", [False, True])
def test_loading_detects_only_first_trace_when_continuous_is_enabled(app, monkeypatch, tmp_path, handler, continuous):
    view = app.plot0
    sources, calls = continuous_load_setup(view, monkeypatch, tmp_path, empty=(0, 1))
    view.continuous_detection_check.setChecked(continuous)
    getattr(view, handler)()
    assert view.input_file_count_label.text() == "4 files in folder"
    assert view.current_folder_label.text() == f"Current folder: {tmp_path}"
    if continuous:
        assert calls == sources[:1] and view.current_trace_idx == 0
        assert view.current_event() is None
        view.on_next_trace_clicked()
        assert calls == sources[:2] and view.current_trace_idx == 1
        assert view.current_event() is None
        view.on_next_trace_clicked()
        assert calls == sources[:3]
        assert view.current_trace_idx == 2 and view.current_event().file == sources[2]
        assert view.current_folder_label.text() == f"Current folder: {tmp_path}"
        assert view.detected_trace_names == set(sources[:3])
        assert not view.traces_manager[0].is_loaded and not view.traces_manager[1].is_loaded
        getattr(view, handler)()  # Re-loading keeps the detections already made.
        assert calls == sources[:3] and len(view.events) == 1
        assert view.current_trace_idx == 0 and view.current_event() is None
    else:
        assert not calls and not view.events and view.current_trace_idx == 0
        view.on_next_trace_clicked()
        assert not calls and view.current_trace_idx == 1


def test_current_folder_changes_only_on_load_and_clear(app, monkeypatch, tmp_path):
    view = app.plot0
    sources, _ = continuous_load_setup(view, monkeypatch, tmp_path, count=1)
    view.continuous_detection_check.setChecked(False)
    view.on_select_files_clicked()
    assert view.current_folder_label.text() == f"Current folder: {tmp_path}"
    assert app.windowTitle() == f"{app.base_title} - {tmp_path}"
    folder = tmp_path / "new_folder"
    path = str(folder / "additional.tdms")
    monkeypatch.setattr(tab0.QFileDialog, "getOpenFileNames", lambda *args: ([path], ""))
    view.on_select_files_clicked()
    expected = f"Current folder: {folder}"
    assert set(view.tdms_files) == {sources[0], path}
    assert view.current_folder_label.text() == expected
    assert app.windowTitle() == f"{app.base_title} - {folder}"
    view.show_trace(view.tdms_files.index(sources[0]))
    assert view.current_folder_label.text() == expected
    monkeypatch.setattr(tab0.QFileDialog, "getOpenFileNames", lambda *args: ([], ""))
    view.on_select_files_clicked()
    assert view.current_folder_label.text() == expected
    view.btn_clear_files.click()
    assert view.current_folder_label.text() == "No folder selected."
    assert view.input_file_count_label.text() == "0 files in folder"
    assert app.windowTitle() == app.base_title


def test_enabling_continuous_detects_current_trace_and_event_navigation_seeks_first_hit(app, monkeypatch, tmp_path):
    view = app.plot0
    sources, calls = continuous_load_setup(view, monkeypatch, tmp_path, empty=(0, 1))
    view.continuous_detection_check.setChecked(False)
    view.on_select_files_clicked()
    assert not calls
    view.continuous_detection_check.setChecked(True)
    assert calls == sources[:1] and view.current_trace_idx == 0
    assert view.current_event() is None
    view.on_next_event_clicked()
    assert calls == sources[:3] and view.current_event().file == sources[2]


def test_all_loaded_traces_empty_stops_at_last_without_repeating_detection(app, monkeypatch, tmp_path):
    view = app.plot0
    sources, calls = continuous_load_setup(view, monkeypatch, tmp_path, empty=(0, 1, 2, 3))
    view.on_select_files_clicked()
    assert calls == sources[:1] and view.current_trace_idx == 0
    view.on_next_event_clicked()
    assert calls == sources and view.current_trace_idx == 3
    assert view.current_event() is None and not view.events
    assert view.detected_trace_names == set(sources)
    assert "No more events" in view.detection_status_label.text()
    view.on_prev_trace_clicked()
    assert view.current_trace_idx == 2 and calls == sources
    view.on_prev_event_clicked()
    assert view.current_trace_idx == 0 and calls == sources


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("navigation", ["trace", "event"])
def test_trace_steps_visit_empty_traces_but_event_steps_skip_them(app, monkeypatch, direction, navigation):
    view = app.plot0
    original_trace = 0 if direction > 0 else 4
    target_trace = 3 if direction > 0 else 1
    held = make_event("Event 1", f"trace_{original_trace}.tdms")
    held.reject = True
    navigation_setup(view, [held], count=5, detected=(original_trace,))
    mock_detection(monkeypatch, view, empty=("trace_2.tdms", "trace_1.tdms" if direction > 0 else "trace_3.tdms"))
    view.continuous_detection_check.setChecked(True)
    if navigation == "trace":
        button = view.btn_next_trace if direction > 0 else view.btn_prev_trace
        for step in (1, 2):
            button.click()
            assert view.current_trace_idx == original_trace + direction * step
            assert view.current_event() is None
            assert f"trace_{view.current_trace_idx}.tdms" in view.detected_trace_names
        button.click()
    else:
        view.navigate_event(direction)
    assert view.current_trace_idx == target_trace
    assert view.current_event().file == f"trace_{target_trace}.tdms"
    assert held in view.events and held.reject


def test_clicking_empty_file_stays_there_until_event_navigation(app, monkeypatch):
    view = app.plot0
    navigation_setup(view, [make_event("Event 1", "trace_0.tdms")], count=4)
    mock_detection(monkeypatch, view, empty=("trace_1.tdms", "trace_2.tdms"))
    view._refresh_file_list()
    view.continuous_detection_check.setChecked(True)
    view.file_list.itemClicked.emit(view.file_list.item(1))
    assert view.current_trace_idx == 1 and view.current_event() is None
    assert "trace_2.tdms" not in view.detected_trace_names
    view.on_next_event_clicked()
    assert view.current_trace_idx == 3 and view.current_event().file == "trace_3.tdms"


@pytest.mark.parametrize("continuous", [False, True])
def test_reject_final_event_at_end_of_files_is_safe(app, continuous):
    view = app.plot0
    navigation_setup(view, [make_event("Event 1", "trace_0.tdms")], count=1)
    view.continuous_detection_check.setChecked(continuous)
    view.on_reject_event_clicked()
    assert len(view.events) == 1 and view.events[0].reject
    assert not view.btn_send_to_tab1.isEnabled()
    view.on_next_event_clicked()
    assert view.current_event_idx == 0
    view.on_accept_event_clicked()
    assert not view.events[0].reject


def test_event_axes_reset_after_zoom_and_trace_switch(app):
    view = app.plot0
    navigation_setup(view, [make_event("Event 1", "trace_0.tdms", length=20),
                            make_event("Event 2", "trace_1.tdms", length=120, amplitude=10)],
                     detected=(0, 1))
    view.show_event(0)
    view.event_plot.setRange(xRange=(0, 1e-6), yRange=(-1.01, -0.99), padding=0)
    view.show_event(1)
    x_range, y_range = view.event_plot.viewRange()
    assert x_range[1] >= 119e-6
    assert y_range[0] <= -10 <= y_range[1]


def test_abf_is_hidden_and_every_entry_point_is_guarded_when_missing(app, qtbot, monkeypatch):
    monkeypatch.setattr(abf_reader.importlib.util, "find_spec", lambda _: None)
    calls = []
    monkeypatch.setattr(abf_reader.importlib, "import_module", lambda _: calls.append("import"))
    monkeypatch.setattr(tab0.QFileDialog, "getOpenFileNames", lambda *args: calls.append("dialog"))
    view = tab0.EventExtractorPyQtGraph()
    qtbot.addWidget(view)
    assert [view.input_format_combo.itemText(i) for i in range(view.input_format_combo.count())] == [
        tab0.TDMS_FILES, tab0.TDMS_FOLDER, tab0.TDMS_FOLDER_TS]
    view.on_select_abf_clicked()
    view.input_format_combo.addItem(tab0.ABF_FILES)
    view.input_format_combo.setCurrentText(tab0.ABF_FILES)
    view.on_select_input_clicked()
    with pytest.raises(ImportError, match="pyabf"):
        abf_reader.open_abf("missing.abf")
    with pytest.raises(ImportError, match="pyabf"):
        abf_reader.ABFSweep("missing.abf", 0, 0, 1e-4, 1).load("trace")
    assert calls == []


def test_jb_timestamps_require_the_tab0_input_format_selection(app):
    view = app.plot0
    view.has_tick_files = True

    view.input_format_combo.setCurrentText(tab0.TDMS_FOLDER)
    assert not view._uses_jb_timestamps()
    view.update_trace_event_count()

    view.input_format_combo.setCurrentText(tab0.TDMS_FOLDER_TS)
    assert view._uses_jb_timestamps()


@pytest.mark.parametrize("option,handler", [
    (tab0.TDMS_FILES, "on_select_files_clicked"),
    (tab0.TDMS_FOLDER, "on_select_folder_clicked"),
    (tab0.TDMS_FOLDER_TS, "on_select_folder_clicked"),
])
@pytest.mark.parametrize("selection", ["empty", "cleared", "Continue", "Clear && continue", "Cancel", "dismiss"])
def test_loading_dropdown_dispatches_tdms_modes_and_handles_existing_files(app, monkeypatch, option, handler, selection):
    view = app.plot0
    calls = []
    def choose(dialog):
        calls.append("dialog")
        # macOS discards a message box's window title outright, as its own
        # guidelines require, so the identifying text has to be in the body.
        assert dialog.windowTitle() in ("Files already loaded", "")
        assert "files and detected events" in dialog.text()
        buttons = {button.text(): button for button in dialog.buttons()}
        assert set(buttons) == {"Continue", "Clear && continue", "Cancel"}
        assert dialog.defaultButton() is buttons["Cancel"]
        assert dialog.escapeButton() is buttons["Cancel"]
        if selection == "dismiss":
            dialog.reject()
        else:
            buttons[selection].click()
        return 0
    monkeypatch.setattr(tab0.QMessageBox, "exec", choose)
    old = padded_event()
    if selection != "empty":
        navigation_setup(view, [old], count=1)
    if selection == "cleared":
        view.btn_clear_files.click()
    monkeypatch.setattr(view, handler, lambda **kwargs: calls.append(option))
    view.input_format_combo.setCurrentText(option)
    view.btn_select_input.click()
    if selection in ("empty", "cleared"):
        assert calls == [option]
    elif selection in ("Cancel", "dismiss"):
        assert calls == ["dialog"]
    else:
        assert calls == ["dialog", option]
    assert view._uses_jb_timestamps() == (
        option == tab0.TDMS_FOLDER_TS and selection not in ("Cancel", "dismiss")
    )
    if selection in ("Continue", "Cancel", "dismiss"):
        assert view.tdms_files == [old.file] and view.events == [old]
    else:
        assert not view.tdms_files and not view.events and not view.detected_trace_names
        assert view.event_manager is None


def test_real_abf_sweeps_load_with_correct_current_and_timing(app, monkeypatch, tmp_path):
    pyabf = pytest.importorskip("pyabf")
    from pyabf.abfWriter import writeABF1
    path = tmp_path / "sweeps.abf"
    expected = np.vstack([np.linspace(-100, -200, 2000), np.linspace(-300, -400, 2000)])
    writeABF1(expected, str(path), sampleRateHz=20000, units="pA")
    original = path.read_bytes()
    monkeypatch.setattr(tab0.QFileDialog, "getOpenFileNames", lambda *args: ([str(path)], ""))
    view = app.plot0
    view.continuous_detection_check.setChecked(False)
    view.trace_view_combo.setCurrentText(tab0.RAW)
    view.show_baseline_check.setChecked(False)
    view.input_format_combo.setCurrentText(tab0.ABF_FILES)
    view.btn_select_input.click()
    assert len(view.traces_manager.traces) == 2
    assert not view.traces_manager[1].is_loaded
    np.testing.assert_allclose(view.current_trace().data, expected[0] / 1000, atol=4e-5)
    view.show_trace(1)
    assert not view.traces_manager[0].is_loaded
    np.testing.assert_allclose(view.current_trace().data, expected[1] / 1000, atol=4e-5)
    assert view.current_trace().time_increment == 1 / 20000
    view.time_increment_input.setText("1e-6")
    view.on_get_increment_clicked()
    assert float(view.time_increment_input.text()) == 1 / 20000
    assert path.read_bytes() == original


def test_single_sweep_abf_loads_as_one_trace_under_its_own_name(app, monkeypatch, tmp_path):
    """A gap-free recording should arrive the way a TDMS file does.

    One trace, named after the file rather than after a sweep within it, and
    carrying the sample interval the ABF records. That is what lets it sit in
    the file list beside TDMS files and take part in joining events between
    traces, which a per-sweep name could not.
    """
    pytest.importorskip("pyabf")
    from pyabf.abfWriter import writeABF1
    path = tmp_path / "gapfree.abf"
    samples = -100 * np.ones((1, 4000))
    samples[0, 1000:1100] = -500
    writeABF1(samples, str(path), sampleRateHz=20000, units="pA")
    monkeypatch.setattr(tab0.QFileDialog, "getOpenFileNames", lambda *args: ([str(path)], ""))
    view = app.plot0
    view.continuous_detection_check.setChecked(False)
    view.on_select_abf_clicked()

    assert view.tdms_files == [str(path)], "named after the file, not a sweep"
    assert len(view.traces_manager.traces) == 1
    trace = view.traces_manager[0]
    assert trace.get_name() == str(path)
    assert trace.get_time_increment() == 1 / 20000
    np.testing.assert_allclose(trace.get_data(), samples[0] / 1000, atol=4e-5)


def test_abf_paths_load_through_the_ordinary_manager_factory(tmp_path):
    """The factory takes an ABF path as readily as a TDMS one."""
    pytest.importorskip("pyabf")
    from pyabf.abfWriter import writeABF1
    single, episodic = tmp_path / "one.abf", tmp_path / "many.abf"
    writeABF1(-100 * np.ones((1, 2000)), str(single), sampleRateHz=20000, units="pA")
    writeABF1(-100 * np.ones((3, 2000)), str(episodic), sampleRateHz=20000, units="pA")

    manager = traces_manager_from_filelist([str(single), str(episodic)], lazy=True)
    names = [trace.get_name() for trace in manager]
    assert names[0] == str(single), "one sweep, one trace, its own name"
    assert len(names) == 4, "three sweeps become three traces"
    assert all(name.startswith(str(episodic)) for name in names[1:])
    assert all(trace.get_time_increment() == 1 / 20000 for trace in manager)
    assert not any(trace.is_loaded for trace in manager)
    np.testing.assert_allclose(manager[0].get_data(), -0.1 * np.ones(2000), atol=4e-5)


def test_multi_sweep_abf_is_never_run_together_into_one_trace(tmp_path):
    """Sweeps are separated by real gaps, so concatenating them would lie."""
    pytest.importorskip("pyabf")
    from pyabf.abfWriter import writeABF1
    path = tmp_path / "episodic.abf"
    writeABF1(-100 * np.ones((3, 2000)), str(path), sampleRateHz=20000, units="pA")
    with pytest.raises(ValueError, match="not consecutive in time"):
        abf_reader.abf_data(str(path))


def test_real_abf_events_detect_and_transfer_with_recorded_sample_rate(app, monkeypatch, tmp_path):
    pytest.importorskip("pyabf")
    from pyabf.abfWriter import writeABF1
    path = tmp_path / "events.abf"
    samples = -100 * np.ones((2, 2000))
    samples[0, 700:750] = -500
    samples[1, 1400:1450] = -500
    writeABF1(samples, str(path), sampleRateHz=20000, units="pA")
    monkeypatch.setattr(tab0.QFileDialog, "getOpenFileNames", lambda *args: ([str(path)], ""))
    view = app.plot0
    view.decimate_input.setText("1")
    view.threshold_input.setText("-0.05")
    view.dip_tolerance_input.setText("3")
    view.event_padding_input.setText("100")
    view.morph_kernel_input.setText("501")
    view.rank_kernel_input.setText("501")
    view.on_select_abf_clicked()
    assert len(view.events) == 1  # First sweep is detected on load.
    view.automatic_append_check.setChecked(False)
    view.stop_after_input.clear()
    monkeypatch.setattr(tab0.QMessageBox, "question", lambda *args: tab0.QMessageBox.StandardButton.Yes)
    view.on_detect_all_traces_clicked()
    assert len(view.events) == 2
    assert len({event.file for event in view.events}) == 2
    assert all(event.time_increment_raw == 1 / 20000 for event in view.events)
    view.time_increment_input.setText("1e-6")
    view.send_format_combo.setCurrentText(tab0.RAW)
    monkeypatch.setattr(view, "_confirm_replace_tab1_data", lambda _: True)
    view.on_send_to_tab1_clicked()
    assert app.plot1.data_loaded and app.plot1.numfiles == 2
    assert app.plot1.sample_rate_khz == 20
    assert all(np.isclose(trace.min(), -0.4, atol=4e-5) for trace in app.plot1.raw_traces_mem)


def test_mixed_sample_rates_are_not_transferred_as_one_rate(app, monkeypatch):
    view = app.plot0
    view.tdms_files = ["a.abf", "b.abf"]
    view.traces_manager = TracesManager()
    for source in view.tdms_files:
        view.traces_manager.add_trace(Trace(np.ones(20), source))
    view.events = [make_event("Event 1", "a.abf", increment=1e-4),
                   make_event("Event 2", "b.abf", increment=1e-6)]
    messages = []
    monkeypatch.setattr(view, "warning", messages.append)
    view.on_send_to_tab1_clicked()
    assert "different sample intervals" in messages[0]
    assert not app.plot1.data_loaded


def test_clear_abf_files_also_clears_sources_and_review_state(app):
    view = app.plot0
    view.abf_sources["old"] = object()
    view.rejected_trace_names.add("old")
    view.detected_trace_names.add("old")
    view.on_clear_files_clicked()
    assert not view.abf_sources and not view.rejected_trace_names
    assert not view.detected_trace_names and not view.trace_detection_settings
    assert view.traces_manager is None
    assert view.input_file_count_label.text() == "0 files in folder"
    assert view.current_folder_label.text() == "No folder selected."
    assert not view.btn_reject_trace.isEnabled()


def test_abf_offers_only_current_channels_and_uses_selected_channel(app, monkeypatch):
    abf = SimpleNamespace(channelList=[0, 1, 2], adcUnits=["mV", "pA", "nA"],
                          adcNames=["voltage", "current A", "current B"], dataSecPerPoint=1e-4,
                          sweepCount=1, sweepList=[0], sweepY=np.array([-2., -3.]))
    selected = []
    abf.setSweep = lambda sweep, channel: selected.append(channel)
    monkeypatch.setattr(tab0, "abf_available", lambda: True)
    monkeypatch.setattr(abf_reader, "abf_available", lambda: True)
    monkeypatch.setattr(tab0, "open_abf", lambda _: abf)
    monkeypatch.setattr(abf_reader, "open_abf", lambda _: abf)
    monkeypatch.setattr(tab0.QFileDialog, "getOpenFileNames", lambda *args: (["channels.abf"], ""))
    offered = []
    def select_channel(*args):
        offered.extend(args[3])
        return args[3][1], True
    monkeypatch.setattr(tab0.QInputDialog, "getItem", select_channel)
    app.plot0.continuous_detection_check.setChecked(False)
    app.plot0.on_select_abf_clicked()
    assert len(offered) == 2 and all("current" in name for name in offered)
    assert selected == [2]
    np.testing.assert_array_equal(app.plot0.current_trace().data, [-2, -3])


def test_abf_voltage_channels_are_rejected_without_changing_selection(app, monkeypatch):
    monkeypatch.setattr(tab0, "abf_available", lambda: True)
    monkeypatch.setattr(tab0, "open_abf", lambda _: SimpleNamespace(channelList=[0], adcUnits=["mV"]))
    monkeypatch.setattr(tab0.QFileDialog, "getOpenFileNames", lambda *args: (["voltage.abf"], ""))
    warnings = []
    monkeypatch.setattr(app.plot0, "warning", warnings.append)
    app.plot0.on_select_abf_clicked()
    assert not app.plot0.tdms_files
    assert "No channel labelled with current units" in warnings[0]


@pytest.mark.parametrize("tab_index", [0, 1])
def test_load_hdf_is_allowed_in_extraction_and_histogram(app, monkeypatch, legacy_hdf_path, tmp_path, tab_index):
    source = tmp_path / "analysis.h5"
    source.write_bytes(legacy_hdf_path.read_bytes())
    view = app.plot0
    navigation_setup(view, [make_event("Event 1", "trace_0.tdms")])
    assert view.btn_send_to_tab1.isEnabled()
    app.current_tab = tab_index
    warnings = []
    monkeypatch.setattr(app, "warning", warnings.append)
    monkeypatch.setattr(main.QFileDialog, "getOpenFileName", lambda *args: (str(source), ""))
    app.load_hdf_file()
    assert not warnings
    assert app.hdf_session.destination == source
    assert app.hdf_filepath == app.hdf_session.path
    assert app.plot1.data_loaded and app.plot1.numfiles == 10
    assert app.current_tab == tab_index
    assert app.tab_widget.isTabEnabled(0) and view.isEnabled()
    assert not view.btn_send_to_tab1.isEnabled()
    assert not view.send_format_combo.isEnabled()
    loaded_traces = app.plot1.raw_traces_mem
    monkeypatch.setattr(view, "warning", warnings.append)
    monkeypatch.setattr(view, "_confirm_replace_tab1_data", lambda _: pytest.fail("Must not replace HDF data"))
    view.on_send_to_tab1_clicked()
    assert len(warnings) == 1 and "cannot send events" in warnings[0]
    assert app.hdf_session.destination == source
    assert app.hdf_filepath == app.hdf_session.path
    assert app.plot1.raw_traces_mem is loaded_traces
    view.show_trace(1)
    assert view.current_trace_idx == 1
    np.testing.assert_array_equal(view.current_trace().data, -np.ones(200))


def test_failed_hdf_load_does_not_import_previous_file(app, monkeypatch):
    calls, warnings = [], []
    monkeypatch.setattr(app, "warning", warnings.append)
    monkeypatch.setattr(app.plot1, "import_hdf_data", lambda: calls.append("import"))
    monkeypatch.setattr(main.QFileDialog, "getOpenFileName", lambda *args: ("missing.h5", ""))
    app.load_hdf_file()
    assert warnings and calls == []
    assert not app.plot0.sending_blocked


def test_event_changes_cannot_reenable_sending_after_analysis_is_locked(app, monkeypatch):
    view = app.plot0
    navigation_setup(view, [make_event("Event 1", "trace_0.tdms")])
    view.block_sending()
    mock_detection(monkeypatch, view)
    view.continuous_detection_check.setChecked(True)
    view.on_reject_event_clicked()
    assert view.current_trace_idx == 1 and view.btn_reject_event.isEnabled()
    assert not view.btn_send_to_tab1.isEnabled()
    view.show_event(0)
    view.on_accept_event_clicked()
    assert view.btn_prev_event.isEnabled()
    assert not view.btn_send_to_tab1.isEnabled()
    assert not view.send_format_combo.isEnabled()
    view.on_clear_files_clicked()
    navigation_setup(view, [make_event("Event 1", "trace_0.tdms")])
    assert not view.btn_send_to_tab1.isEnabled()
    view.re_init()
    assert "can still view the full traces" in view.detection_status_label.text()


def test_returning_from_tab1_without_an_hdf_does_not_save_or_block_sending(app, monkeypatch):
    view = app.plot0
    navigation_setup(view, [make_event("Event 1", "trace_0.tdms")])
    monkeypatch.setattr(app, "warning", lambda message: pytest.fail(message))
    monkeypatch.setattr(main.pd, "HDFStore", lambda *args, **kwargs: pytest.fail("No HDF to save"))
    app.tab_widget.setCurrentIndex(1)
    app.tab_widget.setCurrentIndex(0)
    assert app.current_tab == 0 and app.hdf_filepath is None
    assert view.btn_send_to_tab1.isEnabled()
    assert app.save_hdf() is True


@pytest.mark.parametrize("factor", [1, 2])
def test_filter_quantities_use_raw_core_and_correct_physical_units(factor):
    values = padded_event(factor=factor).filter_values()
    assert values == pytest.approx({"charge": 14., "duration": 4.,
                                   "current_range": 3., "noise": 1.,
                                   "peak_current": 5., "mean_current": -3.5})


def test_compact_detection_controls_with_one_extended_settings_dialog(app, qapp):
    view = app.plot0
    titles = [view.controls_layout.itemAt(i).widget().title() for i in range(3)]
    assert titles == ["Input files", "Detection parameters", "Filter events"]
    assert [view.controls_layout.itemAt(i).widget().parentWidget() is view.top_controls
            for i in range(3)] == [True, True, True]
    # The settings panels are in windows of their own, not in the row.
    assert view.manual_filter_group.window() is view.window()
    assert view.event_filter_group.parentWidget() is view.top_controls
    dialog_titles = {dialog.windowTitle() for dialog in view._settings_dialogs}
    assert dialog_titles == {"Extended settings"}
    for group in (view.preprocessing_group, view.baseline_group,
                  view.extended_detection_group, view.other_settings_group):
        assert group.window().windowTitle() == "Extended settings"
        assert group.window() is not view.window()
        assert not group.window().isVisible()
    assert view.downsample_input.window() is view.extended_settings_dialog

    buttons = {button.text(): button for button in view.findChildren(QPushButton)}
    buttons["Extended settings\u2026"].click()
    assert view.preprocessing_group.window().isVisible()
    assert "Event filters\u2026" not in buttons

    app.showNormal()
    app.resize(1800, 1000)
    qapp.processEvents()
    assert abs(view.time_increment_input.geometry().center().y()
               - view.input_file_count_label.geometry().center().y()) <= 1
    assert abs(view.input_file_count_label.geometry().center().y()
               - view.btn_toggle_file_inclusion.geometry().center().y()) <= 1
    assert view.detection_parameters_group.geometry().left() > view.file_list.geometry().left()
    assert view.detection_parameters_group.layout().rowCount() == 5
    assert len(view.filter_fields) == 5
    assert "current_range" not in view.filter_fields
    grid = view.event_filter_group.layout()
    assert grid.itemAtPosition(0, 1).widget().text() == "Lower limit"
    assert grid.itemAtPosition(0, 2).widget().text() == "Upper limit"
    assert grid.itemAtPosition(0, 3).widget().text() == "Current event\n(raw trace)"
    groups = {group.title(): group for group in view.findChildren(QGroupBox)}
    assert not any(title.startswith("Current event metrics") for title in groups)
    filters = view.event_filter_group
    for row, (key, (_, lower, upper)) in enumerate(view.filter_fields.items(), 1):
        metric = view.metric_labels[key]
        assert metric.parentWidget() is filters
        assert grid.itemAtPosition(row, 3).widget() is metric
        assert lower.geometry().right() < upper.geometry().left() < metric.geometry().left()
    assert groups["Event exploration"].geometry().top() < view.event_plot.geometry().top()
    assert view.btn_reject_event.parentWidget() is groups["Detection - manual analysis"]
    assert view.apply_filtering_check.parentWidget() is groups["Detection - automatic"]
    assert view.btn_send_to_tab1.parentWidget() is groups["Sending"]
    assert view.apply_filtering_check.isChecked()
    assert view.continuous_detection_check.isChecked()
    assert view.filter_new_events_check.isChecked()
    assert "Shortcuts" not in groups
    assert not hasattr(view, "btn_apply_filters")
    # Leaving the tab puts the settings windows away with it.
    view.on_exit()
    assert not any(dialog.isVisible() for dialog in view._settings_dialogs)
    manual = groups["Detection - manual analysis"]
    filtering = groups["Filtering - manual analysis"]
    automatic = groups["Detection - automatic"]
    sending = groups["Sending"]
    assert filtering.window() is view.event_filter_group.window()
    assert filtering.parentWidget() is view.manual_controls
    # Given the width the row asks for, the four panels sit in one row in
    # order, none squeezed below the width it wanted. The width comes from the
    # layout rather than a number typed here, because the panels are sized in
    # characters: the same panels need more pixels under Segoe UI at 13pt
    # than under the fonts of the other platforms, and a hardcoded window width
    # only tests wrapping on whichever platform it happened to be measured on.
    row = view.output_controls
    shortfall = row.layout().sizeHint().width() - row.width()
    if shortfall > 0:
        app.resize(app.width() + shortfall, app.height())
        qapp.processEvents()
    assert manual.geometry().top() == automatic.geometry().top() == sending.geometry().top()
    assert manual.geometry().right() < filtering.geometry().left()
    assert view.manual_controls.geometry().right() < view.automatic_controls.geometry().left()
    assert automatic.geometry().right() < sending.geometry().left()
    assert sending.width() < manual.width()
    for group in (manual, filtering, automatic, sending):
        assert group.layout().count() == 2
    for group in (manual, filtering, automatic, sending):
        assert group.width() >= group.minimumSizeHint().width()
        assert group.geometry().top() == manual.geometry().top()
    trace = groups["Trace"]
    exploration = groups["Event exploration"]
    assert trace.geometry().right() < exploration.geometry().left()
    assert view.btn_key_controls.parentWidget() is view.trace_tools_group
    assert view.flip_traces_check.parentWidget() is view.preprocessing_group
    assert trace.geometry().right() < view.trace_tools_group.geometry().left()
    assert view.trace_tools_group.geometry().right() < exploration.geometry().left()
    assert exploration.geometry().left() == view.event_plot.geometry().left()
    assert exploration.geometry().right() == view.event_plot.geometry().right()
    assert abs(view.automatic_append_check.geometry().center().y()
               - view.stop_after_input.geometry().center().y()) <= 1
    assert not view.skip_rejected_events_check.isChecked()
    top_height = groups["Input files"].height()
    app.resize(app.width(), 1300)
    qapp.processEvents()
    assert groups["Input files"].height() == top_height


def test_skip_in_both_directions_retains_rejections(app, qtbot):
    view = app.plot0
    events = [make_event(f"Event {i + 1}", "trace_0.tdms", start=10 + 30 * i)
              for i in range(4)]
    events[1].rejection_reasons.add("filter")
    events[2].rejection_reasons.add("manual")
    navigation_setup(view, events, count=1)
    view.show_event(0)
    view.skip_rejected_events_check.setChecked(True)
    qtbot.keyClick(view, Qt.Key.Key_Right)
    assert view.current_event() is events[3]
    assert len(view.events) == 4 and events[1].reject and events[2].reject
    qtbot.keyClick(view, Qt.Key.Key_Left)
    assert view.current_event() is events[0]
    view.skip_rejected_events_check.setChecked(False)
    view.show_event(3)
    qtbot.keyClick(view, Qt.Key.Key_Left)
    assert view.current_event() is events[2]
    view.show_event(0)
    view.btn_next_event.click()
    assert view.current_event() is events[1]


@pytest.mark.parametrize("action", ["on_reject_event_clicked", "on_accept_event_clicked"])
def test_review_skip_stops_at_trace_end_without_continuous_detection(app, monkeypatch, action):
    view = app.plot0
    events = [make_event("Event 1", "trace_0.tdms"),
              make_event("Event 2", "trace_0.tdms", start=40),
              make_event("Event 3", "trace_1.tdms")]
    events[1].reject = True
    navigation_setup(view, events, count=2, detected=(0, 1))
    view.show_event(0)
    view.skip_rejected_events_check.setChecked(True)
    monkeypatch.setattr(view, "build_extractor", lambda: pytest.fail("Must not detect"))
    getattr(view, action)()
    assert view.current_event() is events[0] and view.current_trace_idx == 0
    view.btn_next_event.click()
    assert view.current_event() is events[2]  # Browsing can cross already detected traces.


@pytest.mark.parametrize("last_accepted", [True, False])
@pytest.mark.parametrize("direction", [1, -1])
def test_continuous_skip_detects_and_filters_new_traces(app, monkeypatch, last_accepted, direction):
    view = app.plot0
    original_trace = 0 if direction > 0 else 3
    accepted_trace = 3 if direction > 0 else 0
    original = make_event("Event 1", f"trace_{original_trace}.tdms")
    navigation_setup(view, [original], count=4, detected=(original_trace,))
    def process(trace, manager):
        if trace.get_name() == "trace_2.tdms":
            return  # Empty traces are skipped too.
        amplitude = 1 if last_accepted and trace.get_name() == f"trace_{accepted_trace}.tdms" else 3
        manager.add_event(make_event("Event 1", trace.get_name(), amplitude=amplitude))
    extractor = SimpleNamespace(reset_report=lambda: None, process_trace=process)
    monkeypatch.setattr(view, "build_extractor", lambda: extractor)
    monkeypatch.setattr(view, "detection_settings", lambda _: {})
    view.filter_new_events_check.setChecked(True)
    view.filter_fields["peak_current"][0].setChecked(True)
    view.filter_fields["peak_current"][2].setText("2")
    view.continuous_detection_check.setChecked(True)
    view.skip_rejected_events_check.setChecked(True)
    view.navigate_event(direction)
    assert view.detected_trace_names == set(view.tdms_files)
    assert len(view.events) == 3
    assert view.events[1].rejection_reasons == {"filter"}
    if last_accepted:
        assert view.current_trace_idx == accepted_trace and not view.current_event().reject
    else:
        assert view.current_event() is original and view.current_trace_idx == original_trace


def test_skip_from_trace_without_events_does_not_jump_backwards(app, monkeypatch):
    view = app.plot0
    events = [make_event("Event 1", "trace_0.tdms"), make_event("Event 2", "trace_2.tdms")]
    navigation_setup(view, events, count=3, detected=(0, 1, 2))
    view.show_trace(1)
    view.skip_rejected_events_check.setChecked(True)
    monkeypatch.setattr(view, "build_extractor", lambda: pytest.fail("Must not detect"))
    view.on_next_event_clicked()
    assert view.current_event() is events[1]


def test_peak_magnitude_with_nan_is_rejected():
    event = make_event("Event 1", "trace_0.tdms")
    event.raw[0] = np.nan
    manager = EventManager()
    manager.add_event(event)
    assert np.isnan(event.filter_values()["peak_current"])
    manager.apply_filters({"peak_current": (0., 2.)})
    assert event.reject and event.rejection_reasons == {"filter"}


@pytest.mark.parametrize("key,value", [("charge", 14), ("duration", 4),
                                       ("peak_current", 5), ("mean_current", -3.5), ("noise", 1)])
def test_each_filter_rejects_and_relaxing_limits_restores_events(app, key, value):
    view = app.plot0
    event = padded_event()
    navigation_setup(view, [event], count=1)
    check, lower, upper = view.filter_fields[key]
    check.setChecked(True)
    lower.setText(str(value + 1))
    view.btn_filter_current_trace.click()
    assert event.reject and event.rejection_reasons == {"filter"}
    assert len(view.events) == len(view.event_manager) == 1
    assert not view.btn_send_to_tab1.isEnabled()
    lower.setText(str(value))
    upper.setText(str(value))
    view.btn_filter_current_trace.click()
    assert not event.reject  # Inclusive bounds.
    assert view.btn_send_to_tab1.isEnabled()
    upper.setText(str(value - 1))
    lower.clear()
    view.btn_filter_current_trace.click()
    assert event.reject
    check.setChecked(False)
    view.btn_filter_current_trace.click()
    assert not event.reject


def test_filters_preserve_manual_rejections_and_accept_restores_event(app):
    view = app.plot0
    event = padded_event()
    navigation_setup(view, [event], count=1)
    view.on_reject_event_clicked()
    check, lower, _ = view.filter_fields["charge"]
    check.setChecked(True)
    lower.setText("15")
    view.on_filter_current_trace_clicked()
    assert event.rejection_reasons == {"manual", "filter"}
    view.on_accept_event_clicked()
    assert not event.reject
    view.on_reject_event_clicked()
    check.setChecked(False)
    view.on_filter_current_trace_clicked()
    assert event.rejection_reasons == {"manual"}


@pytest.mark.parametrize("lower,upper", [("abc", ""), ("nan", ""), ("5", "2")])
def test_invalid_filters_leave_existing_rejections_and_applied_limits_unchanged(app, monkeypatch, lower, upper):
    view = app.plot0
    event = padded_event()
    navigation_setup(view, [event], count=1)
    check, low, high = view.filter_fields["charge"]
    check.setChecked(True)
    low.setText("15")
    view.on_filter_current_trace_clicked()
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    low.setText(lower)
    high.setText(upper)
    view.on_filter_current_trace_clicked()
    assert warnings and event.reject
    assert view.event_filters == {"charge": (15., float("inf"))}
    assert view.build_extractor() is not None  # Manual detection does not apply filters.
    before = list(view.events)
    view.on_detect_all_traces_clicked()
    assert view.events == before and len(warnings) == 2


def test_multiple_filters_require_all_checked_limits_and_missing_noise_fails(app):
    view = app.plot0
    event = make_event("Event 1", "trace_0.tdms")
    navigation_setup(view, [event], count=1)
    for key in ("duration", "noise"):
        check, _, _ = view.filter_fields[key]
        check.setChecked(True)
    view.on_filter_current_trace_clicked()
    assert event.reject  # Noise is unavailable when there is no padding.
    view.filter_fields["noise"][0].setChecked(False)
    view.on_filter_current_trace_clicked()
    assert not event.reject


def test_rejected_overlay_and_gallery_are_red_and_reset_on_restore(app, qtbot):
    view = app.plot0
    event = padded_event()
    navigation_setup(view, [event, padded_event("Event 2")], count=1)
    view.show_event(0)
    view.on_reject_event_clicked()
    view.show_event(0)
    overlays = [item for item in view.trace_plot.items() if isinstance(item, pg.LinearRegionItem)]
    assert len(overlays) == 3  # Both retained events plus the selection.
    rejected_color = next(item.lines[0].pen.color() for item in overlays
                          if item is not view.current_event_region and item.lines[0].pen.color().red() > 100)
    assert rejected_color.red() > rejected_color.green()
    selection_color = view.current_event_region.lines[0].pen.color()
    assert selection_color.getRgb() == (224, 27, 36, 255)
    assert view.current_event_arrow.opts["brush"].color().getRgb() == (255, 123, 5, 255)
    assert view.current_event_arrow.opts["headLen"] == pytest.approx(22.4)
    assert view.event_plot.backgroundBrush().color().getRgb()[:3] == (255, 240, 240)
    assert "Rejected event" in view.event_plot.plotItem.titleLabel.text
    assert "#b02020" in view.event_plot.plotItem.titleLabel.item.toHtml()
    assert view.event_at(sum(view._event_span(event)) / 2) is event
    view.setFocus()
    qtbot.keyClick(view, Qt.Key.Key_Right)
    assert view.current_event_idx == 1
    qtbot.keyClick(view, Qt.Key.Key_Left)
    assert view.events[view.current_event_idx] is event
    view.on_accept_event_clicked()
    assert not event.reject
    assert view.event_plot.backgroundBrush().color().getRgb()[:3] == (255, 255, 255)
    assert "Rejected event" not in view.event_plot.plotItem.titleLabel.text
    view.show_event(0)
    assert view.current_event_region.lines[0].pen.color().getRgb() == (87, 227, 137, 255)
    assert view.current_event_arrow.opts["brush"].color().getRgb() == (255, 123, 5, 255)
    assert view.trace_plot.listDataItems()[0].opts["pen"] == "k"
    assert view.event_plot.listDataItems()[0].opts["pen"] == "k"


@pytest.mark.parametrize("representation", [tab0.RAW, tab0.DOWNSAMPLED])
def test_export_excludes_rejected_samples_timing_and_provenance(app, monkeypatch, representation):
    view = app.plot0
    accepted = padded_event("Event 2", factor=2)
    rejected = make_event("Event 1", "trace_0.tdms", increment=1e-4)
    rejected.reject = True  # Different timing must not prevent exporting accepted events.
    navigation_setup(view, [rejected, accepted], count=1)
    view.send_format_combo.setCurrentText(representation)
    monkeypatch.setattr(view, "_confirm_replace_tab1_data", lambda _: True)
    view.on_send_to_tab1_clicked()
    assert app.plot1.numfiles == 1
    downsampled = representation == tab0.DOWNSAMPLED
    expected = accepted.ds_offset_corrected() if downsampled else accepted.raw_offset_corrected()
    np.testing.assert_array_equal(app.plot1.raw_traces_mem[0], expected)
    assert app.plot1.trace_sources == ["trace_0.tdms:20-23"]
    assert app.plot1.sample_rate_khz == (500 if downsampled else 1000)
    assert app.plot1.numpoints_start_end == (1 if downsampled else 2)
    assert app.plot1.tab0_event_bounds == [accepted.limit_indices(downsampled=downsampled)]
    assert len(view.events) == 2 and rejected.reject


def test_all_rejected_export_is_blocked_without_replacing_tab1(app, monkeypatch):
    view = app.plot0
    navigation_setup(view, [padded_event()], count=1)
    view.on_reject_event_clicked()
    messages = []
    monkeypatch.setattr(view, "warning", messages.append)
    monkeypatch.setattr(view, "_confirm_replace_tab1_data", lambda _: pytest.fail("Nothing to export"))
    view.on_send_to_tab1_clicked()
    assert "No accepted events" in messages[0]
    assert not app.plot1.data_loaded


def test_detection_provenance_is_saved_from_used_settings(app, monkeypatch, tmp_path):
    view = app.plot0
    event = padded_event()
    navigation_setup(view, [event], count=1)
    used = view.settings_with_filters(
        view.detection_settings(view.build_extractor()), {"duration": (1., 100.)}
    )
    view.trace_detection_settings[event.file] = used
    view.threshold_input.setText("0.9")  # Editing the UI must not change provenance.
    monkeypatch.setattr(view, "_confirm_replace_tab1_data", lambda _: True)
    manager = view.event_manager
    view.on_send_to_tab1_clicked()
    assert app.plot1.detection_parameters == used
    view.trace_detection_settings[event.file]["filters"]["duration"]["max"] = 200.
    assert app.plot1.detection_parameters["filters"]["duration"]["max"] == 100.
    path = tmp_path / "detection_parameters.h5"
    app.plot1.write_program_attributes_to_hdf(str(path))
    with tb.open_file(path) as hdf:
        import json
        assert json.loads(hdf.root.program_attributes._v_attrs.detection_parameters) == app.plot1.detection_parameters
        assert not hasattr(hdf.root.program_attributes._v_attrs, "tab0_event_bounds")
    app.hdf_filepath = str(path)
    app.plot1.import_hdf_data()
    assert view.event_manager is manager
    assert view.events == [event] and app.plot1.tab0_event_bounds is None


def test_detection_dictionary_keeps_global_settings_and_filters(app):
    view = app.plot0
    events = [padded_event(), make_event("Event 2", "trace_1.tdms")]
    navigation_setup(view, events)
    settings = {"threshold": -0.1, "decimate factor": 2}
    view.trace_detection_settings = {event.file: dict(settings) for event in events}
    view.apply_manual_filters([events[0]], limits={"duration": (1., 100.)})
    snapshot = view.detection_parameters_for_events(events)
    assert "sources" not in snapshot
    assert snapshot["filters"] == {"duration": {"min": 1., "max": 100.}}
    assert snapshot["threshold"] == -0.1
    view.apply_manual_filters([events[0]], limits={})
    assert view.detection_parameters_for_events(events) == settings


@pytest.mark.parametrize("rule,limit,reason", [("reject kickouts", "kickout range", "kickout"),
                                              ("skip noisy traces", "noise limit", "noisy trace")])
def test_detection_rejection_retains_extracted_events(rule, limit, reason):
    raw = np.tile([1., 1.02], 1000)
    raw[700:750] = np.tile([0.5, 0.6], 25)
    trace = Trace(raw, "test.tdms")
    trace.set_time_increment(1e-6)
    traces = TracesManager()
    traces.add_trace(trace)
    rules = EventRules(["decimate factor", "dip tolerance", "event padding", rule, limit],
                       [1, 3, 100, True, 0.001])
    extractor = EventExtractor(traces, rules, MorphologicalEstimator(kernel_size=501))
    manager = extractor.process_all_traces()
    assert len(manager) >= 1
    assert all(event.reject and reason in event.rejection_reasons for event in manager.events.values())
    assert not manager.accepted_events


def test_manual_continuous_detection_retains_reviews_and_filters_apply_only_on_request(app):
    view = app.plot0
    navigation_setup(view, [padded_event()])
    for trace in view.traces_manager:
        raw = np.ones(2000)
        raw[700:750] = 0.5
        trace.data = raw
    view.decimate_input.setText("1")
    view.rank_kernel_input.setText("501")
    view.dip_tolerance_input.setText("3")
    view.event_padding_input.setText("100")
    check, lower, _ = view.filter_fields["duration"]
    check.setChecked(True)
    lower.setText("1000")
    view.on_detect_this_trace_clicked()
    assert view.events and not any(event.reject for event in view.events)
    view.on_filter_current_trace_clicked()
    assert all(event.reject for event in view.events)
    view.show_event(len(view.events) - 1)
    restored = view.events[view.current_event_idx]
    view.on_accept_event_clicked()
    assert not restored.reject
    view.continuous_detection_check.setChecked(True)
    view.on_next_event_clicked()
    assert any(event.file == "trace_1.tdms" for event in view.events)
    assert not any(event.reject for event in view.events if event.file == "trace_1.tdms")
    assert not restored.reject  # New detection preserves an explicit restore.
    view.on_filter_current_trace_clicked()
    assert all(event.reject for event in view.events if event is not restored)
    assert not restored.reject  # Current-trace filtering cannot change another source.


def test_accept_retains_identity_when_browsing_back_renumbers_events(app, monkeypatch):
    view = app.plot0
    event = padded_event(source="trace_1.tdms")
    navigation_setup(view, [event], detected=(1,))
    view.on_reject_event_clicked()
    mock_detection(monkeypatch, view)
    view.continuous_detection_check.setChecked(True)
    view.on_prev_event_clicked()
    assert event.name == "Event 2" and event.reject
    assert len(view.events) == 2
    view.show_event(view.events.index(event))
    view.continuous_detection_check.setChecked(False)
    view.on_accept_event_clicked()
    assert view.events[view.current_event_idx] is event
    assert not event.reject
    assert len(view.event_manager) == 2


def test_manager_remove_flags_instead_of_deleting():
    manager = EventManager()
    event = padded_event()
    manager.add_event(event)
    assert manager.remove_event(event.name) is event
    assert event.reject and len(manager) == 1
    assert manager.remove_event("missing") is None
    manager.set_rejected(event.name, False)
    assert manager.accepted_events == [event]


@pytest.mark.parametrize("key", [Qt.Key.Key_Q, Qt.Key.Key_E])
@pytest.mark.parametrize("continuous", [False, True])
def test_q_e_detect_only_in_continuous_mode_and_preserve_other_events(app, qtbot, monkeypatch, key, continuous):
    view = app.plot0
    held = make_event("Event 1", "trace_1.tdms")
    held.reject = True
    navigation_setup(view, [held], detected=(1,))
    mock_detection(monkeypatch, view)
    view.continuous_detection_check.setChecked(continuous)
    view.setFocus()
    qtbot.keyClick(view, key)
    assert view.current_trace_idx == (0 if key == Qt.Key.Key_Q else 2)
    assert held in view.events and held.reject
    assert len(view.events) == (2 if continuous else 1)
    view.show_event(view.events.index(held))
    assert view.current_event() is held


@pytest.mark.parametrize("key", [Qt.Key.Key_A, Qt.Key.Key_R])
@pytest.mark.parametrize("continuous", [False, True])
def test_r_a_advance_events_and_obey_trace_boundary_mode(app, qtbot, monkeypatch, key, continuous):
    view = app.plot0
    events = [make_event("Event 1", "trace_0.tdms"),
              make_event("Event 2", "trace_0.tdms", start=40)]
    navigation_setup(view, events)
    mock_detection(monkeypatch, view)
    view.continuous_detection_check.setChecked(continuous)
    view.show_event(0)
    view.setFocus()
    qtbot.keyClick(view, key)
    assert view.current_event() is events[1]
    assert events[0].reject == (key == Qt.Key.Key_R)
    qtbot.keyClick(view, key)
    assert events[1].reject == (key == Qt.Key.Key_R)
    assert len(view.events) == (3 if continuous else 2)
    assert view.current_trace_idx == (1 if continuous else 0)
    assert all(event in view.events for event in events)


@pytest.mark.parametrize("continuous", [False, True])
def test_f_rejects_entire_trace_and_advances_with_detection_only_when_enabled(app, qtbot, monkeypatch, continuous):
    view = app.plot0
    events = [make_event("Event 1", "trace_0.tdms"),
              make_event("Event 2", "trace_0.tdms", start=40)]
    navigation_setup(view, events)
    mock_detection(monkeypatch, view)
    view.continuous_detection_check.setChecked(continuous)
    view.setFocus()
    qtbot.keyClick(view, Qt.Key.Key_F)
    assert all(event.reject and "trace" in event.rejection_reasons for event in events)
    assert view.current_trace_idx == 1
    assert len(view.events) == (3 if continuous else 2)
    view.on_prev_trace_clicked()
    assert view.current_trace_idx == 0
    assert all(event in view.events and event.reject for event in events)
    assert len(view.events) == (3 if continuous else 2)  # Review decisions survive revisiting.


def test_manual_redetection_replaces_only_current_source_and_keeps_other_reviews(app, monkeypatch):
    view = app.plot0
    old = make_event("Event 1", "trace_0.tdms")
    retained = make_event("Event 2", "trace_1.tdms")
    retained.reject = True
    navigation_setup(view, [old, retained], detected=(0, 1))
    view.show_event(0)
    mock_detection(monkeypatch, view)
    view.threshold_input.setText("-0.1")
    view.on_detect_this_trace_clicked()
    assert old not in view.events and retained in view.events
    assert retained.reject and view.current_event().file == "trace_0.tdms"
    assert len(view.events) == 2 and len({event.name for event in view.events}) == 2
    replacement = view.current_event()
    view.on_detect_this_trace_clicked()
    assert replacement not in view.events and retained in view.events
    assert len(view.events) == 2


def test_failed_redetection_preserves_existing_events_and_rejections(app, monkeypatch):
    view = app.plot0
    old = padded_event()
    old.reject = True
    navigation_setup(view, [old])
    mock_detection(monkeypatch, view)
    def fail_partway(trace, manager):
        manager.add_event(padded_event("Partial event"))
        raise RuntimeError("Synthetic failure")
    extractor = view.build_extractor()
    extractor.process_trace = fail_partway
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    view.on_detect_this_trace_clicked()
    assert "Synthetic failure" in warnings[0]
    assert view.events == [old] and old.reject
    assert view.event_manager.events == {old.name: old}


def test_redetecting_empty_trace_clears_only_that_sources_events(app, monkeypatch):
    view = app.plot0
    old = make_event("Event 1", "trace_0.tdms")
    retained = make_event("Event 2", "trace_1.tdms")
    navigation_setup(view, [old, retained], detected=(0, 1))
    view.show_event(0)
    mock_detection(monkeypatch, view, empty=("trace_0.tdms",))
    view.on_detect_this_trace_clicked()
    assert view.events == [retained]
    assert view.current_trace_idx == 0 and view.current_event() is None
    assert not view.btn_reject_event.isEnabled()
    assert view.btn_send_to_tab1.isEnabled()  # Other trace's accepted event is retained.


@pytest.mark.parametrize("apply_filtering", [False, True])
def test_automatic_detection_replaces_manual_analysis_and_optionally_applies_filters(app, monkeypatch, apply_filtering):
    view = app.plot0
    old = padded_event()
    old.reject = True
    navigation_setup(view, [old])
    mock_detection(monkeypatch, view)
    check, lower, _ = view.filter_fields["duration"]
    check.setChecked(True)
    lower.setText("1000")
    # Disabled rows must not influence the run even if their bounds are invalid.
    view.filter_fields["charge"][1].setText("invalid")
    view.apply_filtering_check.setChecked(apply_filtering)
    monkeypatch.setattr(tab0.QMessageBox, "question", lambda *args: tab0.QMessageBox.StandardButton.Yes)
    view.on_detect_all_traces_clicked()
    assert old not in view.events
    assert len(view.events) == 3
    assert all(event.reject == apply_filtering for event in view.events)
    assert not any("manual" in event.rejection_reasons for event in view.events)
    assert view.detected_trace_names == set(view.tdms_files)


def test_clear_all_events_keeps_input_files_and_removes_analysis_flags(app, monkeypatch):
    view = app.plot0
    navigation_setup(view, [padded_event()])
    inputs = list(view.tdms_files)
    traces = view.traces_manager
    view.rejected_trace_names.add(inputs[0])
    view.btn_clear_events.click()
    assert view.tdms_files == inputs and view.traces_manager is traces
    assert not view.events and view.event_manager is None
    assert not view.detected_trace_names and not view.rejected_trace_names
    assert not view.detected_traces and not view.trace_detection_settings
    assert not view.btn_send_to_tab1.isEnabled()
    assert view.btn_detect_this_trace.isEnabled()
    assert view.status_label.text() != "No files selected."
    assert not view.event_plot.listDataItems()
    mock_detection(monkeypatch, view)
    view.on_detect_this_trace_clicked()
    assert len(view.events) == 1


def test_current_metrics_and_caption_follow_selection_without_filename(app):
    view = app.plot0
    first = padded_event(factor=2)
    second = make_event("Event 2", "trace_0.tdms", start=40, amplitude=2)
    navigation_setup(view, [first, second], count=1)
    view.show_event(0)
    assert {key: float(label.text()) for key, label in view.metric_labels.items()} == pytest.approx(
        {"charge": 14, "duration": 4, "peak_current": 5, "noise": 1, "mean_current": -3.5}
    )
    caption = view.event_plot.plotItem.titleLabel.text
    assert "1 / 2" in caption and "samples 20-23" in caption
    assert "trace_0.tdms" not in caption
    view.on_next_event_clicked()
    assert float(view.metric_labels["mean_current"].text()) == -2
    assert view.metric_labels["noise"].text() == "--"
    assert "2 / 2" in view.event_plot.plotItem.titleLabel.text


def test_mixed_decimation_intervals_are_not_exported_as_one_rate(app, monkeypatch):
    view = app.plot0
    navigation_setup(view, [padded_event(), padded_event("Event 2", factor=2)], count=1)
    view.send_format_combo.setCurrentText(tab0.DOWNSAMPLED)
    messages = []
    monkeypatch.setattr(view, "warning", messages.append)
    view.on_send_to_tab1_clicked()
    assert "different sample intervals" in messages[0]
    assert not app.plot1.data_loaded


def test_continuous_defaults_and_blockade_magnitude_controls(app):
    view = app.plot0
    assert view.continuous_detection_check.isChecked()
    assert view.filter_new_events_check.isChecked()
    assert view.read_event_filters() == {
        "charge": (5., 5000.),
        "duration": (50., float("inf")),
        "peak_current": (float("-inf"), 2.),
    }
    assert view.filter_fields["charge"][1].text() == "5"
    assert view.filter_fields["charge"][2].text() == "5000"
    assert view.filter_fields["duration"][1].text() == "50"
    assert view.filter_fields["noise"][2].text() == "0.01"
    assert view.threshold_input.text() == "0.1"
    assert view.build_rules()["threshold"] == -0.1
    assert view.read_threshold() == -0.1
    assert view.edge_sigma_input.text() == "2.0"
    assert view.build_rules()["edge noise sigma"] == 2.
    view.edge_sigma_input.setText("1.5")
    assert view.build_rules()["edge noise sigma"] == 1.5
    view.threshold_input.setText("-0.2")
    assert view.build_rules()["threshold"] == view.read_threshold() == -0.2
    check, lower, upper = view.filter_fields["peak_current"]
    assert check.isChecked() and lower.text() == ""
    assert float(upper.text()) == 2.
    for key, (other_check, _, _) in view.filter_fields.items():
        if key != "peak_current":
            other_check.setChecked(False)
    assert view.read_event_filters() == {"peak_current": (float("-inf"), 2.)}
    assert view.btn_select_input.text() == "Load traces"


def test_initial_load_applies_default_limits_without_editing_fields(app, monkeypatch, tmp_path):
    view = app.plot0
    sources, _ = continuous_load_setup(view, monkeypatch, tmp_path, count=1)
    cases = [(100, 1, False), (100, 0.01, True), (20, 1, True),
             (6000, 1, True), (100, 3, True), (64, 0.125, False), (5000, 1, False)]
    events = [make_event(f"Event {index + 1}", sources[0], length=length, amplitude=amplitude)
              for index, (length, amplitude, _) in enumerate(cases)]
    def process(trace, manager):
        for event in events:
            manager.add_event(event)
    view.build_extractor().process_trace = process
    view.on_select_files_clicked()
    assert view.events == events
    assert [event.reject for event in events] == [reject for _, _, reject in cases]
    assert all(event.rejection_reasons == ({"filter"} if event.reject else set())
               for event in events)


def test_current_trace_filter_preserves_other_traces_and_manual_rejections(app):
    view = app.plot0
    current = make_event("Event 1", "trace_0.tdms", amplitude=3)
    manual = make_event("Event 2", "trace_0.tdms", start=40)
    manual.reject = True
    other = make_event("Event 3", "trace_1.tdms", amplitude=3)
    navigation_setup(view, [current, manual, other], detected=(0, 1))
    check, _, upper = view.filter_fields["peak_current"]
    check.setChecked(True)
    upper.setText("2")
    view.show_event(0)
    view.btn_filter_current_trace.click()
    assert current.rejection_reasons == {"filter"}
    assert manual.rejection_reasons == {"manual"}
    assert not other.reject
    assert view.current_event() is current


@pytest.mark.parametrize("confirm", [False, True])
def test_filter_all_confirmation_overrides_decisions_only_after_yes(app, monkeypatch, confirm):
    view = app.plot0
    accepted = make_event("Event 1", "trace_0.tdms", amplitude=3)
    rejected = make_event("Event 2", "trace_1.tdms", amplitude=1)
    rejected.rejection_reasons.update(("manual", "trace"))
    navigation_setup(view, [accepted, rejected], detected=(0, 1))
    view.rejected_trace_names.add("trace_1.tdms")
    view.event_filters = {"duration": (10., 100.)}
    before_limits = dict(view.event_filters)
    check, _, upper = view.filter_fields["peak_current"]
    check.setChecked(True)
    upper.setText("2")
    dialogs = []
    def answer(*args):
        dialogs.append(args)
        return tab0.QMessageBox.StandardButton.Yes if confirm else tab0.QMessageBox.StandardButton.No
    monkeypatch.setattr(tab0.QMessageBox, "question", answer)
    view.btn_filter_all_events.click()
    assert len(dialogs) == 1
    assert "override manual" in dialogs[0][2]
    assert dialogs[0][-1] == tab0.QMessageBox.StandardButton.No
    if confirm:
        assert accepted.rejection_reasons == {"filter"}
        assert not rejected.reject
        assert not view.rejected_trace_names
        assert view.event_filters == {"peak_current": (float("-inf"), 2.)}
    else:
        assert not accepted.reject
        assert rejected.rejection_reasons == {"manual", "trace"}
        assert view.rejected_trace_names == {"trace_1.tdms"}
        assert view.event_filters == before_limits
    assert view.events == [accepted, rejected]


def test_filter_all_with_no_enabled_limits_accepts_all_after_confirmation(app, monkeypatch):
    view = app.plot0
    event = padded_event()
    event.reject = True
    navigation_setup(view, [event], count=1)
    monkeypatch.setattr(tab0.QMessageBox, "question", lambda *args: tab0.QMessageBox.StandardButton.Yes)
    view.on_filter_all_events_clicked()
    assert not event.reject
    assert view.sending_status_label.text() == "Sending 1 of 1 detected events."


@pytest.mark.parametrize("filter_new", [False, True])
def test_manual_new_trace_filtering_is_optional_and_does_not_reapply_on_revisit(app, monkeypatch, filter_new):
    view = app.plot0
    retained = make_event("Event 1", "trace_0.tdms", amplitude=3)
    navigation_setup(view, [retained])
    mock_detection(monkeypatch, view)
    check, lower, _ = view.filter_fields["peak_current"]
    check.setChecked(True)
    lower.setText("2")  # New 1 nA event fails; retained manually accepted 3 nA event remains as-is.
    view.filter_new_events_check.setChecked(filter_new)
    view.continuous_detection_check.setChecked(True)
    view.on_next_trace_clicked()
    new = view.current_event()
    assert new.file == "trace_1.tdms" and new.reject == filter_new
    assert retained in view.events and not retained.reject
    view.on_accept_event_clicked()
    assert not new.reject
    view.on_prev_trace_clicked()
    lower.setText("4")  # Both would now fail if previous reviews were filtered again.
    view.on_next_trace_clicked()
    assert new in view.events and not new.reject
    assert not retained.reject


def test_invalid_new_trace_filters_leave_detection_and_existing_review_unchanged(app, monkeypatch):
    view = app.plot0
    event = padded_event()
    navigation_setup(view, [event])
    mock_detection(monkeypatch, view)
    view.filter_new_events_check.setChecked(True)
    check, lower, _ = view.filter_fields["charge"]
    check.setChecked(True)
    lower.setText("invalid")
    view.continuous_detection_check.setChecked(True)
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    view.on_next_trace_clicked()
    assert warnings and view.events == [event] and not event.reject
    assert view.current_trace_idx == 0
    view.filter_new_events_check.setChecked(False)
    view.on_next_trace_clicked()
    assert view.current_trace_idx == 1 and len(view.events) == 2


def test_filter_actions_are_available_after_automatic_analysis(app, monkeypatch):
    view = app.plot0
    navigation_setup(view, [padded_event()])
    mock_detection(monkeypatch, view)
    view.filter_new_events_check.setChecked(True)
    view.apply_filtering_check.setChecked(False)
    check, lower, _ = view.filter_fields["duration"]
    check.setChecked(True)
    lower.setText("1000")
    monkeypatch.setattr(tab0.QMessageBox, "question", lambda *args: tab0.QMessageBox.StandardButton.Yes)
    view.on_detect_all_traces_clicked()
    assert view.analysis_mode == "automatic"
    assert view.manual_filter_group.isEnabled()
    assert not any(event.reject for event in view.events)
    view.btn_filter_current_trace.click()
    assert view.current_event().rejection_reasons == {"filter"}
    view.btn_filter_all_events.click()
    assert all(event.rejection_reasons == {"filter"} for event in view.events)
    view.on_detect_this_trace_clicked()
    assert view.analysis_mode == "manual" and view.manual_filter_group.isEnabled()
    assert view.current_event().reject


def test_clicking_file_list_loads_selected_lazy_trace(app, qtbot):
    view = app.plot0
    view.continuous_detection_check.setChecked(False)
    view.tdms_files = ["first.tdms", "second.tdms"]
    loads = []
    def loader(source):
        loads.append(source)
        return np.ones(2000)
    view.traces_manager = TracesManager()
    for source in view.tdms_files:
        view.traces_manager.add_trace(Trace(None, source, loader=loader))
    view._refresh_file_list()
    view._set_trace_controls_enabled(True)
    view.show_trace(0)
    item = view.file_list.item(1)
    qtbot.mouseClick(view.file_list.viewport(), Qt.MouseButton.LeftButton,
                    pos=view.file_list.visualItemRect(item).center())
    assert view.current_trace_idx == 1
    # Showing a trace also reads its neighbours, because the baseline over its
    # own samples is estimated with theirs attached either side rather than
    # with the trace mirrored back on itself. What matters is that a neighbour
    # read only for that context is released again, and that its edge is then
    # held so the file is not read once per visit.
    assert set(loads) == {"first.tdms", "second.tdms"}
    assert not view.traces_manager[0].is_loaded
    before = len(loads)
    view.show_trace(0)
    view.show_trace(1)
    assert loads[before:] == ["first.tdms", "second.tdms"], (
        "a revisit should read only its own file, the neighbour edge being held"
    )
    assert item.toolTip() == "second.tdms"
    assert view.current_folder_label.text() == f"Current folder: {tab0.os.getcwd()}"
    assert view.input_file_count_label.text() == "2 files in folder"


def test_clicking_new_file_uses_continuous_detection_and_new_filters(app, monkeypatch):
    view = app.plot0
    navigation_setup(view, [padded_event()])
    mock_detection(monkeypatch, view)
    view._refresh_file_list()
    view.continuous_detection_check.setChecked(True)
    view.filter_new_events_check.setChecked(True)
    check, lower, _ = view.filter_fields["duration"]
    check.setChecked(True)
    lower.setText("1000")
    view.file_list.itemClicked.emit(view.file_list.item(1))
    assert view.current_trace_idx == 1 and view.current_event().reject
    assert len(view.events) == 2


def test_sending_counts_follow_review_and_manual_detection_status_is_short(app, monkeypatch):
    view = app.plot0
    navigation_setup(view, [make_event("Event 1", "trace_0.tdms"),
                            make_event("Event 2", "trace_0.tdms", start=40)], count=1)
    assert view.sending_status_label.text() == "Sending 2 of 2 detected events."
    view.show_event(0)
    view.on_reject_event_clicked()
    assert view.sending_status_label.text() == "Sending 1 of 2 detected events."
    assert "to send" not in view.detection_status_label.text()
    mock_detection(monkeypatch, view)
    view.on_detect_this_trace_clicked()
    assert view.detection_status_label.text() == "Detection complete."
    assert "trace_0.tdms" not in view.detection_status_label.text()
    assert view.sending_status_label.text() == "Sending 1 of 1 detected events."
    view.block_sending()
    assert view.sending_status_label.text() == "Sending 0 of 1 detected events."


def test_all_key_controls_button_lists_active_shortcuts(app, monkeypatch):
    dialogs = []
    monkeypatch.setattr(tab0.QMessageBox, "information", lambda *args: dialogs.append(args))
    view = app.plot0
    view.btn_key_controls.click()
    assert dialogs[0][1] == "All key controls"
    for keys, action in tab0._SHORTCUTS:
        assert keys in dialogs[0][2] and action in dialogs[0][2]
    assert "q" in view.btn_prev_trace.text() and "e" in view.btn_next_trace.text()
    assert "r" in view.btn_reject_event.text() and "f" in view.btn_reject_trace.text()
    for button in (view.btn_accept_event, view.btn_next_event):
        assert "a" in button.text() and "\u2192" in button.text()


def test_positive_threshold_and_peak_limit_reject_deep_real_blockade(app):
    view = app.plot0
    for check, _, _ in view.filter_fields.values():
        check.setChecked(False)
    view.filter_fields["peak_current"][0].setChecked(True)
    view.filter_fields["peak_current"][2].setText("2")
    view.tdms_files = ["synthetic.tdms"]
    view.traces_manager = TracesManager()
    raw = np.ones(2000)
    raw[700:750] = -2  # 3 nA blockade depth.
    raw[1300:1350] = 0.95  # 0.05 nA dip stays below the 0.1 nA depth threshold.
    view.traces_manager.add_trace(Trace(raw, view.tdms_files[0]))
    view.decimate_input.setText("1")
    view.rank_kernel_input.setText("501")
    view.dip_tolerance_input.setText("3")
    view.event_padding_input.setText("100")
    view.on_detect_this_trace_clicked()
    assert len(view.events) == 1
    assert view.events[0].filter_values()["peak_current"] == pytest.approx(3.)
    assert view.events[0].rejection_reasons == {"filter"}
