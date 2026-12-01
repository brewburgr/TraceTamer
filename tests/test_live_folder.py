"""TDMS readiness gates and incremental, unlimited plotting runs."""

import ctypes
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtGui import QFont, QFontDatabase

from support import make_event, mock_detection
from tracetamer import tab0_pyqtgraph as tab0
from tracetamer.extractor_utils import live_folder, traces, utils
from tracetamer.extractor_utils.events import EventManager


def recording(folder, name, age=30):
    path = folder / name
    path.write_bytes(b"recording")
    timestamp = time.time() - age
    os.utime(path, (timestamp, timestamp))
    return str(path)


def test_age_and_writer_gates_include_older_pending_and_final_file(tmp_path):
    older = recording(tmp_path, "a.tdms", age=50)
    recent = recording(tmp_path, "b.TDMS", age=2)
    recording(tmp_path, "b.tdms_index")
    states, calls = {}, []
    closed = set()
    def probe(path):
        calls.append(path)
        return path in closed
    live_folder.scan_tdms_folder(tmp_path, states, 10, probe=probe)
    assert set(states) == {older, recent}
    assert calls == [older]  # Age is checked before probing.
    assert "Writer open" in states[older].reason
    assert "Recently modified" in states[recent].reason
    closed.add(older)
    live_folder.scan_tdms_folder(tmp_path, states, 10, probe=probe)
    assert states[older].ready
    calls.clear()
    os.utime(recent, (time.time() - 20,) * 2)
    closed.add(recent)
    live_folder.scan_tdms_folder(tmp_path, states, 10, probe=probe)
    assert calls == [recent]  # Verified older file needs no repeated probe.
    assert states[recent].ready  # No successor needed for the final file.


def test_modified_missing_and_probe_race_stay_pending(tmp_path):
    path = recording(tmp_path, "a.tdms")
    states = {}
    live_folder.scan_tdms_folder(tmp_path, states, 10, probe=lambda _: True)
    with open(path, "ab") as output:
        output.write(b"more")
    changed, _ = live_folder.scan_tdms_folder(tmp_path, states, 10, probe=lambda _: True)
    assert changed == {path} and not states[path].ready
    os.utime(path, (time.time() - 30,) * 2)
    def racing_probe(source):
        with open(source, "ab") as output:
            output.write(b"race")
        return True
    changed, _ = live_folder.scan_tdms_folder(tmp_path, states, 10, probe=racing_probe)
    assert path in changed and not states[path].ready
    assert "changed during" in states[path].reason
    os.remove(path)
    _, errors = live_folder.scan_tdms_folder(tmp_path, states, 10, probe=lambda _: True)
    assert "missing" in states[path].reason
    assert errors and path in states


@pytest.mark.skipif(sys.platform != "win32", reason="Windows sharing semantics")
def test_real_windows_writer_probe_releases_its_handle(tmp_path):
    from ctypes import wintypes
    path = recording(tmp_path, "writer.tdms")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    handle = create(path, 0x40000000, 3, None, 3, 0, None)  # Open writer, old mtime.
    assert handle != ctypes.c_void_p(-1).value
    try:
        assert not utils.tdms_writer_closed(path)
    finally:
        assert close(handle)
    assert utils.tdms_writer_closed(path)
    # A successful probe must not leave a deny-write handle behind.
    with open(path, "ab") as output:
        output.write(b"writable")
    with pytest.raises(OSError):
        utils.tdms_writer_closed(str(tmp_path / "missing.tdms"))


@pytest.fixture
def monitor(app, monkeypatch, tmp_path):
    view = app.plot0
    monkeypatch.setattr(tab0, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(live_folder, "tdms_writer_closed", lambda _: True)
    reads = []
    def load(path):
        reads.append(path)
        return -np.ones(200), 1.25
    monkeypatch.setattr(traces, "get_data_and_timing", load)
    monkeypatch.setattr(tab0.TdmsFile, "read_metadata",
                        lambda *args, **kwargs: pytest.fail("Discovery opened TDMS metadata"))
    monkeypatch.setattr(view, "warning", lambda message: pytest.fail(message))
    view.input_format_combo.setCurrentText(tab0.TDMS_FOLDER)
    view._selected_tdms_folder = str(tmp_path)
    view.update_folder_check.setChecked(True)
    view._folder_timer.stop()
    view.continuous_detection_check.setChecked(False)
    view.trace_view_combo.setCurrentText(tab0.RAW)
    yield view, reads
    view._folder_timer.stop()
    view._plotting_timer.stop()
    view._plotting_run = None


def test_refresh_preserves_objects_manual_exclusion_selection_zoom_and_metadata(monitor, tmp_path):
    view, reads = monitor
    b = recording(tmp_path, "b.tdms")
    view.refresh_selected_folder()
    assert reads == []
    view.show_trace(0)
    trace = view.traces_manager[0]
    trace.include = False
    view.trace_plot.setRange(xRange=(2e-6, 30e-6), yRange=(-2, 1), padding=0)
    previous = view.trace_plot.getViewBox().viewRange()
    event = make_event("kept", b)
    view.events = [event]
    view.event_manager = EventManager()
    view.event_manager.add_event(event)
    view.detected_trace_names.add(b)
    a = recording(tmp_path, "a.tdms")
    view.refresh_selected_folder()
    assert view.tdms_files == [a, b]
    assert view.traces_manager[1] is trace
    assert trace.experiment_time_offset == 1.25 and not trace.include
    assert view.current_trace_idx == view.file_list.currentRow() == 1
    assert view.traces_manager.current_file_idx == 1
    assert view.detected_traces == {1} and view.events == [event]
    np.testing.assert_allclose(view.trace_plot.getViewBox().viewRange(), previous)
    assert reads == [b]


def test_pending_never_reads_preview_metadata_detection_neighbours_or_export(monitor, tmp_path, monkeypatch):
    view, reads = monitor
    a = recording(tmp_path, "a.tdms")
    b = recording(tmp_path, "b.tdms")
    monkeypatch.setattr(live_folder, "tdms_writer_closed", lambda path: path != b)
    view.refresh_selected_folder()
    pending = view.traces_manager[1]
    assert not pending.include and pending.manual_include
    assert view.file_list.item(1).font().strikeOut()
    assert view.file_list.item(1).foreground().color().name() == "#db7900"
    view.show_trace(1)
    view.refresh_trace_plot()
    view.on_get_increment_clicked()
    assert not view.detect_trace(1)
    assert reads == []
    with pytest.raises(PermissionError):
        pending.get_data()
    with pytest.raises(PermissionError):
        view.traces_manager._edge_samples(1, "head", 20)
    assert view.traces_manager.context_for(0, 20)[1].size == 0
    event = make_event("pending", b)
    view.events = [event]
    assert not view.accepted_events()
    # A manual toggle cannot bypass timing safety. It survives the release.
    view.on_toggle_file_inclusion_clicked()
    assert not pending.manual_include
    view.update_folder_check.setChecked(False)
    view.show_trace(1)
    assert reads == [] and pending.read_block_reason
    monkeypatch.setattr(live_folder, "tdms_writer_closed", lambda _: True)
    view.update_folder_check.setChecked(True)
    view._folder_timer.stop()
    assert pending.read_block_reason is None and not pending.include
    view.on_toggle_file_inclusion_clicked()
    assert pending.include
    assert a in view.tdms_files


def test_changed_recording_keeps_but_flags_events_and_invalidates_caches(monitor, tmp_path):
    view, reads = monitor
    source = recording(tmp_path, "a.tdms")
    view.refresh_selected_folder()
    view.show_trace(0)
    trace = view.traces_manager[0]
    event = make_event("old", source)
    view.events = [event]
    view.event_manager = EventManager()
    view.event_manager.add_event(event)
    view.detected_trace_names.add(source)
    view.trace_detection_settings[source] = {"old": True}
    view.traces_manager.cache_edges(0, 20)
    with open(source, "ab") as output:
        output.write(b"new")
    view.refresh_selected_folder()
    assert view.events == [event] and event.source_stale
    assert not trace.is_loaded and trace.experiment_time_offset is None
    assert not view.traces_manager._context_cache
    assert source not in view.trace_detection_settings
    assert not view.accepted_events() and reads == [source]


def start_run(view, monkeypatch, *, limit="", plotting=True):
    mock_detection(monkeypatch, view)
    view.stop_after_input.setText(limit)
    view.automatic_append_check.setChecked(False)
    view.automatic_plotting_check.setChecked(plotting)
    view.apply_filtering_check.setChecked(False)
    view.on_detect_all_traces_clicked()


def test_unlimited_plotting_waits_scans_and_resumes_once_per_path(monitor, tmp_path, monkeypatch, qtbot):
    view, reads = monitor
    b = recording(tmp_path, "b.tdms")
    view.refresh_selected_folder()
    start_run(view, monkeypatch)
    qtbot.waitUntil(lambda: view._plotting_run.state == "waiting")
    run = view._plotting_run
    assert run.completed == 1 and "Waiting" in view.plotting_progress_label.text()
    # A pending file sorts before the already processed file.
    a = recording(tmp_path, "a.tdms", age=0)
    view.refresh_selected_folder()
    assert run.state == "waiting" and run.completed == 1
    os.utime(a, (time.time() - 30,) * 2)
    view.refresh_selected_folder()
    qtbot.waitUntil(lambda: run.state == "waiting" and run.completed == 2)
    assert view._plotting_run is run
    assert run.attempted_sources == {a, b}
    assert {event.file for event in view.events} == {a, b}
    view.refresh_selected_folder()
    qtbot.wait(100)
    assert run.completed == 2
    view.on_stop_automatic_clicked()
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert "Stopped" in view.plotting_progress_label.text()


def test_empty_folder_waiting_pause_defers_updates_until_resumed(monitor, tmp_path, monkeypatch, qtbot):
    view, _ = monitor
    start_run(view, monkeypatch)
    qtbot.waitUntil(lambda: view._plotting_run.state == "waiting")
    view.on_pause_automatic_clicked()
    qtbot.waitUntil(lambda: view._plotting_run.state == "paused")
    source = recording(tmp_path, "new.tdms")
    view.refresh_selected_folder()
    assert source not in view.tdms_files
    view.on_resume_automatic_clicked()
    qtbot.waitUntil(lambda: view._plotting_run.completed == 1 and view._plotting_run.state == "waiting")
    assert source in view.tdms_files
    view.on_stop_automatic_clicked()
    qtbot.waitUntil(lambda: view._plotting_run is None)


@pytest.mark.parametrize("plotting,limit", [(True, "0"), (False, "")])
def test_limited_or_nonplotting_runs_finish_without_extension(monitor, tmp_path, monkeypatch, qtbot, plotting, limit):
    view, _ = monitor
    recording(tmp_path, "a.tdms")
    view.refresh_selected_folder()
    start_run(view, monkeypatch, limit=limit, plotting=plotting)
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert "complete" in view.detection_status_label.text().lower() or not plotting


def test_scan_deferred_during_detection_even_when_it_pumps_qt(monitor, tmp_path, monkeypatch, qtbot):
    view, _ = monitor
    recording(tmp_path, "a.tdms")
    view.refresh_selected_folder()
    extractor = mock_detection(monkeypatch, view)
    original = extractor.process_trace
    def process(trace, manager):
        added = recording(tmp_path, "b.tdms")
        view.refresh_selected_folder()
        assert added not in view.tdms_files
        original(trace, manager)
    extractor.process_trace = process
    view.automatic_plotting_check.setChecked(False)
    view.apply_filtering_check.setChecked(False)
    view.automatic_append_check.setChecked(False)
    view.on_detect_all_traces_clicked()
    qtbot.waitUntil(lambda: len(view.tdms_files) == 2)
    assert view.detected_trace_names == {str(tmp_path / "a.tdms")}


def test_probe_errors_warn_once_and_invalid_intervals_stop_timer(monitor, tmp_path, monkeypatch):
    view, _ = monitor
    recording(tmp_path, "a.tdms")
    warnings = []
    monkeypatch.setattr(view, "warning", warnings.append)
    def failure(_):
        raise PermissionError("probe denied")
    monkeypatch.setattr(live_folder, "tdms_writer_closed", failure)
    view.refresh_selected_folder()
    view.refresh_selected_folder()
    assert len(warnings) == 1 and "probe denied" in warnings[0]
    for value in ("0", "nan", "-1", "inf", "bad"):
        view.folder_refresh_input.setText(value)
        view.on_folder_monitor_changed()
        assert not view._folder_timer.isActive()
    view.folder_refresh_input.setText("2")
    view.on_folder_monitor_changed()
    assert view._folder_timer.interval() == 2000 and view._folder_timer.isActive()
    view.update_folder_check.setChecked(False)
    assert not view._folder_timer.isActive()


def test_only_selected_tdms_folder_is_monitored(monitor, tmp_path, monkeypatch):
    view, _ = monitor
    other = tmp_path / "other"
    other.mkdir()
    recording(other, "wrong.tdms")
    expected = recording(tmp_path, "right.tdms")
    view.input_folder = str(other)  # Display provenance cannot redirect polling.
    view.refresh_selected_folder()
    assert view.tdms_files == [expected]
    view.input_format_combo.setCurrentText(tab0.TDMS_FOLDER_TS)
    assert not view.update_folder_check.isChecked() and not view._folder_timer.isActive()
    monkeypatch.setattr(tab0, "sys", SimpleNamespace(platform="linux"))
    view.input_format_combo.setCurrentText(tab0.TDMS_FOLDER)
    assert not view.update_folder_check.isEnabled()


def test_pending_gate_survives_rebuilding_and_manual_inclusion(monitor, tmp_path):
    view, reads = monitor
    recording(tmp_path, "pending.tdms", age=0)
    view.refresh_selected_folder()
    view.rebuild_traces_manager()
    trace = view.traces_manager[0]
    assert trace.read_block_reason and not trace.include
    trace.include = True
    with pytest.raises(PermissionError):
        trace.get_data()
    assert reads == []


def test_folder_selection_can_start_monitoring_an_empty_folder(monitor, tmp_path, monkeypatch, qtbot):
    view, reads = monitor
    view.on_clear_files_clicked()
    monkeypatch.setattr(tab0.QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
    view.on_select_folder_clicked()
    qtbot.waitUntil(lambda: view.traces_manager is not None)
    assert not view.tdms_files and view._folder_timer.isActive()
    assert view.input_folder == str(tmp_path)
    assert not reads
    view.on_clear_files_clicked()
    assert not view._folder_timer.isActive() and view._selected_tdms_folder is None


def test_joined_event_is_not_sent_while_its_next_source_is_pending(monitor, tmp_path, monkeypatch):
    view, _ = monitor
    a = recording(tmp_path, "a.tdms")
    b = recording(tmp_path, "b.tdms", age=20)
    view.refresh_selected_folder()
    event = make_event("joined", a)
    event.continues_into = b
    view.events = [event]
    assert view.accepted_events() == [event]
    monkeypatch.setattr(live_folder, "tdms_writer_closed", lambda path: path != b)
    view.refresh_selected_folder()
    assert not view.accepted_events()


def test_periodic_refresh_registers_ready_files_without_navigation(monitor, tmp_path, qtbot):
    view, reads = monitor
    view.folder_refresh_input.setText("0.05")
    view.on_folder_monitor_changed()
    path = recording(tmp_path, "timer.tdms")
    qtbot.waitUntil(lambda: path in view.tdms_files)
    assert reads == []
    assert not view.trace_plot.listDataItems()


def test_monitor_settings_layout(monitor, qapp, qtbot, project_root):
    view, _ = monitor
    original_font = QFont(qapp.font())
    try:
        if sys.platform == "win32":
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
            font = QFont(original_font)
            font.setFamily("Segoe UI")
            qapp.setFont(font)
        view.extended_settings_dialog.show()
        qtbot.waitUntil(view.folder_monitor_controls.isVisible)
        assert view.folder_refresh_input.text() == view.folder_min_age_input.text() == "10"
        assert view.folder_refresh_input.geometry().bottom() < view.btn_update_folder.geometry().top()
        path = project_root / ".pytest_cache" / "live-folder-settings.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        assert view.extended_settings_dialog.grab().save(str(path))
    finally:
        qapp.setFont(original_font)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows path identity")
def test_existing_file_is_not_duplicated_when_path_casing_differs(monitor, tmp_path):
    view, reads = monitor
    source = recording(tmp_path, "mixed.tdms").upper()
    view.traces_manager.add_trace(traces.Trace(None, source, data_and_timing_loader=traces.get_data_and_timing))
    view.tdms_files = [source]
    view._refresh_file_list(str(tmp_path))
    original = view.traces_manager[0]
    view.refresh_selected_folder()
    assert view.tdms_files == [source]
    assert view.traces_manager[0] is original
    assert view._folder_files[source].ready and not reads
