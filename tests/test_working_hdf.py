"""Session writes preserve the published analysis until save/close."""
from pathlib import Path

import pandas as pd
import pytest
import tables as tb
from PyQt6.QtGui import QCloseEvent

from tracetamer import hdf_saving, main


@pytest.fixture
def session(app, tmp_path, legacy_hdf_path, monkeypatch):
    source = tmp_path / "analysis.h5"
    source.write_bytes(legacy_hdf_path.read_bytes())
    before = source.read_bytes()
    warnings = []
    monkeypatch.setattr(app, "warning", warnings.append)
    assert app.start_hdf_session(source)
    app.current_tab = 1
    app.plot1.metadata_df = app.load_metadata_df()
    app.plot1.metadata_df.loc[0, "category"] = 7
    return app, source, before, warnings


def saved_category(path):
    with pd.HDFStore(path, "r") as store:
        return store["/trace_metadata/trace_metadata_table"].loc[0, "category"]


def test_save_button_updates_original_and_retains_private_session(session, monkeypatch):
    app, source, _, warnings = session
    working = app.hdf_filepath
    publish = app.publish_hdf_session
    dialogs = []
    def publish_with_progress():
        dialogs.extend(app.findChildren(main.QProgressDialog))
        assert len(dialogs) == 1 and dialogs[0].isVisible()
        assert saved_category(working) == 7  # Pending edits were flushed first.
        return publish()
    monkeypatch.setattr(app, "publish_hdf_session", publish_with_progress)
    app.save_hdf_button.click()
    assert saved_category(source) == 7 and not warnings
    assert not dialogs[0].isVisible()
    assert app.hdf_session is not None and app.hdf_filepath == working
    published = source.read_bytes()
    app.plot1.metadata_df.loc[0, "category"] = 9
    assert app.save_hdf()
    assert source.read_bytes() == published and saved_category(working) == 9


@pytest.mark.parametrize("failure", ["write", "publish"])
def test_save_button_failure_closes_progress_and_retains_session(session, monkeypatch, failure):
    app, source, before, _ = session
    dialogs = []
    def fail(*args, **kwargs):
        dialogs.extend(app.findChildren(main.QProgressDialog))
        assert dialogs[0].isVisible()
        raise OSError("save interrupted")
    if failure == "write":
        monkeypatch.setattr(pd.HDFStore, "put", fail)
    else:
        monkeypatch.setattr(hdf_saving.shutil, "copyfile", fail)
        monkeypatch.setattr(main.QFileDialog, "getSaveFileName", lambda *a: ("", ""))
    assert app.save_original_hdf() is False
    assert not dialogs[0].isVisible()
    assert source.read_bytes() == before
    assert app.hdf_session is not None and Path(app.hdf_filepath).exists()


def test_routine_saves_make_no_more_copies_and_close_publishes(session, monkeypatch):
    app, source, before, warnings = session
    working = app.hdf_filepath
    monkeypatch.setattr(hdf_saving.shutil, "copyfile", lambda *a, **k: pytest.fail("Repeated copy"))
    for category in (3, 8, 7):
        app.plot1.metadata_df.loc[0, "category"] = category
        assert app.save_hdf()
        assert saved_category(working) == category
        assert source.read_bytes() == before
    assert app.windowTitle().endswith("analysis.h5")
    monkeypatch.setattr(main.QMessageBox, "question", lambda *a: main.QMessageBox.StandardButton.Yes)
    event = QCloseEvent()
    main.App.closeEvent(app, event)
    assert event.isAccepted() and app.hdf_session is None
    assert not Path(working).exists() and saved_category(source) == 7
    assert not warnings


@pytest.mark.parametrize("choice", ["No", "Cancel"])
def test_close_discard_or_cancel_preserves_original(session, monkeypatch, choice):
    app, source, before, _ = session
    working = Path(app.hdf_filepath)
    assert app.save_hdf()
    monkeypatch.setattr(main.QMessageBox, "question", lambda *a: getattr(main.QMessageBox.StandardButton, choice))
    event = QCloseEvent()
    main.App.closeEvent(app, event)
    assert source.read_bytes() == before
    assert event.isAccepted() == (choice == "No")
    assert working.exists() == (choice == "Cancel")


@pytest.mark.parametrize("cause", ["external_change", "write_failure", "locked"])
@pytest.mark.parametrize("choose_separate", [False, True])
def test_uncertain_publication_offers_separate_file(session, monkeypatch, tmp_path, cause, choose_separate):
    app, source, before, warnings = session
    assert app.save_hdf()
    working = Path(app.hdf_filepath)
    if cause == "external_change":
        with tb.open_file(source, "a") as hdf:
            hdf.root.program_attributes._v_attrs.changed_elsewhere = True
        before = source.read_bytes()
    elif cause == "write_failure":
        with pytest.raises(OSError):
            with app.hdf_update():
                raise OSError("incomplete earlier write")
    else:
        original_replace = hdf_saving.os.replace
        def locked(src, dst):
            if Path(dst) == source:
                raise PermissionError("analysis is locked")
            return original_replace(src, dst)
        monkeypatch.setattr(hdf_saving.os, "replace", locked)
    separate = tmp_path / "separate.h5"
    prompts = []
    def choose(*args):
        prompts.append(args)
        return (str(separate) if choose_separate else "", "")
    monkeypatch.setattr(main.QFileDialog, "getSaveFileName", choose)
    assert app.publish_hdf_session(finish=True) == choose_separate
    assert prompts and warnings and source.read_bytes() == before
    assert working.exists() != choose_separate
    if choose_separate:
        assert saved_category(separate) == 7
    else:
        assert app.hdf_filepath == str(working)


def test_failed_working_write_blocks_switch_and_keeps_pending_metadata(session, monkeypatch):
    app, source, before, warnings = session
    original = pd.HDFStore.put
    def fail_after_write(store, *a, **k):
        original(store, *a, **k)
        raise OSError("write interrupted")
    monkeypatch.setattr(pd.HDFStore, "put", fail_after_write)
    assert app.save_hdf() is False
    assert app.hdf_session.uncertain
    assert source.read_bytes() == before
    assert app.plot1.metadata_df.loc[0, "category"] == 7
    assert warnings
    monkeypatch.setattr(pd.HDFStore, "put", original)
    assert app.save_hdf()
    assert saved_category(app.hdf_filepath) == 7
    assert app.hdf_session.uncertain  # Still require a separate output.


def test_save_as_keeps_session_and_later_edits_private(session, monkeypatch, tmp_path):
    app, source, before, _ = session
    working = app.hdf_filepath
    target = tmp_path / "copy.h5"
    monkeypatch.setattr(main.QFileDialog, "getSaveFileName", lambda *a: (str(target), ""))
    assert app.save_hdf(saveas=True)
    assert app.hdf_filepath == working and app.hdf_session.destination == target
    assert saved_category(target) == 7 and source.read_bytes() == before
    published = target.read_bytes()
    app.plot1.metadata_df.loc[0, "category"] = 9
    assert app.save_hdf()
    assert target.read_bytes() == published
    assert app.publish_hdf_session(finish=True)
    assert saved_category(target) == 9 and source.read_bytes() == before


def test_bulk_write_failure_preserves_working_file(session, monkeypatch):
    app, source, before, _ = session
    working = Path(app.hdf_filepath)
    work_before = working.read_bytes()
    app.plot1.numfiles = len(app.plot1.metadata_df)
    monkeypatch.setattr(app.plot1, "write_raw_traces_to_hdf", lambda *a: (_ for _ in ()).throw(OSError("bulk failed")))
    monkeypatch.setattr(app.plot1, "warning", lambda *a: None)
    assert app.plot1.write_data_to_hdf() is False
    assert working.read_bytes() == work_before and source.read_bytes() == before
    assert not app.hdf_session.uncertain


def test_copy_failure_leaves_analysis_and_previous_path_alone(app, tmp_path, legacy_hdf_path, monkeypatch):
    source = tmp_path / "analysis.h5"
    source.write_bytes(legacy_hdf_path.read_bytes())
    before = source.read_bytes()
    monkeypatch.setattr(app, "warning", lambda *a: None)
    monkeypatch.setattr(hdf_saving.shutil, "copyfile", lambda *a: (_ for _ in ()).throw(OSError("copy failed")))
    assert app.start_hdf_session(source) is False
    assert app.hdf_session is None and app.hdf_filepath is None
    assert source.read_bytes() == before and not list(tmp_path.glob("*.working.h5"))


def test_restart_publishes_before_launching_new_process(session, monkeypatch):
    app, source, _, _ = session
    launches = []
    monkeypatch.setattr(main.QtCore.QProcess, "startDetached", lambda *a: launches.append(saved_category(source)))
    monkeypatch.setattr(app, "close", lambda: None)
    app.reset_program()
    assert launches == [7] and app.hdf_session is None
