"""Category deletion keeps definitions and saved event assignments consistent."""

import pandas as pd
import pytest
import tables as tb
from PyQt6.QtWidgets import QComboBox, QDialog


@pytest.fixture
def category_view(app, legacy_hdf_path, tmp_path, monkeypatch):
    path = tmp_path / "categories.h5"
    path.write_bytes(legacy_hdf_path.read_bytes())
    with pd.HDFStore(path, "a") as store:
        key = "/trace_metadata/trace_metadata_table"
        metadata = store[key]
        metadata["category"] = [1] * 4 + [2] * 2 + [0] * 4
        store.put(key, metadata, format="table", data_columns=True)
    app.hdf_filepath = str(path)
    app.unlock_tabs()
    app.init_tab3()
    view = app.plot3
    view.test_warnings = []
    monkeypatch.setattr(view, "warning", view.test_warnings.append)
    yield view
    app.hdf_filepath = None


def test_empty_category_is_removed_without_a_dialog(category_view, monkeypatch):
    view = category_view
    before = view.metadata_df.copy(deep=True)
    view.on_change_category(4)
    monkeypatch.setattr(view, "choose_category_destination", lambda choices: pytest.fail("Empty category needs no dialog"))
    view.delete_category_button.click()
    assert 4 not in {number for number, *_ in view.parent.get_categories()}
    pd.testing.assert_frame_equal(view.metadata_df, before)
    pd.testing.assert_frame_equal(view.parent.load_metadata_df(), before)
    assert not view.test_warnings


@pytest.mark.parametrize("destination", [None, 2])
def test_nonempty_category_moves_all_events_or_cancels(category_view, monkeypatch, destination):
    view = category_view
    view.on_change_category(1)
    before = view.metadata_df.copy(deep=True)
    choices_seen = []
    def choose(choices):
        choices_seen.extend(number for number, *_ in choices)
        return destination
    monkeypatch.setattr(view, "choose_category_destination", choose)
    view.delete_category_button.click()
    assert 2 in choices_seen
    assert not {1, 11, 12} & set(choices_seen)
    expected = before.copy(deep=True)
    if destination is not None:
        expected.loc[expected["category"].eq(1), "category"] = 2
        assert 1 not in {number for number, *_ in view.parent.get_categories()}
        assert view.current_category == 2
    else:
        assert 1 in {number for number, *_ in view.parent.get_categories()}
    pd.testing.assert_frame_equal(view.metadata_df, expected)
    pd.testing.assert_frame_equal(view.parent.load_metadata_df(), expected)
    assert not view.test_warnings


def test_destination_dialog_uses_category_numbers_as_data(category_view, monkeypatch):
    view = category_view
    def accept(dialog):
        combo = dialog.findChild(QComboBox)
        assert [combo.itemData(i) for i in range(combo.count())] == [2, 5]
        combo.setCurrentIndex(1)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(QDialog, "exec", accept)
    assert view.choose_category_destination([(2, "2: first", True), (5, "5: second", True)]) == 5


def test_combined_view_cannot_be_deleted(category_view):
    view = category_view
    view.on_change_category(11)
    assert not view.delete_category_button.isEnabled()
    with pytest.raises(ValueError, match="combined"):
        view.parent.delete_categories([11], view.metadata_df)


def test_partial_definition_failure_restores_categories_and_metadata(category_view, monkeypatch):
    view = category_view
    before = view.parent.load_metadata_df()
    categories = view.parent.get_categories()
    original = tb.File.remove_node
    calls = []
    def fail_second(hdf, *args, **kwargs):
        if getattr(args[0], "_v_pathname", None) == "/program_attributes/active_categories":
            calls.append(True)
            if len(calls) == 2:
                raise OSError("simulated category deletion failure")
        return original(hdf, *args, **kwargs)
    monkeypatch.setattr(tb.File, "remove_node", fail_second)
    updated = before.copy(deep=True)
    updated.loc[updated["category"].eq(1), "category"] = 2
    with pytest.raises(OSError, match="simulated"):
        view.parent.delete_categories([1, 4], updated)
    assert len(calls) == 2
    assert view.parent.get_categories() == categories
    pd.testing.assert_frame_equal(view.parent.load_metadata_df(), before)


def test_category_deletion_does_not_persist_extra_session_columns(category_view):
    view = category_view
    before = view.parent.load_metadata_df()
    session_metadata = before.copy(deep=True)
    session_metadata["session_only"] = 42
    view.parent.delete_categories([4], session_metadata)
    pd.testing.assert_frame_equal(view.parent.load_metadata_df(), before)
