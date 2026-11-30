import pytest
import pandas as pd
import tables as tb
from types import SimpleNamespace
from PyQt6.QtWidgets import QApplication, QWidget, QPushButton
from tracetamer import peaks


@pytest.mark.parametrize('valid_count', [0, 1, 2])
def test_unreadable_entries_do_not_block_peak_loading(monkeypatch, tmp_path, valid_count):
    application = QApplication.instance() or QApplication([])
    path = tmp_path / 'mixed.h5'
    frame = pd.DataFrame({'trace_id': [1], 'peak_id': [0], 'peak_position': [20],
                          'modified_tab4': ['Original']})
    with pd.HDFStore(path, 'w') as store:
        store.put('/peak_data/broken', frame, format='table')
        store.put('/peak_data/extra', pd.DataFrame({'unrelated': [1]}))
        for i in range(valid_count):
            store.put(f'/peak_data/peak_df_{i}', frame, format='table')
    with tb.open_file(path, 'a') as f:
        f.root.peak_data.broken.table.attrs.index_kind = ['index']
    original = path.read_bytes()
    parent = QWidget()
    parent.parent = SimpleNamespace(hdf_filepath=str(path))
    parent.peak_df = 'unchanged'
    dialog = peaks.LoadPeaksDialog(parent)
    warnings = []
    def warn(*args):
        warnings.append(args[2])
        # Even during the warning, no reader should block saving.
        with tb.open_file(path, 'a'):
            pass
    monkeypatch.setattr(peaks.QMessageBox, 'warning', warn)
    messages = []
    monkeypatch.setattr(peaks.QMessageBox, 'information', lambda *args: messages.append(args[1:3]))
    assert dialog.run(peakbutton=True) == f'Load{valid_count}'
    assert warnings == []
    unavailable = [message for title, message in messages if title == 'Peak data unavailable']
    assert unavailable == ([] if valid_count else [
        'There are entries in peakdata, but they could not be loaded.'])
    if valid_count == 2:
        buttons = dialog.findChildren(QPushButton)
        assert len(buttons) == 2
        buttons[1].click()
        assert parent.peak_df_name == 'peak_df_1'
    if valid_count:
        assert parent.peak_df['edit_status'].iloc[0] == 'scipy.find_peaks'
    else:
        assert parent.peak_df == 'unchanged'
    assert path.read_bytes() == original
