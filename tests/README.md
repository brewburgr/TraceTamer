# TraceTamer test suite

Run the suite from the repository root, with the package installed in
editable mode so the tests import it the way an installed copy would:

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
```

pytest reads its settings from `[tool.pytest.ini_options]` in
`pyproject.toml`, so no arguments are needed to discover the tests.

The suite is split by subsystem:

- `test_app.py` — application shell, HDF creation, and save behavior.
- `test_loading.py` — real TDMS loading and preprocessing integration.
- `test_hdf_compatibility.py` — read compatibility for both checked-in legacy
  HDF files and safe writes through temporary copies.
- `test_preprocessing.py` — event-bound and category behavior.
- `test_visualization.py` — Tab 2 initialization, embedding threads, result
  alignment, and weighting.
- `test_trace_views.py` — Tab 3/4 trace-source and on-demand loading behavior.
- `test_live_folder.py` — TDMS readiness, Windows writer handles, lazy registration,
  pending-file read gates, stale events and unlimited plotting wait/resume.
- `test_denoise.py` — filter availability, wavelet behavior, and persisted 2-D
  denoised arrays.
- `test_peaks.py` — peak schemas, persistence, and bi-Gaussian fitting.
- `test_absolute_peak_coordinates.py` — additive ordinary-coordinate migration,
  absolute-only new tables, legacy-column retention, absolute-value precedence,
  fractional bounds, full-event bi-Gaussian plots,
  handles, refits, mixed analyses and HDF save/reload contracts.

## Test data policy

`tests/testdata/Analysis_25Mar25.h5` and
`tests/testdata/Analysis_26Mar25.h5` are immutable backward-compatibility
fixtures. Tests may read them directly, but must copy an HDF file into
`tmp_path` before exercising any save operation.

The ten checked-in TDMS events are real integration fixtures. Keep assertions
focused on stable properties such as trace count, trace lengths, schema, and
category outcomes. Do not overwrite files in `tests/testdata/`.

Qt uses the offscreen platform set in `conftest.py`. GUI tests should use
`qtbot` and monkeypatch interactive dialogs.
