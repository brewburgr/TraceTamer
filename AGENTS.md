# TraceTamer repository guide

Last verified against the source code: 30 November 2026.

## Scope and working agreement

Read the current version of this file before repository work or advice,
including follow-up requests in an existing chat. It applies throughout this
repository; read any more-specific instruction files for the affected paths.
Explicit user instructions take precedence over this guide.

Questions about feasibility, effort, bugs or performance are read-only unless
the user asks for implementation. For authorised changes, inspect the latest
saved files and working-tree diff, preserve unrelated edits, and keep the scope
narrow. Historical plans such as `src/tracetamer/changes_todo.md` record context
and completed work; they do not authorise additional work.

## Purpose

TraceTamer is a desktop application for analysing solid-state nanopore current
traces. It provides one PyQt6 interface for extracting and importing events,
preprocessing and storing them in HDF5, visualising event features, assigning categories,
denoising traces, detecting/fitting peaks, and manually reviewing individual
events.

The application is stateful and HDF5-centred. Once preprocessing has created an
analysis file, the HDF5 file is the shared source of truth between tabs and
between sessions.

Opening an analysis or completing initial preprocessing starts one `WorkingHdf`
session. `App.hdf_filepath` points at its working copy; the session's destination
is the published analysis. Routine saves use `App.hdf_update()` without copying
the entire file. **Save HDF5** publishes a snapshot while keeping the session open.
Closing with Save publishes the session; Discard preserves the published file.
Uncertain writes or external changes require a separate output.
Keep bulk preprocessing staged and retain the working file after failed publication.

## Setup and commands

The Git root contains `pyproject.toml`, `src/tracetamer/` and `tests/`.
Run commands from that root, not its parent `Gitversion/` or `tests/`.
Use standard 64-bit CPython 3.14, as required by `pyproject.toml`; verify the
interpreter rather than assuming the shell's `python` is suitable.

```powershell
python -m pip install -e ".[dev]"
python -m tracetamer
```

The installed `tracetamer` console command is another entry point. Runtime
dependency ranges and optional extras are declared in `pyproject.toml`;
`requirements.txt` records pinned development runtime versions and does not
install the test extras. PHATE is optional; PyWavelets and pyabf are declared
runtime dependencies, even though their readers retain import-safe guards.

Run tests from the repository root:

```powershell
python -m pytest tests/test_experiment_timing.py -q
python -m pytest -q --timeout=300
```

Pytest configuration lives in `pyproject.toml`. Start with tests relevant to the
change; use the complete suite for broad or shared changes and when required by
CI. Do not hard-code a passing-test baseline here or treat an earlier run as
validation of current files. Documentation-only edits need path/command and
diff checks, not GUI or numerical test runs.

Use a local environment installed against this checkout. If reusing another
environment for diagnosis, set `PYTHONPATH` to this checkout's `src` and verify
`tracetamer.__file__` before testing. Do not accidentally test a sibling checkout.
Create `.pytest_cache` before screenshot tests. Use a writable `--basetemp`
(for example `.pytest_cache/test-temp`); report Windows sandbox permission
errors separately from application failures. Do not rerun a failing temp setup
unchanged or alter permissions on user data to make tests pass.

The GUI requires a working Qt display in normal use. Tests use `pytest-qt`,
construct real widgets, and select Qt's offscreen platform in `tests/conftest.py`.
Checked-in `tests/testdata/` files are immutable and hash-checked by the suite;
copy fixtures into `tmp_path` before any operation that can write to them.

## Runtime architecture

`tracetamer.main:main` and `src/tracetamer/__main__.py` are the entry points.
`App(QMainWindow)` in `src/tracetamer/main.py` owns the current HDF5
path, the tab widget, cross-tab selection state, category management, and common
HDF5 load/save helpers.

The five production tab widgets are composed into `App`; they do not inherit
from it:

1. `tab0_pyqtgraph.EventExtractorPyQtGraph` — raw TDMS/ABF loading, event
   detection, review, rejection/filtering and handover to Tab 1.
2. `tab1_pyqtgraph.LoadAndHistPyQtGraph` — import, histograms, preprocessing,
   timestamps, and denoising entry point.
3. `tab2_pyqtgraph.TraceVisualizerPyQtGraph` — metadata scatter plot,
   selection/classification, trace preview, and dimensionality reduction.
4. `tab3_pyqtgraph.ClassVisualizer` — paginated category overview, batch
   classification, trace export, and peak-analysis entry point.
5. `tab4_singletrace.SingleEventViewer` — detailed single-event editing,
   boundary/peak manipulation, and bi-Gaussian review.

Tabs 0 and 1 are created immediately. Tabs 2–4 are initialised lazily. Tabs 2
and 3 are enabled after successful preprocessing; Tab 4 is enabled when Tab 3 is
initialised. Tab transitions use the outgoing tab's save/synchronisation path;
failed saves must keep the current tab and pending edits intact. Preserve the
existing `on_exit`, `re_init`, `prepare_save` and staged-save lifecycle.

PyQtGraph is the active interactive plotting backend. Matplotlib remains in use
for the Tab 3 trace grid and figure export. The old runtime backend toggle is
commented out and should not be described as a current feature.

## Normal workflow

### 1. Extract or import events, then preprocess

Tab 0 loads full TDMS recordings and ABF current channels/sweeps, detects events
and sends accepted events to Tab 1. Rejected events stay available for review;
excluded sources do not contribute accepted events or neighbour context.

Tab 0 keeps event-filter limits and manual filtering visible in the main GUI.
Detection and filter panels keep their content widths; Input files takes spare width.
A native vertical splitter trades height between the top controls and plots.
The compact downsampling, rolling-window, threshold and padding entries stay
linked to one **Extended settings** dialog, grouped into trace preprocessing,
baseline estimation, detection and other (padding/joining). **Flip all traces**
is in extended trace preprocessing settings. Key controls sit between trace
navigation and event exploration. Wide windows align Event exploration with
its plot below; narrow windows place Trace on its own row and keep Key controls
and Event exploration together on the following row. The file
limit sits beside **Append from next file**. The bottom panels wrap between
manual filtering and automatic detection before wrapping within either pair. Flipping
sets a loading prefactor of -1 (default +1), updates loaded recording samples and
clears derived/context caches without changing timing or already extracted events;
re-detect events to apply a new polarity. Tick timestamps must never be flipped.
Preprocessing defaults to
denoising before anti-aliased downsampling. Optional checkboxes filter the
downsampled signal at its reduced sample rate, or replace downsampling with
every-nth-point slicing. Full-resolution denoised views and edge refinement
still use the raw sample rate. Automatic detection has a file limit, with
pause/stop controls for plotting runs; there is no elapsed-time limit.
Experimental live monitoring is available for an explicitly selected ordinary
TDMS folder on Windows. Discovery uses stat plus a brief deny-write probe, never
TDMS sample/metadata reads. Pending files have a Trace-level read gate and remain
blocked even after monitoring is disabled. Manual inclusion is independent.
Refresh incrementally at safe boundaries, preserving existing objects and state;
defer during file operations and paused runs. Unlimited plotting runs wait for
new ready files and resume by source path until stopped. Finite/nonplotting runs
are not extended. Changed recordings invalidate caches and flag retained events
as stale; these must not be sent or joined with current events. Do not silently
reprocess completed boundary traces when a new neighbour arrives.

Tab 1's **Load events** dialog offers selected TDMS event files, a TDMS folder,
NumPy (`.npy`/`.npz`) collections and compatible custom HDF5 event input. Existing
TraceTamer analysis files are reopened through the application HDF loader. Keep
these distinct import paths working. Tab 1's event-file loader uses the first
channel of the first group; Tab 0's recording loader uses the longest TDMS
channel. Do not conflate their contracts.

Valid events are non-empty, one-dimensional NumPy arrays. Loading sets the
duration limit to twice the median raw event length, clears old prepared
timestamps and refreshes the duration/current histograms.

Preprocessing opens `PreprocessingDialog`. Event bounds can be obtained from a
fixed number of start/end points, explicit thresholds, the selected DNA level,
or the convolution/extrema helper. For every trace shorter than the duration
limit, preprocessing writes:

- a zero-padded row in `length_filtered_traces`;
- a linearly resampled row in `stretched_length_filtered_traces`;
- one metadata row with event bounds and derived statistics.

Traces at or above the limit become category `11` (Filtered). Traces with
invalid event bounds become category `12` (Pre-processing problems). Valid
events start in category `0` (Unassigned). Category `10` is used later as the
removed/deleted category.
Categories 11 and 12 retain bounds and event metrics: use valid calculated
limits, otherwise incoming Tab 0 limits when available, otherwise the full
event. Keep the Threshold method's existing ten-sample fallback. These events'
processed rows remain NaN. Legacy missing metadata is filled from raw events
in memory on load, without rewriting the file or rebuilding processed arrays.
All event stops are exclusive, including a full-length stop in Tab 4.

Despite some older comments and documentation, the current preprocessing path
does not write separate `cut_traces` or `normalized_traces` datasets.

### 2. Explore and classify

Tab 2 loads a two-dimensional processed trace array and the metadata table.
Metadata columns can be selected for the X and Y axes. Interaction modes cycle
between navigation, multi-event selection, and single-event selection.
Category assignment updates the metadata DataFrame; categories and
their visibility are persisted in HDF5.

Dimensionality reduction includes t-SNE, UMAP, Isomap and PCA, plus PHATE
when installed. Embeddings run in a worker `QThread` so the GUI remains
responsive and cancellation can discard a completed result safely. Embedding
coordinates are inserted into the metadata DataFrame. Keep the metadata row
index aligned with trace IDs when filtering NaN rows or category subsets.
Explicit representation saves must persist the current coordinates without
recomputing them or discarding unsaved metadata edits.
Checked filtered/problem categories can appear on finite metadata axes.
Selected events missing from the active processed array add a red warning to
the trace heading; check the entire selection, regardless of current category
or display cap. Embeddings warn once, omit non-finite input rows and leave NaN
coordinates for those event IDs. Raw-event review in Tab 4 remains available.
Automatic clustering also leaves events with non-finite processed rows unchanged,
even when their fallback metadata supplies finite plot coordinates.

### 3. Review classes and analyse peaks

Tab 3 shows traces for the current category in a Matplotlib grid. It supports
pagination, selection, batch reassignment, common scaling, duration shading,
peak colouring, trace-source switching, exporting traces/figures, and opening
the single-event viewer.
The **Recalculate peaks/metadata** dialog has two checkboxes and one run button.
Both calculations share one temporary event load from the active raw/denoised
source. Peak recalculation updates ordinary minima, heights and integrals while
preserving fitted bi-Gaussian rows and physical units. Ordinary peak coordinates
use `peak_position_abs`, `l_index_abs` and `r_index_abs`, referenced to sample zero
of the full stored event. New ordinary tables contain only those absolute
coordinate columns. Loaded legacy tables retain their old relative columns as
compatibility aliases; normalization and editing must not add them to new tables.
Only missing absolute cells with available relative values are translated;
existing absolute cells are never shifted or replaced during normalization.
Tab 3 saves include the loaded peak analysis and its companion fit table.

Peak analysis is implemented in `peaks.py`. It supports SciPy `find_peaks` and
bi-Gaussian fitting, including stored fit parameters, baselines, fit status,
analytic integrals, and a Gaussian fallback. Peak results and their companion
event-fit table are stored separately under `/peak_data`.
Bi-Gaussian `peak_position`, `fit_center`, `core_start` and `core_end` use full-event
sample coordinates without an `_abs` suffix. Its baseline is
`baseline_slope * x + baseline_intercept` with `x=0` at full-event sample zero.
The fitter's internal core-local coordinates remain an implementation detail.
Saved peak/fit tables carry `coordinate_system="full_event_samples_v1"` attributes;
old unmarked bi-Gaussian analyses require reanalysis rather than conversion.
Ordinary detection retains its historical crop; publish absolute values after
local boundary refinement. Keep origin conversion and relative-alias updates in
`peaks.py`; Tabs 3 and 4 do not add/subtract `cut_start` for plotting or editing.

### 4. Edit a single event

Tab 4 loads raw or named denoised traces on demand. It can navigate directly to
a trace ID, change categories, adjust event bounds, add/remove/move ordinary
peaks, edit bi-Gaussian components, recalculate metadata, and synchronize edits
back to the parent application and HDF5.
Commit pending ordinary-peak and bi-Gaussian edits before navigation, reload or
saving. Keep the peak table and its companion fit table aligned and preserve
the selected analysis name. Delete assigns category `10`; it does not remove
trace arrays or shift metadata rows. Keyboard shortcuts must leave text/spin
editors usable and preserve the existing arrow/Q/E navigation conventions.

## HDF5 data model

Trace identity is positional: metadata row `i`, `trace_i`, and row `i` of every
two-dimensional processed dataset refer to the same event. Preserve this
invariant in every loader, filter, reordering operation, and save path. Raw trace
names must be sorted by their numeric suffix, not lexicographically.

The current structure is:

```text
/
├── trace_data/
│   ├── raw_traces/
│   │   ├── trace_0
│   │   ├── trace_1
│   │   └── ...                         # variable-length 1-D arrays
│   ├── processed_traces/
│   │   ├── length_filtered_traces      # 2-D, zero padded, float32
│   │   └── stretched_length_filtered_traces  # 2-D, resampled, float32
│   └── denoised_traces/
│       └── <user-selected name>/
│           ├── trace_0, trace_1, ...   # variable-length denoised arrays
│           ├── denoising_attributes/   # filter settings as attributes
│           ├── length_filtered_traces  # optional 2-D representation
│           └── stretched_length_filtered_traces  # optional 2-D representation
├── trace_metadata/
│   └── trace_metadata_table            # pandas table
├── peak_data/
│   ├── <analysis name>                 # peak-level pandas table
│   └── <analysis name>_fits            # event/fit-level companion table
└── program_attributes/
    ├── active_categories/
    │   └── cat_<id>/                    # display_name and active attributes
    ├── histogram_data/                  # bins, counts, and durations
    └── eventfinder_analysis_parameters/ # optional imported .dat attributes
```

Important `/program_attributes` values include `CreationDate`, `processed`,
`numfiles`, `threshold`, `sample_rate_khz`, `xpeak_DNA`, `initial_xpeak_DNA`,
`file_location`, and `savepath`. Optional `Measurement_start_date` is the
source measurement date/time string, distinct from analysis `CreationDate`.

The core metadata columns created in Tab 1 are:

- `category`
- `Event duration (us)`
- `Mean event current (nA)`
- `Peak current value (nA)`
- `Event charge deficit (fC)`
- `fulllength`
- `start`
- `stop`
- `cut_start`

Later analysis may append embedding dimensions and other derived columns.
Optional event `Timestamps` are experiment-relative seconds, not calendar dates.

Use PyTables for groups, arrays, and attributes. Use `pandas.HDFStore` for
DataFrames. Close one handle before opening the same file through the other API,
especially on Windows. Preserve current table paths and column compatibility;
existing analysis files are part of the supported data surface.
Use `hdf_saving.staged_hdf_save` for bulk writes and protected exports. Routine
session writes preserve the published destination, but may partially update the
working copy on failure; `hdf_update()` marks these sessions uncertain. Preserve
pending state for retry and do not proceed with navigation after failed writes.

## Recording timing and lazy loading

- Register lazy TDMS traces without per-file sample or NI timestamp reads.
  Preserve the initial `wf_increment` reference read and **Get from file**.
- Load raw samples and timing from the same TDMS object, using the longest
  channel and `raw_timestamps=True`. The original offset is
  `NI_ExpTimeStamp - NI_ExpStartTimeStamp` in seconds; do not add `wf_start_offset`.
  Keep `utils.get_data()` array-returning for other callers.
- Keep the unscaled offset on `Trace` across unloading and, for unchanged TDMS
  sources, manager rebuilds.
  Missing/invalid timing must not block detection or replace valid cached event
  offsets. GUI timing synchronisation must not open all files to fill offsets.
- Transfer timing after lazy samples have loaded, across manual, batch and
  incremental/plotting extraction. Scale the original TDMS offset exactly once
  by `_tdms_increment / (_timing_reference_increment or 1e-6)`. Preserve the
  originating source of joined events and the existing detection/sample-grid,
  duration, ECD and raw/downsampled export conventions.
- ABF channels retain their own sample increments and recording/sweep gaps;
  global TDMS clock changes must not rescale ABF timing. Preserve JB tick-time
  interpolation and the existing bound-like timestamp handover to Tab 1.
- `measurement_start_date()` reads filesystem timestamps of one physical source
  at export. It is separate from per-trace experiment timing and does not
  justify an eager metadata scan.
- New sources appear included before a manager exists. Preserve actual
  exclusions and cached timing when adding files; do not broaden downstream
  `included_sources()` event-filtering semantics to fix presentation.

## Trace sources and memory use

Raw traces are variable-length arrays stored individually. `App.load_raw_traces`
supports `all`, `selected`, and `single` modes and returns a dictionary except
for `single`. Its optional `trace_source` selects a named denoised event source;
the default remains raw events. Missing IDs are omitted in selected mode.
Tab 3 loads only the displayed page or requested export IDs. Tab 4 loads one
event for plotting and its requested IDs independently for boundary recalculation.
Bulk waveforms are local to the operation, not retained in `self.traces` or
borrowed from another tab. Preserve event-ID alignment and source selection.

Processed and optional denoised 2-D arrays are discovered dynamically by
`App._iter_available_processed_trace_nodes()`. Denoised display labels include
their containing subgroup to distinguish analyses with the same dataset name.

The denoising dialog offers Bessel, Butterworth and stationary-wavelet filters.
A denoising run stores its filter parameters and may also generate fixed-width
2-D representations for the visualisation tabs.

## Production file map

Paths below are relative to the Git root. Modules use package-relative imports.

- `src/tracetamer/main.py` — application shell, lazy tab lifecycle, shared HDF5/category API.
- `src/tracetamer/__init__.py`, `src/tracetamer/__main__.py` — version and module entry point.
- `src/tracetamer/tab0_pyqtgraph.py` — recording loading, extraction/review, timing, Tab 1 handover.
- `src/tracetamer/extractor_utils/` — traces, TDMS/ABF readers, baselines, detection, event rules/timing.
- `src/tracetamer/tab1_pyqtgraph.py` — event loading, histograms, preprocessing, timestamps.
- `src/tracetamer/tab2_pyqtgraph.py` — scatter visualisation, selections, embeddings/clustering.
- `src/tracetamer/tab3_pyqtgraph.py` — class overview and batch operations.
- `src/tracetamer/tab4_singletrace.py` — on-demand single-event editor.
- `src/tracetamer/denoise.py` — filters and denoised-trace persistence.
- `src/tracetamer/peaks.py` — peak detection, schemas, bi-Gaussian fitting, dialogs.
- `src/tracetamer/hdf_saving.py` — staged saves and backwards-compatible settings encoding.
- `src/tracetamer/misc.py`, `src/tracetamer/flow_layout.py` — shared algorithms, dialogs and layout utilities.
- `pyproject.toml` — packaging, entry point, Python/dependency ranges and pytest configuration.
- `requirements.txt` — pinned development runtime dependencies.
- `.github/workflows/ci.yml`, `.github/workflows/release.yml` — platform tests/build checks and publishing.
- `tests/` — the active pytest suite, split by application subsystem.
- `tests/test_hdf_compatibility.py` — immutable legacy-HDF compatibility tests.
- `tests/test_loading.py` — real TDMS and preprocessing integration tests.
- `tests/test_peaks.py` — peak and bi-Gaussian regression tests.
- `tests/test_absolute_peak_coordinates.py` — one-time ordinary migration,
  full-event fits, plotting/editing, mixed tables and saved coordinate contracts.
- `tests/test_experiment_timing.py`, `tests/test_event_timestamps.py` — lazy timing, clocks and export.
- `tests/test_file_inclusion.py`, `tests/test_trace_context.py` — exclusions and neighbour loading.
- `tests/test_saving_failures.py`, `tests/test_repair_persistence.py` — save failure and recent repair contracts.

Older flat `main.py`/`scripts/` layouts, backups and sibling checkouts are not
this package's production sources. Do not mirror fixes into them unless the
user explicitly targets them. Package/build changes should preserve the console
entry point and version source; do not publish releases without authorisation.

## Development rules

- Make the smallest coherent change in the production module; do not mirror
  fixes into backup or legacy copies.
- Preserve trace-ID/metadata-row alignment and category semantics.
- Preserve backward compatibility when reading HDF5 tables. Normalize legacy
  schemas in memory rather than destructively rewriting files on load.
- Keep large numerical operations vectorized where practical, but do not trade
  away clarity or duplicate large trace arrays unnecessarily.
- Keep long computation off the GUI thread or pump Qt events in existing
  progress loops. Preserve cancellation and pause/resume behaviour. Do not add
  threading to routine lazy loading without evidence that it is needed.
- Catch specific exceptions at file/UI boundaries and report actionable errors
  through the owning widget's `warning()` method. Avoid adding silent failures.
- Use `snake_case` for functions and variables, `CamelCase` for classes, and
  `on_...` names for event handlers. Group standard-library, third-party, and
  local imports.
- Add concise docstrings where behavior or data shape is not obvious. Comments
  should explain invariants and intent, not restate code.
- Do not add new dependencies when NumPy/SciPy/Pandas/PyQtGraph already provide
  the required operation.
- Add or update focused regression tests for loading, persistence, schema
  compatibility, numerical fitting, threading, or other non-trivial behavior.
  Choose checks by the affected contracts, following the root-level commands
  above. Report actual results, warnings and untested limits; do not label a
  focused run as a full-suite pass.
- GUI tests should monkeypatch file dialogs and warning dialogs rather than
  requiring user interaction.

## Common pitfalls

- PyTables lists `trace_10` before `trace_2` unless names are explicitly sorted
  by their integer suffix.
- NaN rows in fixed-width arrays represent filtered/problem events; embedding
  code must remove them for fitting and reinsert results at the original rows.
- Metadata changes can originate in multiple tabs. Use the existing `on_exit`,
  `re_init`, and parent synchronization paths instead of creating a second state
  store.
- Tab 3 uses Matplotlib while most other interactive plots use PyQtGraph; Qt and
  Matplotlib events have different coordinate/key representations.
- UI controls found inside triple-quoted blocks are disabled, even if their
  handler methods still exist. Inspect the active widget wiring: formerly
  disabled imports may now be exposed by the Load events dialog.
- Peak loading can recover readable analyses alongside unreadable ones. Retain
  diagnostic details without turning a partial success into a blocking warning
  or rewriting/removing HDF nodes during a read.
