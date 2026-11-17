# TraceTamer

TraceTamer is a desktop application for solid-state nanopore event analysis.
It unifies current trace inspection, event extraction, event classification
and peak analysis into a single program. All data and metadata is stored in a single, easily portable HDF5 file.

## Common issues
### Interface too large/small
The interface sizes itself from the system font and the display scaling the
operating system reports, so it should fit the screen on any machine. The
panels of controls wrap onto further rows as the window narrows, rather than
running off the edge, and the settings that are configured once rather than
used live in their own windows reached from the Settings panel.

Should an override still be needed, Qt reads `QT_SCALE_FACTOR` from the
environment, so it can be set for a single launch without editing the source:

```powershell
$env:QT_SCALE_FACTOR = "0.8"; tracetamer
```

## Installation and launch

TraceTamer installs as a Python package and provides a `tracetamer` command.
A dedicated environment is recommended. Use standard 64-bit Python 3.14;
other versions and free-threaded builds have not been validated here.

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install tracetamer
tracetamer
```

`python -m tracetamer` starts it as well, which is useful when the scripts
directory of the environment is not on the PATH.

To work on the source instead, install the checkout in editable mode. The
test dependencies come with the `dev` extra, and `requirements.txt` pins the
exact versions used for development:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest
```

The analysis layer carries no dependency on the interface, so it can be used
on its own from a script or a notebook:

```python
from tracetamer.extractor_utils.traces import traces_manager_from_filelist
from tracetamer.extractor_utils.event_detection import EventExtractor
```

The application uses PyQt6 and PyQtGraph. Scientific dependencies include NumPy,
SciPy, pandas, PyTables and scikit-learn. PyWavelets and the TDMS and ABF
readers are installed as well. Isomap replaces PHATE in the standard
installation because the old PHATE dependencies do not support this stack;
PHATE remains available through the `phate` extra
(`pip install "tracetamer[phate]"`) where its dependencies can be satisfied.

## First analysis

1. Open **Event extraction** (Tab 0), select recordings, and check the loaded
   signal, sampling interval and signal units.
2. Inspect a recording, choose a baseline estimator and detection parameters,
   and detect events. Review the results and adjust the settings as needed.
3. Send the accepted events to Tab 1. Alternatively, load already extracted
   events directly in Tab 1.
4. In Tab 1, check the sample rate and open **Refine event limits and create
   HDF5**. Trial an event-limit detection algorithm on individual events.
5. Optionally choose **Load/create event timestamps**, then **Process events
   and Create HDF5**. Keep the application open until saving finishes.
6. Use Tab 2 for representations and category assignments, Tab 3 for category
   review and peak analysis, and Tab 4 for individual event inspection.

Use **Load HDF** to reopen an analysis. **Save HDF** opens a Save As dialog;
metadata is also saved when leaving analysis tabs. Closing an analysis offers
the choice to save, discard changes or cancel closing.

## The five tabs

### Tab 0: Event extraction

- Inspect full TDMS recordings or ABF recording sweeps. TDMS loading selects the
  channel with the most samples across all groups. ABF loading uses a channel
  labelled with current units and offers a choice when several are available.
- Estimate the baseline using morphological, percentile/median or mean methods.
  Morphological is the default. The baseline window must suit the event lengths:
  a window that is too short can follow a long event and reduce its apparent depth.
- Detect threshold crossings, refine event edges against the detection baseline,
  and join neighbouring events according to the joining window.
- Review events individually, reject events manually, or apply property filters.
  Rejected events remain browsable; only accepted events are sent to Tab 1.
- Run automatic extraction from the next file, optionally with plotting.
  **Show baseline**, **Show events** and **Reset view on change** control the view.

Pause automatic extraction to edit detection, baseline and filtering settings.
Resuming rebuilds the extractor for the remaining files and time allowance;
time spent paused does not consume that allowance. Filters remain available
after pausing or stopping.

Threshold detection uses the baseline-corrected, downsampled signal. Edge
refinement maps back to the original sample coordinates. Padding is measured in
raw samples; the joining window is expressed in downsampled samples. Read the
parameter tooltips when changing downsampling.

Each recording is processed independently. Events crossing a file boundary are
not joined across files. An event reaching the end of a recording may represent
only part of the physical event and is not automatically labelled incomplete.

### Tab 1: Load and Histogram

Tab 1 accepts events from Tab 0, event TDMS files, compatible HDF input, or
NumPy collections (`.npy` and `.npz`). The application also displays all-points
and duration histograms.

The preprocessing dialog lets you navigate events, trial event-limit detection,
prepare timestamps, and process the collection into HDF5. Processing generates
event metadata and fixed-length processed arrays. Events excluded by the length
criterion use category **11: Filtered**; preprocessing problems use category
**12: Pre-processing problems**.

Threshold refinement starts its X₀ search at padding + 10 samples. If a start
or stop cutoff is never reached, or the limits are equal or reversed, it uses
the incoming Tab 0 event bounds when available. Otherwise it uses a dummy
width of 10 samples, clamped to the trace length. Preview and batch processing
use the same fallback.

Check the acquisition rate in **kHz**, especially for imported event arrays.
Use **Rate (kHz)** under Additional Tools to change the rate for every event.
For TDMS events still linked to the active Tab 0 session, both tabs update
together. ABF acquisition rates keep their existing handling for now.
Event durations are reported in **microseconds**, event currents in **nA**, and
charge deficits in **fC**. Signal values must be supplied in the expected units
for those quantities to be meaningful.

#### Event timestamps

Timestamps are prepared in memory and stored in the existing event metadata
column `Timestamps` when the analysis is created. They are expressed in seconds.

- **Events extracted in Tab 0:** use the timing associated with the same channel
  used for detection, plus the event's position in that recording. These times
  are relative to the experiment start, not calendar timestamps. Meaningful
  experiment timing requires full recordings with valid timing metadata.
- **Auto-detect .dat in folder (full trace)** or **Select .dat file (full trace):**
  load a tab-separated statistics file with `Time in file/s` and `File number`.
  File numbers start at 1. Set the recording duration correctly: the timestamp
  is `Time in file/s + recording_duration * (File number - 1)`.
- **Load timestamps (Jamie):** load a tab-separated file containing
  `Event timestamp (s)`.

Statistics rows must correspond to the loaded events in their original order.
The loader validates finite values and event counts. Loading new events clears
previously prepared timestamps.

Rate changes multiply the complete timeline, including the offsets between
recordings. Changing 1000 to 250 kHz multiplies timestamps by four. This
multiplier also applies when exporting downsampled TDMS events. The interval
histogram opens in a normal Qt dialog attached to the preprocessing dialog.

The existing `detection_parameters` and `threshold_parameters` HDF attributes
are readable JSON dictionaries. Detection settings contain one global
snapshot, without a growing dictionary of settings for individual recordings.
Older pickled dictionaries remain readable. Tab 0 event bounds stay in memory.

### Tab 2: 2D Representation

Choose the displayed X and Y variables, or calculate a representation using
t-SNE, Isomap or PCA (PHATE remains available in existing environments that
already provide it). Isomap exposes neighbours, distance metric and eigen
solver, with defaults of 5, `minkowski` and `auto`. Category checkboxes control the displayed
categories. The interaction button cycles between navigation, multi-event
selection and single-event selection; press **F** to change mode.

The **Controls** tile provides marker size, reset view, key controls and zoom/pan.
The plot and right panel initially share the available width equally; drag the
divider to change the split.

**Clustering** opens a dialog for scikit-learn HDBSCAN, DBSCAN or KMeans. It uses
the currently selected pair of displayed variables. **Normalize axes** scales
the input axes internally for clustering only; it does not change the plot or
stored representation.

With **Only selected categories** enabled, assignments are restricted to those
events and new categories use available numbered slots from 1 to 9. Density
clustering reserves the last available slot for noise/trash; clusters exceeding
the category cap also go there. When selected-only mode is disabled, clustering
can use categories 0 to 9 and warns before overriding existing numbered
assignments. Empty categories can be reused/deleted in the dialog. Noise/trash
is a normal numbered category, separate from **10: Deleted**.

Clustering reflects the chosen representation and parameters; inspect the events
before interpreting the categories physically.

### Tab 3: Class overview & Peak analysis

Review events by category, rename categories, and delete empty categories.
Deleting a populated category asks where to move its events. Peak-analysis
tools produce peak tables stored with the analysis.

### Tab 4: Single event viewer

Inspect individual events, their metadata and peaks. Review or adjust peak
annotations and save the updated peak tables and event metadata.

## Saving and compatibility

Analysis files retain the established HDF structure:

```text
/trace_data/raw_traces
/trace_data/processed_traces
/trace_metadata/trace_metadata_table
/peak_data
/program_attributes
```

Preprocessing saves, normal metadata saves, Save As and peak-table saves are
written to a temporary file beside the destination. The destination is replaced
only after all writes in that operation succeed and the file handles close.
On failure, the operation reports an error and preserves the previous destination.
Save As changes the active filename only after a successful save. A failed save
prevents the corresponding tab switch or requested save-and-close action.

This needs temporary disk space for another copy of the analysis file and can
take longer for large files, particularly on external drives. If the process is
terminated abruptly, a hidden sibling `.tmp.h5` file may remain; the application
does not automatically recover or load it.

Tab 0 event bounds and detection/review state are session-only. Reopening HDF
restores the analysis, not the original Tab 0 detection session. Detection and
Tab 1 preprocessing settings use the existing `detection_parameters` and
`threshold_parameters` attributes. Legacy HDF compatibility is covered by
regressions using preserved example files.

## Tests

From the project root:

```powershell
python -m pytest -q tests
```

Focused batches are useful when diagnosing native Qt/PyTables failures:

```powershell
python -m pytest -q tests/test_saving_failures.py tests/test_loading.py tests/test_app.py
python -m pytest -q tests/test_event_boundaries.py tests/test_event_joining.py
python -m pytest -q tests/test_visualization.py tests/test_clustering.py
```

See [tests/README.md](tests/README.md) for the fixture policy and coverage.
Checked-in HDF fixtures must remain unchanged; save tests use temporary copies.

## Source layout

The maintained application in this checkout is the root `main.py`,
`tab0_pyqtgraph.py` through `tab4_singletrace.py`, and their supporting modules.
`extractor_utils/` contains recording, baseline and event-extraction logic;
`hdf_saving.py` handles staged file replacement. `tests/` contains regressions.
The other source snapshots and backup folders are not alternative launch targets
for this version.
