# TraceTamer

TraceTamer is a GUI program to analyse events from solid-state nanopore current traces. It was developed for the analysis of double-stranded acids, but can also be used for other sample types. Its main focus is the efficient classification of distinct event populations. TraceTamer achieves this through interactive 2D visualisations of both event-level attributes and dimensionality reduction algorithms. All assignments can be quickly reviewed and manually changed by the user efficiently, to account for the shortcomings for edge cases that the algorithms generally pose. TraceTamer also includes peak analysis for labelled nucleic acids. A unified HDF5-based data structure enables flexible reopening and easy access for downstream analysis.


## Installation

### Zipped file (windows only)
An isolated Python distribution with all necessary packages and batch files to run the package and update the newest version from github, is available here:
[Download TraceTamer for Windows](https://drive.google.com/file/d/1Q3RKfHW2LE_m7ovpbt4H77wCvf0I-Zhs/view?usp=drive_link)

### Package installation via command line
Tracetamer is released as a PyPi package, and can be installed and run for 64-bit CPython 3.14 via
```bash
python -m pip install tracetamer
tracetamer
```
All depenedencies will be automatically installes
pip refuses other versions. Python 3.15 is not
usable yet, because h5py, numexpr and ndindex publish no 3.15 wheels for any
platform. Lower Python versions and free-threaded builds may work, but are untested.
It is recommended to install tracetamer into a virtual environment via venv.

After installing, it can be run via
```bash
tracetamer
```
or 

```bash
python -m tracetamer
```
, which helps when the environment's
scripts directory is not on PATH.

| Extra | Adds |
| --- | --- |
| `tracetamer[dev]` | pytest, pytest-qt, pytest-timeout |


## Input formats
1. Raw current traces: 
   1. .tdms
   2. .abf
2. Individual events
   1. .tdms
   2. .npz/.npy files (see SI of publication for details)
TraceTamer takes raw TDMS or ABF recordings through event extraction,
classification and peak analysis, and stores everything — data, metadata and
analysis state — in a single portable HDF5 file.


## Analysis stages

TraceTamer is structured into different tabs, which each correspond to the different stages of SSNP data analysis of nucleic acids.

### High level overview of the tabs and core functionality

1. **Tab 0 - Event detection** — load recordings, then detect, review and reject events either individually or by event attribute filter. Finally, send accepted events to Tab 1.
2. **Tab 1 - Event pre-processing** — load individual events (if events extraced outside of TraceTamer), Histogram overview, refine event limits and create the HDF5 file.
3. **Tab 2 - Population-level assignment** — Interactive 2D representations of events, where multiple events can be selected, previewed, and assigned to a category . Choose between conventional event attributes (duration, mean current blockade) or dimensionality reduction algorithms (PCA, t-SNE, ISOMAP). 
4. **Tab 3 - Multi-event review** — Display multiple events, select and re-assign categories. Peak analysis (optional).
5. **Tab 4 - Single event review** — Inspect individual events, including event duration and peak information. Adjust start and end times of event and individual peaks.

Across all tabs, the buttons at the top of each tab allow users to:
- **Load HDF** allows users to load an HDF5 file to reopen an analysis.
- **Save HDF as** opens a dialog to save the HDF5 file to a new location.
-  **Show Metadata** Shows useful measurement information, including original measurement data file location, number of events, event finder and analysis parameters, etc.
- **Reset/Restart program** closes the current analysis and resets the program to its initial state.

### Extended explanation of the tabs

Start in Tab 0 if you have full recordings, or in Tab 1 if you have already
extracted individual events. After preprocessing, use Tab 2 to select event
populations, Tab 3 to review their category assignments, and Tab 4 to inspect
or correct individual events. Category changes carry between these views.
The illustrations below show the main controls and analysis steps in a
simplified layout.

**Preprint:** forthcoming; link to be added here.

#### Tab 0 — Extract and review events

![Tab 0: select recordings, detect events in the full trace, and review individual events](https://github.com/user-attachments/assets/62119205-8d26-4902-beff-a9437e3dff4a)

Load TDMS recordings or ABF sweeps, then check the sampling interval and
current units before detection. TDMS input uses the channel with the most
samples. For ABF files, select the current channel if the file contains more
than one.

Set the downsampling factor, rolling baseline window, blockade threshold and
event padding in **Detection parameters**. Use **Extended settings** to choose
a percentile/median, mean or morphological baseline estimator, apply denoising,
or change the edge-detection and joining settings. For a rolling median, use a
window longer than twice the longest expected event so the baseline does not
follow the blockade. The full-trace option uses a constant baseline instead.

The left plot shows the recording and detected events; the right plot shows
the current event. Click an event in the recording or use the navigation
buttons to inspect it. Rejected events remain visible for review, and you can
accept or reject them manually.

Choose how to run detection:

- **Detect in trace** replaces the results for the current recording.
- **Continuous** detects events as you visit recordings. Committing a detection
  or filter edit re-detects the current trace with the new settings, replacing
  that trace's previous results and review decisions. Other traces keep their
  results.
- **Detect in all** processes the selected recordings automatically. Choose
  whether to plot results as it runs, apply a file limit, or append from the
  next file. Plotting runs can be paused to adjust settings and then resumed.

Use **Filter events** to set lower and upper limits for charge deficit,
duration, peak current, mean current or local baseline noise. **Filter new
events** applies these limits during manual detection; automatic detection has
its own **Apply filtering** option. Under **Filtering - manual analysis**,
**Current trace** updates filter rejections for that trace while keeping manual
rejections. **All events** asks before replacing previous review decisions
across the dataset.

Enable **Join events between traces** in **Extended settings** when the files
are consecutive parts of one recording. This also uses neighbouring samples
for baseline estimation. Turn it off for unrelated recordings.

When you have reviewed the results, choose the raw, downsampled or available
denoised event representation and send the accepted events to Tab 1. Rejected
events are not sent.

**Live folder monitoring (experimental, Windows).** In **TDMS (folder)** mode,
enable **Update selected folder** under **Extended settings** to discover new
files. Set the refresh interval and minimum time since a file was modified;
both default to 10 seconds. Orange, struck-through files are not ready to read.
**Update now** checks the folder immediately.

With plotting enabled and no file limit, automatic detection waits at the end
of the folder and continues when new files become ready. Press **Stop** to end
the run. Pausing also pauses folder updates. This mode assumes the acquisition
permanently closes completed files. If an existing file changes, re-detect its
events before sending them. A recording at a file boundary may also need
re-detection when the next file arrives; completed files are not automatically
reprocessed. Monitoring does not cover ABF, individually selected files or JB
timestamp folders.

#### Tab 1 — Prepare events and create the analysis file

![Tab 1: event-length and current histograms used to prepare an analysis](https://github.com/user-attachments/assets/5a78a8b3-bf20-4838-aadb-ccc23ae5c820)

Use the events sent from Tab 0, or **Load events** to import event TDMS files.
NumPy collections (`.npy` or `.npz`), or compatible custom HDF5 events.
Already extracted events can enter the workflow here without going through
Tab 0. For NumPy input, each event must be a non-empty 1D current array in nA.
An NPZ archive contains one event per entry; a numeric NPY array contains one
event per row. Different-length events can also be stored in an NPY object
array. See the [NumPy import guide](numpy_event_import_guide.tex) for examples.
Set the sampling rate separately using **Rate (kHz)**.

The histograms help you choose the preprocessing settings:

- Use the event-length histogram to set the maximum length for the processed
  arrays. Events at or above this limit remain available in **Filtered**.
- Use the all-points current histogram to identify the open-pore and DNA
  current levels. Set the **DNA Level (I0)** used by the boundary-refinement
  methods that depend on it.

Open **Refine event limits and create HDF5** to preview how event starts and
ends are assigned. Choose a length-based, threshold-based, local-baseline/noise
or simple-threshold method, adjust its parameters, and check several events
before processing the collection. This step calculates event metadata and
creates padded and stretched trace arrays for later analysis. Events with
unusable boundaries remain accessible in **Pre-processing problems**.

The preprocessing dialog also lets you prepare event timestamps:

| Source | What to provide |
| --- | --- |
| Events from Tab 0 | Timing is carried over where available, relative to the experiment start. |
| Full-recording `.dat` statistics | Tab-separated `Time in file/s` and `File number` columns, with file numbers starting at 1. Set the duration of each recording; timestamps are `Time in file/s + duration × (File number − 1)`. This assumes consecutive, equal-duration recordings without gaps. |
| External event timestamps | A tab-separated file containing an `Event timestamp (s)` column. |

Timestamp rows must follow the original event order. Loading another event
collection clears prepared timestamps. Check the sampling rate before
processing: changing it rescales event durations and the associated timeline,
including offsets between recordings.

After creating the HDF5 file, **Denoising** offers Bessel, Butterworth and
stationary-wavelet filters. Saved denoised traces can be selected for subsequent
review and analysis alongside the raw events.

#### Tab 2 — Select and classify event populations

![Tab 2: select a group in the scatter plot, inspect its trace overlay, and assign a category](https://github.com/user-attachments/assets/683027f8-9ac4-447b-bdef-331c68e18462)

Start with a plot of two event attributes, such as duration against mean
current. Each point represents one event. Choose the axes from the dropdowns,
then switch between the three interaction modes:

1. **Multi-event selection:** draw around a population and inspect the selected
   traces in the overlay. Press a number key (`0`–`9`) to assign them to a
   category. If the category does not exist, you are asked to name it.
2. **Single-event selection:** click near a point to inspect and classify the
   nearest event. This is useful for checking outliers or the edge of a
   population.
3. **Navigation:** pan and zoom to inspect a smaller region of the plot.

Use the category checkboxes to show or hide populations. An event belongs to
one category at a time; assigning it elsewhere moves it out of its previous
category. `Delete` moves selected events to **Deleted**, where they remain
available for inspection.

**Compare event shapes with dimensionality reduction.** If duration and current
do not separate the events you want, try PCA, t-SNE, UMAP or Isomap. PHATE is
also available when installed. These methods use the processed traces rather
than just a pair of event attributes. Choose the trace representation and
whether to use only the checked categories. Stretched traces put events on a
common length scale, which can help compare barcode or folding patterns.
Custom weighting can emphasise a selected part of each event. The parameter
explanation dialog describes the controls for the chosen method.

Inspect the traces behind each group before assigning a physical
interpretation. In particular, distances and orientations in nonlinear
representations are not calibrated physical quantities. Use **Save embedding**
to name and retain a result; its coordinates then appear in the axis dropdowns
and can be plotted against other event attributes.

**Clustering** offers HDBSCAN, DBSCAN and KMeans on the two displayed variables.
**Normalize axes** changes the input used for clustering. **Only selected
categories** limits which events are reassigned. Review the resulting groups
in Tabs 3 and 4 before accepting the classification.

#### Tab 3 — Review categories across many events

![Tab 3: review a grid of events from one category and reassign selected traces](https://github.com/user-attachments/assets/26106860-f90c-4ae8-9fd8-0c024d618cee)

Choose a category to display its events in a grid. Click an event to select it,
hold `Ctrl` while clicking to select several, or press `A` to select the whole
page. Use the number keys to reassign the selection, or `Delete` to move it to
**Deleted**. Double-click an event to open it in Tab 4.

Use the page buttons or `q`/`e` to move through the category. Reviewing from the
last page backwards can reduce repeated checks: when you reassign events, the
remaining events move up to fill the grid.

Adjust the number of traces shown, use shared axes to compare amplitudes or
durations, and toggle the DNA level or event-duration shading. You can choose
raw or saved denoised traces and export the displayed grid as a figure,
including PDF or SVG. Category controls let you rename a category or move its
events elsewhere before deleting it.

Tab 3 also opens peak analysis and loads saved peak results. Peak shading lets
you check assignments across many events before opening individual cases in
Tab 4.

#### Tab 4 — Inspect and correct individual events

![Tab 4: inspect one event and adjust its start and end markers](https://github.com/user-attachments/assets/2e938575-2069-4829-a3ba-7d260a155064)

Use this view when an event needs closer inspection. Navigate with the event
buttons or `q`/`e`, or enter a trace ID directly. Select the raw or a saved
denoised trace, inspect its metadata, and change its category with the dropdown
or number keys.

To correct an event boundary, click its start or end marker, move it to the
intended position, and click again to finish. The duration and derived event
metadata are updated. Peak markers can be edited in the same view, as
described below. Finish an edit before navigating to another event; pending
changes are committed when you navigate or save.

#### Peak analysis — Detect peaks in Tab 3 and refine them in Tab 4

![Peak analysis: SciPy peak detection, bi-Gaussian fitting, and manual peak-boundary editing](https://github.com/user-attachments/assets/05abbd5d-7583-4f28-91e9-1801a3ffb3c0)

Open peak analysis from Tab 3, choose the current category or all events, and
select the raw or denoised trace source. Try the settings on several events
before running the analysis across the selection. Set a maximum number of
peaks if appropriate for your sample.

- **(a) SciPy peak detection** uses prominence and minimum width to find candidate
  peaks. Optional boundary refinement uses smoothing and an outward search to
  adjust the peak limits. The results include positions, boundaries, heights
  and integrals.
- **(b) Bi-Gaussian fitting** fits asymmetric peaks together with a sloped baseline.
  Use it when you want fitted peak heights and areas that account for baseline
  drift. Check the fitted curves and baseline against the measured trace.

Give each analysis a name when saving it. You can retain different parameter
sets or categories in the same HDF5 file and load them again from Tab 3.

**(c) Manual peak review in Tab 4.** Enable peak attributes to display the quantities you want above each
peak. Move a boundary marker to correct an assignment; the corresponding peak
metrics are recalculated. Use **Add peak** or **Delete peak** for missing or
spurious peaks. Bi-Gaussian components and their fitted baseline can also be
edited; these changes are recorded in the saved edit status.

## Saving and reopening an analysis

The HDF5 file contains the imported event traces, processed and denoised
representations, event metadata, categories and saved peak analyses. Named
embeddings are stored with the event metadata. Use **Save HDF as** to make a
separate copy before trying a different analysis. To reopen another
measurement, start a fresh session or use **Reset/Restart Program**, then
**Load HDF**.

Tab 0's recording list and accept/reject review session are not restored from
the HDF5 file. Only the accepted events sent to Tab 1 enter that analysis.

When updating an analysis, TraceTamer writes a temporary copy before replacing
the destination. Keep enough free space for a second copy of the file. If a
save fails, the previous file is retained and the requested tab switch or close
is stopped. A temporary `.tmp.h5` file left after an interrupted save is not
recovered automatically.

### Units and data access

Event durations are stored in **microseconds**, currents in **nA**, charge
deficits in **fC**, and event timestamps in **seconds**. Imported currents must
already use the expected units.

| Category | Meaning |
| --- | --- |
| 0 | Unassigned |
| 1–9 | User-defined categories |
| 10 | Deleted; events are retained, not physically removed |
| 11 | Filtered by the preprocessing length limit |
| 12 | Pre-processing problems |

The file can also be inspected with HDF5 tools or accessed from Python:

```text
/trace_data/raw_traces                 individual imported events
/trace_data/processed_traces           padded and stretched arrays
/trace_data/denoised_traces             saved denoised representations
/trace_metadata/trace_metadata_table   event attributes and categories
/peak_data                            named peak analyses and fit tables
/program_attributes                   measurement and analysis settings
```

Peak positions and boundaries are stored as **zero-based sample coordinates
within the full saved event**, not times or positions in the original
recording. Ordinary peaks use `peak_position_abs`, `l_index_abs` and
`r_index_abs`; loaded older tables may also retain their relative-coordinate
columns. Bi-Gaussian positions use the unsuffixed columns `peak_position` and
`fit_center`, with `core_start`/`core_end` in the fit table. Its fitted baseline
is `m*x+b`, with the intercept defined at sample zero of the full event.
Fitted centres and widths can be fractional. New peak/fit tables carry the
attribute `coordinate_system="full_event_samples_v1"`; older, unmarked
bi-Gaussian fits need to be reanalysed.

## Plot controls and keyboard shortcuts

Most plots support mouse-wheel zoom, dragging to pan, and a right-click menu
for plot settings and export. Hover over an axis while scrolling to zoom that
axis. Tab 3 uses a Matplotlib grid with its own figure-export control.

Shortcuts apply when the plot has focus. Text fields keep normal typing
behaviour.

| Tab | Key | Action |
| --- | --- | --- |
| 0 | `q` / `e` | Previous / next recording |
| 0 | `←` / `→` | Previous / next event |
| 0 | `a` / `r` | Accept / reject the current event, then advance |
| 0 | `f` | Reject the current recording's events and advance |
| 2 | `F` | Cycle navigation, multi-event selection and single-event selection |
| 2 | `Esc` | Clear the selection outlines |
| 2–4 | `0`–`9` | Assign selected/current events to a category |
| 2–4 | `Delete` | Move selected/current events to Deleted |
| 3 | `Ctrl` + click | Select multiple events |
| 3 | `A` | Select all events on the page |
| 3 | `q` / `e` | Previous / next page |
| 4 | `q` / `e` or `←` / `→` | Previous / next event |
| 4 | `A` / `D` | Add / delete a peak |

Tab 0's **Key controls** and Tab 2's **Show key controls** provide reminders.

## Troubleshooting

**The interface is too large or too small.** The controls follow the system
font and display scaling, and wrap as the window narrows. Drag the divider
above the plots to adjust the space used by the file list. If needed, set a Qt
scale factor before starting the program:

```bash
# macOS or Linux
QT_SCALE_FACTOR=0.8 tracetamer
```

```cmd
:: Windows Command Prompt
set QT_SCALE_FACTOR=0.8 && tracetamer
```

```powershell
# Windows PowerShell
$env:QT_SCALE_FACTOR = "0.8"
tracetamer
```

For the Windows zipped distribution, the same setting can be changed in its
launch `.bat` file.

**Imported event durations or currents look wrong.** Check the sampling rate
in kHz and the input current units in nA. A NumPy import does not read a time
column or infer these units.

**An event is missing from a dimensionality-reduction result.** Check its
category and preprocessing result. Events without usable processed traces are
omitted from embeddings and automatic clustering; their raw traces remain
available for review.

## Development

```bash
git clone https://github.com/brewburgr/TraceTamer.git
cd TraceTamer
python -m pip install -e ".[dev]"
python -m pytest --timeout=300
```

Use CPython 3.14 and run commands from the repository root. An editable install
uses `src/tracetamer/` directly; reinstall after changing package dependencies
or metadata in `pyproject.toml`.

Read [AGENTS.md](AGENTS.md) for the project structure and development rules,
and [tests/README.md](tests/README.md) for test data and focused checks.
Checked-in HDF5 fixtures must not be modified. CI tests Linux, macOS and
Windows and checks the package build.

`requirements.txt` records the pinned development environment;
`pyproject.toml` defines the dependency ranges for installation.

### Releases

Update `__version__` in `src/tracetamer/__init__.py` and create a matching
`vX.Y.Z` tag. Pushing the tag starts the release workflow, which checks the
version, builds the package and publishes to PyPI after the configured
environment approval. A manual run defaults to TestPyPI; check the selected
target before starting it.

## Scripted use

Event detection can also run from a script or notebook:

```python
from tracetamer.extractor_utils.traces import traces_manager_from_filelist
from tracetamer.extractor_utils.events import EventRules
from tracetamer.extractor_utils.baseline import RankEstimator
from tracetamer.extractor_utils.event_detection import EventExtractor

traces = traces_manager_from_filelist(["recording_001.tdms", "recording_002.tdms"])
for trace in traces:
    trace.set_time_increment(1e-6)          # seconds per sample

rules = EventRules(
    ["threshold", "decimate factor", "event padding"],
    [-0.1, 10, 250],                        # nA, downsampling, raw samples
)
extractor = EventExtractor(traces, rules, RankEstimator(kernel_size=1000))
found = extractor.process_all_traces()

for event in found.events.values():
    values = event.filter_values()
    print(event.name, event.file, values["duration"], values["peak_current"])
```

`traces_manager_from_filelist` also accepts ABF paths and returns one trace per
sweep. For ABF data, keep the acquisition interval supplied by the reader
instead of setting it to the TDMS interval shown above.

## Licence

AGPL-3.0-or-later. See [LICENSE](LICENSE).
