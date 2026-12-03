# TraceTamer

TraceTamer is a GUI program to analyse events from solid-state nanopore (SSNP) current traces. It was developed for the analysis of double-stranded nucleic acids, but can also be used for other sample types. Its main focus is the efficient classification of distinct event populations. TraceTamer achieves this through interactive 2D visualisations of both event-level attributes and dimensionality reduction results. You can review and manually change all assignments to correct cases the algorithms handle poorly. TraceTamer also includes peak analysis for labelled nucleic acids. A unified HDF5-based data structure enables flexible reopening and easy access for downstream analysis.

*Contents*

- [Citation](#citation)
- [Installation](#installation)
- [Input formats](#input-formats)
- [Analysis stages](#analysis-stages)
- [Saving and reopening an analysis](#saving-and-reopening-an-analysis)
- [Units and data access](#units-and-data-access)
- [Plot controls and keyboard shortcuts](#plot-controls-and-keyboard-shortcuts)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Scripted use](#scripted-use)
- [Licence](#licence)

## Citation

If you use TraceTamer in your research, please cite the following publication/preprint:

INSERT CITATION HERE

## Installation

### Option 1 - ZIP distribution (Windows only)
An isolated Python distribution is available with all necessary packages and batch files to run TraceTamer and update it from GitHub. Unpack the zip available here and you are ready to go, just run run_tracetamer.bat.

[Download TraceTamer for Windows](https://drive.google.com/file/d/1Q3RKfHW2LE_m7ovpbt4H77wCvf0I-Zhs/view?usp=drive_link)

### Option 2 - Package installation via command line
TraceTamer is released as a PyPI package and can be installed for 64-bit CPython 3.14 via
```bash
python -m pip install tracetamer
```
All required dependencies are installed automatically. The package requires
Python 3.14; pip refuses earlier and later versions. Free-threaded builds
have not been tested. Installation into a virtual environment via `venv`
is recommended.

After installing, it can be run via
```bash
tracetamer
```
or alternatively via

```bash
python -m tracetamer
```
which helps when the environment's
scripts directory is not on `PATH`.

| Extra | Adds |
| --- | --- |
| `tracetamer[dev]` | pytest, pytest-qt, pytest-timeout |


## Input formats
1) Full recordings:
   1) `.tdms`
   2) `.abf`
2) Individual events
   1) `.tdms`
   2) `.npz`/`.npy` files (see the Tab 1 description below for format requirements)
   3) Compatible custom HDF5 files containing a `current_data` group
3) Saved TraceTamer HDF5 analyses, reopened with *Load HDF*


## Analysis stages

TraceTamer is structured into different tabs, which each correspond to the different stages of SSNP data analysis of nucleic acids.



### High-level overview of the tabs and core functionality

1. *Tab 0 - Event detection* — load recordings, then detect, review and reject events either individually or by event attribute filter. Finally, send accepted events to Tab 1.
2. *Tab 1 - Event pre-processing* — load individual events (if extracted outside TraceTamer), inspect histograms, refine event limits and create the HDF5 file.
3. *Tab 2 - Population-level assignment* — interactive 2D representations of events, where multiple events can be selected, previewed, and assigned to a category. Choose between conventional event attributes (duration, mean current blockade) or dimensionality reduction algorithms (PCA, t-SNE, UMAP, Isomap).
4. *Tab 3 - Multi-event review* — display multiple events, select and reassign categories. Peak analysis (optional).
5. *Tab 4 - Single-event review* — inspect individual events, including event duration and peak information. Adjust start and end positions of events and individual peaks.

Across all tabs, there are 4 buttons at the top:

- *Load HDF* allows you to load an HDF5 file to reopen an analysis.
- *Save HDF as* opens a dialog to save the HDF5 file to a new location.
- *Show Metadata* shows useful measurement information, including original measurement data file location, number of events, event finder and analysis parameters, etc.
- *Reset/Restart Program* closes the current analysis and resets the program to its initial state.

### Extended explanation of the tabs

A (slightly oudated) explanation video is available [here](https://www.youtube.com/watch?v=CHDADoRSgUk), covering Tab 1 to 4 and an explanation of the HDF5 file structure. 

#### Tab 0 — Extract and review events

![Tab 0: select recordings, detect events in the full trace, and review individual events](https://github.com/user-attachments/assets/62119205-8d26-4902-beff-a9437e3dff4a)

Load TDMS recordings or ABF sweeps. You can change relevant *Detection parameters*, such as the minimum threshold, the downsampling factor, the rolling baseline window and event padding. You can also configure *Extended settings* (not shown in the picture) to choose different baseline estimators, apply denoising, and refine edge-detection and joining settings. For TDMS recordings, *Time increment (s)* is set manually or read with *Get from file*; it is not adopted automatically on loading. ABF input uses its recorded sampling interval. For a rolling median, use a window longer than twice the longest expected event so the baseline does not
follow the blockade. The full-trace option uses a constant baseline instead.

The left plot shows the recording and detected events; the right plot shows
the current event. Click an event in the recording or use the navigation
buttons to inspect it. Rejected events remain visible for review, and you can
accept or reject them manually.

Choose how to run detection (includes options not shown in the picture):

- *Detect in trace* replaces the results for the current recording.
- *Continuous* detects events as you visit recordings. Committing a detection
  or filter edit re-detects the current trace with the new settings, replacing
  that trace's previous results and review decisions. Other traces keep their
  results.
- *Detect in all* processes the selected recordings automatically. Choose
  whether to plot results as it runs, apply a file limit, or append from the
  next file. Plotting runs can be paused to adjust settings and then resumed.

Use *Filter events* to set lower and upper limits for charge deficit,
duration, peak current, mean current or local baseline noise. *Filter new
events* applies these limits during manual detection; automatic detection has
its own *Apply filtering* option. Under *Filtering - manual analysis*,
*Current trace* updates filter rejections for that trace while keeping manual
rejections. *All events* asks before replacing previous review decisions
across the dataset.

Enable *Join events between traces* in *Extended settings* when the files
are consecutive parts of one recording. This also uses neighbouring samples
for baseline estimation. Turn it off for unrelated recordings.

When you have reviewed the results, choose the raw, downsampled or available
denoised event representation and send the accepted events to Tab 1. Rejected
events are not sent.

*Live folder monitoring (experimental, Windows).* In *TDMS (folder)* mode,
enable *Update selected folder* under *Extended settings* to discover new
files. Set the refresh interval and minimum time since a file was modified;
both default to 10 seconds. Orange, struck-through files are not ready to read.
*Update now* checks the folder immediately.


#### Tab 1 — Prepare events and create the analysis file

![Tab 1: event-length and current histograms used to prepare an analysis](https://github.com/user-attachments/assets/5a78a8b3-bf20-4838-aadb-ccc23ae5c820)

Use the events sent from Tab 0, or *Load events* to import events extracted outside of TraceTamer. TDMS files, NumPy collections (`.npy` or `.npz`), or compatible custom HDF5 files can be loaded. The sampling rate can be set via *Rate (kHz)* and initially defaults to 1000 kHz (1 MHz). Events from Tab 0 carry over the rate for the selected representation, including any downsampling. Directly imported event collections require the correct rate to be set manually.

NumPy input consists of non-empty 1D arrays of current samples in nA, with
one event per NPZ entry or per row of a numeric NPY array. Different-length
NPY events can be stored in a 1D object array containing the event arrays.
A list can be saved as separate NPZ entries with
`np.savez("events.npz", *events)`, or a dictionary of event arrays with
`np.savez("events.npz", **events)`. Time columns and sampling-rate metadata
must not be included as event entries.

The histograms help you choose the preprocessing settings:

- Use the event-length histogram to set the maximum length, in samples, for the processed
  arrays. Events at or above this limit are excluded from trace-based dimensionality reduction, but can still appear in 2D attribute plots. Their raw traces remain available for inspection in Tabs 3 and 4 in the *Filtered* category 11.
- Use the all-points current histogram to identify the *DNA Level (I0)*, used by the event limit refinement for the next step.

Open *Refine event limits and create HDF5* to preview how event starts and
ends are assigned.
Choose a length-based, threshold-based, local-baseline/noise
or simple-threshold method. You can adjust its parameters and check several events
before processing the collection.

![Event limit refinement dialog](https://github.com/user-attachments/assets/513aeaf9-b17c-4a4c-a405-140e52afaef0)

The recommended method is threshold-based. To find the start, it walks backwards from X0, a sample within the event, until the current rises above Y0, close to the baseline around zero. The end search walks backwards from the trace end, skipping the specified number of end samples, until the current falls below Y1. When a DNA level is available, Y1 initially defaults to 85% of that level. After trialling the settings, clicking *Process events & create HDF5* applies the chosen method to all events and creates the HDF5 file.
The file contains the imported and processed traces, event attributes and categories; peak analyses can be added later.
Similar to events which are too long, events with unusable boundaries or preprocessing errors have no usable rows in the processed arrays, but remain accessible as raw traces in *Pre-processing problems* (category 12).

The preprocessing dialog also lets you prepare event timestamps:

| Source | What to provide |
| --- | --- |
| Events from Tab 0 | Timing is carried over where available, relative to the experiment start. This should not be used for recording files concatenated outside TraceTamer. The warning does not apply to events joined across consecutive files in Tab 0. |
| Full-recording `.dat` statistics | Tab-separated `Time in file/s` and `File number` columns, with file numbers starting at 1. Set the duration of each recording; timestamps are `Time in file/s + duration × (File number − 1)`. This assumes consecutive, equal-duration recordings without gaps. |
| External event timestamps | A tab-separated file containing an `Event timestamp (s)` column. |

Timestamp rows must follow the original event order. Loading another event
collection clears prepared timestamps. Check the sampling rate before
processing: changing it rescales event durations and the associated timeline,
including offsets between recordings.

After creating the HDF5 file, *Denoising* offers Bessel, Butterworth and
stationary-wavelet filters. Saved denoised traces can be selected for subsequent
review and analysis alongside the raw events.

#### Tab 2 — Select and classify event populations

![Tab 2: select a group in the scatter plot, inspect its trace overlay, and assign a category](https://github.com/user-attachments/assets/683027f8-9ac4-447b-bdef-331c68e18462)

Start with a plot of two event attributes, such as the duration against mean
current shown above. Each point represents one event. The axes can be chosen from the dropdowns.
You can switch between the three interaction modes:

1. *Multi-event selection:* draw around a population and inspect the selected
   traces in the overlay. Press a number key (`0`–`9`) to assign them to a
   category. If the category does not exist, you are asked to name it.
2. *Single-event selection:* click near a point to inspect and classify the
   nearest event. This is useful for checking outliers or the edge of a
   population.
3. *Navigation:* pan and zoom to inspect a smaller region of the plot.

Use the category checkboxes to show or hide populations. An event belongs to
one category at a time; assigning it elsewhere moves it out of its previous
category. `Delete` moves selected events to *Deleted*, where they remain
available for inspection.

*Compare event shapes with dimensionality reduction.* If duration and current
do not separate the events you want, try PCA, t-SNE, UMAP or Isomap. These methods project the high-dimensional event traces into a lower-dimensional space that emphasises differences
between traces. This transformation can also be performed on differently processed
event representations, e.g. denoised and stretched events (selected from the dropdown above the lower-right plot). Stretched traces are put on a
common length scale, which can help especially when comparing barcodes.
You can also choose to use only the checked categories for the transformation, which can help to emphasise differences within a subset of events.
Custom weighting can emphasise a selected part of each event, which is especially useful for folding. The parameter
explanation dialog describes the controls for the chosen method and all other parameters in detail.

Use *Save embedding*
to name a representation and save its coordinates with the event attributes in the HDF5 analysis; its coordinates then appear in the axis dropdowns
and can be plotted against other event attributes.
*Clustering* offers HDBSCAN, DBSCAN and KMeans on the two displayed variables.
*Normalize axes* changes the input used for clustering. *Only selected
categories* limits which events are reassigned. Review the resulting groups
in Tabs 3 and 4 before accepting the classification.

#### Tab 3 — Review categories across many events

![Tab 3: review a grid of events from one category and reassign selected traces](https://github.com/user-attachments/assets/26106860-f90c-4ae8-9fd8-0c024d618cee)

Choose a category on the left to display its events in a grid. Click an event to select it,
hold `Ctrl` while clicking to select several, or press `A` to select the whole
page. Use the number keys to reassign the selection, or `Delete` to move it to
*Deleted*. Double-click an event to open it in Tab 4.

Use the page buttons, arrow keys (← →), or `q`/`e` to move through the pages. Reviewing from the
last page backwards can reduce repeated checks: when you reassign events, the
remaining events move up to fill the grid.

Adjust the number of traces shown, use shared axes to compare amplitudes or
durations, and toggle the DNA level or event-duration shading. You can choose
raw or saved denoised traces and export the displayed grid as a figure,
including PDF or SVG. Category controls let you rename a category or move its
events elsewhere before deleting it.


Tab 3 also opens peak analysis and loads saved peak results, as described in the *Peak analysis* subsection below.


#### Tab 4 — Inspect and correct individual events

![Tab 4: inspect one event and adjust its start and end markers](https://github.com/user-attachments/assets/2e938575-2069-4829-a3ba-7d260a155064)

Use this view when an event needs closer inspection. Navigate with the event
buttons or `q`/`e`, or enter a trace ID directly. You can choose between the raw and saved
denoised traces and reassign the event to a different category. Peak-area shading can be toggled with *Shadowing active*. The DNA-level and event-duration toggles are in Tab 3.
To correct an event boundary, click its start or end marker, move it to the
intended position, and click again to finish. The duration and derived event
attributes are updated. Peak markers can be edited in the same view, as
described below. Finish an edit before navigating to another event. With
*Auto-update on event/tab change* enabled, event navigation updates the working
tables; leaving the tab or saving writes them to HDF5. With auto-update
disabled, save prompts appear before moving on.

#### Peak analysis — Detect peaks in Tab 3 and refine them in Tab 4

![Peak analysis: SciPy peak detection, bi-Gaussian fitting, and manual peak-boundary editing](https://github.com/user-attachments/assets/1fe80487-0a8d-4641-a1b8-a7f8bb19751f)

The peak analysis functionality of TraceTamer is accessible from Tab 3 via *Peak detection (P)*, as shown above in (a), or by pressing `P`. It opens a dialog where you can choose the current category or all events to perform analysis on, and choose between the raw or denoised trace source. Two peak detection methods are available, introduced below.

- *(a) SciPy peak detection* uses prominence and minimum width to find candidate
  peaks. As the built-in peak-limit detection often underestimates the width, optional (but recommended) boundary refinement is available. It uses smoothing and an outward search to
  adjust the peak limits.
- *(b) Bi-Gaussian fitting* fits asymmetric peaks together with a sloped baseline.
  Use it when you want fitted peak heights and areas that account for baseline
  drift. Check the fitted curves and baseline against the measured trace.

It is recommended to try the settings on several events
before running the analysis across the selection (navigate in the peak dialog with `←`/`→` or `q`/`e`). Set a maximum number of
peaks if appropriate for your sample; this is especially useful for bi-Gaussian fitting.

Give each analysis a name when saving it. You can retain different parameter
sets or categories in the same HDF5 file and load them again from Tab 3.

After running the analysis, the embedded peak shading in the Tab 3 multi-event view lets
you check assignments across many events before opening individual cases in
Tab 4.

*(c) Manual peak review in Tab 4.* Enable peak attributes to display the quantities you want above each
peak. Move a boundary marker to correct an assignment; the corresponding peak
metrics are recalculated. Use *Add peak* or *Delete peak* for missing or
spurious peaks. Bi-Gaussian components and their fitted baseline can also be
edited; these changes are recorded in the saved edit status.

## Saving and reopening an analysis

The HDF5 file contains the imported event traces, processed and denoised
representations, event attributes, categories and saved peak analyses. Named
embeddings are stored with the event attributes. Use *Save HDF as* to make a
separate copy before trying a different analysis. To reopen another
measurement, start a fresh session or use *Reset/Restart Program*, then
*Load HDF*.

Tab 0's recording list and accept/reject review session are not restored from
the HDF5 file. Only the accepted events sent to Tab 1 enter that analysis.

When saving the HDF5 analysis, TraceTamer writes a temporary copy before replacing
the destination. Keep enough free space for a second copy of the file. If a
save fails, the previous file is retained and the requested tab switch or close
is stopped. A temporary `.tmp.h5` file left after an interrupted save is not
recovered automatically.

## Units and data access

Event durations are stored in *microseconds*, currents in *nA*, charge
deficits in *fC*, and event timestamps in *seconds*. Imported currents must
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

Peak positions and boundaries are stored as *zero-based sample coordinates
within the full saved event*, not times or positions in the original
recording. Ordinary peaks use `peak_position_abs`, `l_index_abs` and
`r_index_abs`; loaded older tables may also retain their relative-coordinate
columns. Bi-Gaussian positions use the unsuffixed columns `peak_position` and
`fit_center`, with `core_start`/`core_end` in the fit table. Its fitted baseline
is `m*x+b`, with the intercept defined at sample zero of the full event.
Fitted centres and widths can be fractional. New peak/fit tables carry the
attribute `coordinate_system="full_event_samples_v1"`; older, unmarked
bi-Gaussian fits need to be reanalysed.

## Keyboard shortcuts, plot controls, and PyQt functionality


### Keyboard shortcuts

Shared controls are grouped by function; remaining controls are grouped by tab. A slash separates a pair of actions or keys; *or* indicates alternative keys. All listed shortcuts are implemented in the current source.

#### Shared controls and event extraction

| Group | Function | Shortcut |
| --- | --- | --- |
| Navigation (Tabs 3 and 4; preview dialogs) | Previous event / page | `Q` or ← |
| Navigation (Tabs 3 and 4; preview dialogs) | Next event / page | `E` or → |
| Selection (Tabs 2 and 3) | Clear event selection and visual indicators | `R` |
| View fitting (Tabs 0, 2, 4 and preview dialogs) | Fit plot to trace | `V` |
| Category assignment (Tabs 2, 3, 4) | Assign category | `0-9` |
| Category assignment (Tabs 2, 3, 4) | Assign event(s) to category 10 (Deleted) | `Delete` |
| Diagnostics (Tabs 2 and 3; console output) | Print selected event indices | `I` |
| Diagnostics (Tabs 2 and 3; console output) | Print the number of selected events | `N` |


**Scope of shared controls.** Preview navigation applies in the Tab 1 preprocessing and denoising dialogs and the Tab 3 peak-analysis dialog. Tab 0 keeps separate controls for recording traces (`Q/E`) and extracted events (arrows). Category keys act on the selected events in Tabs 2/3 and the current event in Tab 4. `Delete` assigns category 10; stored waveforms are retained.

**Selection and view controls.** `R` clears the event selection in Tabs 2/3; in Tab 2 it also removes selection regions, highlights and labels, clears the selected-trace preview, and cancels any unfinished lasso. `V` fits both recording and event plots in Tab 0, the population plot in Tab 2, the event plot in Tab 4, and the preprocessing, denoising and peak-analysis previews. Fitting preserves the event selection. Tab 4 retains `R` for moving the event-stop marker; Tab 0 retains `R` for rejecting the current event and advancing. In Tab 2, `Esc` remains a visual-only action: it removes selection indicators but leaves events selected. Use `R` to clear the selection.



#### Controls specific to Tabs 0, 2, 3, and 4

| Group | Function | Shortcut |
| --- | --- | --- |
| Tab 0: Event extraction / Navigation and event review | Previous / next recording trace | `Q / E` |
| Tab 0: Event extraction / Navigation and event review | Previous / next extracted event | ← / → |
| Tab 0: Event extraction / Navigation and event review | Reject event and advance | `R` |
| Tab 0: Event extraction / Navigation and event review | Accept event and advance | `A` |
| Tab 0: Event extraction / Navigation and event review | Reject whole trace and move to the next trace | `F` |
| Tab 2: 2D representation / Selection | Cycle navigation / multi-event selection / single-event selection | `F` or `T` |
| Tab 2: 2D representation / Selection | Toggle a point while preserving other selections | `Ctrl` + click |
| Tab 2: 2D representation / Selection | Add enclosed events to the selection | `Ctrl` + lasso |
| Tab 2: 2D representation / Selection | Toggle selection of enclosed events | `Shift` + lasso |
| Tab 2: 2D representation / Selection | Clear visual indicators only; retain selected events | `Esc` |
| Tab 2: 2D representation / Zoom and pan | Zoom in / out on both axes | `+ / -` |
| Tab 2: 2D representation / Zoom and pan | Zoom in / out on the vertical axis | `W / S` |
| Tab 2: 2D representation / Zoom and pan | Zoom in / out on the horizontal axis | `D / A` |
| Tab 2: 2D representation / Zoom and pan | Pan left / right | ← / → |
| Tab 2: 2D representation / Zoom and pan | Pan up / down | ↑ / ↓ |
| Tab 3: Class overview and peak analysis / Selection | Toggle an event while preserving other selections | `Ctrl` + click |
| Tab 3: Class overview and peak analysis / Selection | Select all events on the current page | `A` |
| Tab 3: Class overview and peak analysis / Selection | Open an event in Tab 4 | Double-click its trace |
| Tab 3: Class overview and peak analysis / Peak analysis | Open the peak-analysis dialog | `P` |
| Tab 3: Class overview and peak analysis / Peak analysis | Load peak results | `L` |
| Tab 3: Class overview and peak analysis / Peak analysis | Trial analysis on the current event (peak-analysis dialog) | `Space` |
| Tab 4: Single event viewer / Event and peak editing | Begin adding a peak | `A` |
| Tab 4: Single event viewer / Event and peak editing | Enter peak deletion mode | `D` |
| Tab 4: Single event viewer / Event and peak editing | Begin moving the event-start marker | `W` |
| Tab 4: Single event viewer / Event and peak editing | Begin moving the event-stop marker | `R` |
| Tab 4: Single event viewer / Event and peak editing | Reset unsaved marker and peak edits | `P` |
| Tab 4: Single event viewer / Event and peak editing | Cancel peak deletion or Bi-Gaussian peak addition mode | `Esc` |

Use the mouse to place markers and choose peaks after activating an editing mode. In Tab 2, click and lasso modifiers apply in their respective selection modes; an unmodified lasso replaces the selection. Activate the relevant tab, plot, or dialog before pressing a shortcut; a focused text field, spin box, or other child widget may consume the key instead. Tab 0 shortcuts are disabled during a plotting detection run. In Tab 4, `Esc` cancels only peak deletion or Bi-Gaussian peak addition; it does not cancel ordinary marker placement.

*Reference version:* Current TraceTamer Gitversion source, checked on 3 December 2026.

### PyQtGraph mouse interaction

These controls apply to the plots in Tabs 0, 1, 2, and 4, and to the denoising and peak-analysis previews. The Tab 3 event grid uses Matplotlib and has different mouse controls. In Tab 2, choose *Navigation* mode before panning, zooming, or opening the plot menu. In Tab 4, finish active marker or peak edits before navigating the view. Movable items can take priority over background mouse gestures.

#### Mouse gestures and view controls in PyQtGraph plots

| Group | Action or menu option | Effect |
| --- | --- | --- |
| Mouse gestures | Scroll over the plot | Zoom in or out around the cursor. |
| Mouse gestures | Scroll over the bottom or top axis | Zoom the horizontal axis only. |
| Mouse gestures | Scroll over the left or right axis | Zoom the vertical axis only. |
| Mouse gestures | Left-drag on the plot background | Pan in the default *3 button* mouse mode. |
| Mouse gestures | Middle-drag (press the wheel) | Pan in *3 button* mode, including when other items intercept left-dragging. |
| Mouse gestures | Right-drag on the plot | Scale the horizontal and vertical ranges by moving horizontally and vertically. |
| Mouse gestures | Drag over an axis | Pan with left/middle drag, or scale with right drag, along that axis only. |
| Mouse gestures | Left- or middle-drag in *1 button* mode | Draw a rectangle and release to zoom into that region. |
| Mouse gestures | Right-click on the background | Open the view menu, *Plot Options*, and *Export…*. |
| Mouse gestures | Click the small *A* button | Restore automatic scaling; the button appears when hovering over a plot with automatic scaling disabled. |
| Right-click: view and axis options | *View All* | Fit all plotted items in the view once. |
| Right-click: view and axis options | *X axis / Y axis: Manual* | Enter explicit minimum and maximum values for that axis. |
| Right-click: view and axis options | *X axis / Y axis: Auto* | Keep rescaling that axis as plotted data change. The percentage sets the fraction of data used where supported. |
| Right-click: view and axis options | *Mouse Enabled* | Enable or disable mouse zoom and pan for that axis. Disable one axis to keep its range fixed while adjusting the other. |
| Right-click: view and axis options | *Invert Axis* | Reverse the direction in which that axis increases. |
| Right-click: view and axis options | *Visible Data Only* | During automatic scaling, use data within the other axis's visible range, where supported by the plotted item. |
| Right-click: view and axis options | *Auto Pan Only* | During automatic scaling, move the view while retaining its span. |
| Right-click: view and axis options | *Link Axis* | Synchronise the range with another named plot if one is available in the list. |
| Right-click: view and axis options | *Mouse Mode: 3 button / 1 button* | Choose left-drag panning or rectangular zoom. Tab 4 also provides Pan and Zoom toolbar controls. |

Axis scrolling zooms. Manual zoom/pan usually disables automatic scaling; restore it with *Auto* or *A*. Menus depend on the clicked item and mode; *Link Axis* may be empty.

### PyQtGraph plot options and export

Right-click on empty plot background and open *Plot Options* for the following controls. These options act on supported plotted curves; some have no effect on standalone scatter points, histogram bars, or annotation items.

#### Plot Options submenus and export controls

| Group | Menu option | Effect |
| --- | --- | --- |
| Plot Options: transforms | *Log X / Log Y* | Display the selected coordinate on a base-10 logarithmic scale; non-positive values cannot be shown on that scale. |
| Plot Options: transforms | *Subtract Mean* | Subtract each curve's mean from its displayed values. |
| Plot Options: transforms | *Power Spectrum (FFT)* | Switch the plotted curve to a frequency-domain spectrum. |
| Plot Options: transforms | *dy/dx* | Display the derivative of the curve. |
| Plot Options: transforms | *Y vs. Y'* | Display the derivative against the signal value (a phase plot). |
| Plot Options: rendering and multiple curves | *Downsample* | Reduce the samples drawn using a fixed factor or *Auto*. Choose *Subsample*, *Mean*, or *Peak*; Peak preserves a min/max envelope. |
| Plot Options: rendering and multiple curves | *Downsample: Clip to View* | Draw only the curve data needed for the visible horizontal range. |
| Plot Options: rendering and multiple curves | *Downsample: Max Traces* | Limit the number of displayed curves. *Forget hidden traces* removes older curves from the plot instead of retaining them hidden. |
| Plot Options: rendering and multiple curves | *Average* | Add average curves for compatible displayed curves. Grouping parameters appear if the curves supply them. |
| Plot Options: rendering and multiple curves | *Alpha* | Adjust curve opacity. An *Auto* option is also present; the manual slider gives explicit control. |
| Plot Options: rendering and multiple curves | *Grid* | Show horizontal/vertical grid lines using *Show X Grid / Show Y Grid*, and adjust their opacity. |
| Plot Options: rendering and multiple curves | *Points* | Enable or disable point symbols on curves. *Auto* retains each curve's own symbol setting. |
| Right-click: Export… | Select the export item | Choose an individual plot or the whole scene, then choose a format and adjust its options. |
| Right-click: Export… | *Image File* | Save a raster image (for example PNG); set image dimensions, background, and antialiasing. Supported formats depend on Qt. |
| Right-click: Export… | *Scalable Vector Graphics (SVG)* | Save a vector graphic; adjust dimensions, background, and stroke scaling. |
| Right-click: Export… | *CSV of original plot data* | Export curve coordinates from the selected plot as CSV or TSV; choose separator, precision, and column layout. |
| Right-click: Export… | *HDF5 Export: plot (x,y)* | Export plotted curve coordinates to a separate plot-data file. This is distinct from a TraceTamer analysis file. |
| Right-click: Export… | *Matplotlib Window* | Replot supported curves in a separate Matplotlib window; not all graphical features are reproduced. |

Plot-menu transforms, downsampling, and averaging are display tools; they do not rerun TraceTamer event detection, denoising, or peak analysis. Keep the original time/current coordinates when selecting or editing event and peak positions. Plot-data export contains the plotted curves rather than the full analysis session; use a separate output file for HDF5 plot export.

Sources: PyQtGraph 0.14.0 documentation on [mouse interaction](https://pyqtgraph.readthedocs.io/en/pyqtgraph-0.14.0/user_guide/mouse_interaction.html), [view controls](https://pyqtgraph.readthedocs.io/en/pyqtgraph-0.14.0/api_reference/graphicsItems/viewbox.html), [plot options](https://pyqtgraph.readthedocs.io/en/pyqtgraph-0.14.0/api_reference/graphicsItems/plotitem.html), and [exporting](https://pyqtgraph.readthedocs.io/en/pyqtgraph-0.14.0/user_guide/exporting.html).


## Troubleshooting

### *The interface is too large or too small.*
Normally, the program scales to the system's DPI settings and should appear roughly like this in Tab 0:
![Normal size preview of Tab 0](https://github.com/user-attachments/assets/afcf7c4b-7a01-4a1f-9f4f-4bceaace1119)
In some cases, i.e. when the Windows App scaling is set too high or on low resolution screens, the buttons and text may appear too large and the plots as a result too small. If this can not be resolved via the dragging sliders in between the panels, you can adjust the scale factor. To alleviate this issue, you can set a Qt scale factor before starting the program, as described below for different operating systems (the default factor is 1.0):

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
launch `.bat` file, which will persist even over updates.

### *Tab switching is slow.*
Opening an HDF5 analysis or completing preprocessing creates one working copy beside the analysis file. Tab changes update tables in that working copy without repeatedly copying the whole file. *Save HDF5* updates the original analysis while you continue working; its progress bar closes when saving finishes. Choose Save when closing to publish the changes, or No to discard changes since the last explicit save. *Save HDF as* publishes a snapshot while you continue working. If replacement is unsafe or fails, TraceTamer offers a separate output file and retains the working file if you cancel. Table writing, loading and plotting can still take time for large analyses.

### *The interface is not responding.*
Check that the program is not waiting for a file dialog or other modal window to be closed. If it is, close the window and the interface should respond again.

Sometimes the loading of some hard drives can be slow, especially if they are network drives. In this case, it is advised to be patient, usually this will resolve itself after some seconds. Similarly, some computational operations can be quite expensive depending on the the parameters used. While the program is busy, it is recommended to not start any other operations, as this can lead to a crash. After an abnormal exit, the published analysis remains at its last explicit save. A remaining `.working.h5` file may contain newer session data; retain it and open a copy for inspection, then use *Save HDF as* to save recovered work separately.

### *Known issue: export in pre-processing/peaks/denoising dialogs fails*
There is a bug (known in PyQt6 community) that fails the export for some cases. If users would like to export a single trace via PyQt, it is recommended to do so via Tab 4. 

*Imported event durations or currents look wrong.* Check the sampling rate
in kHz and the input current units in nA. A NumPy import does not read a time
column or infer these units.

*An event is missing from a dimensionality-reduction result.* Check if the event is in category 11 and 12. Events without usable processed traces are omitted from embeddings and automatic clustering. However, their raw traces remain
available for review in Tab 3 and Tab 4.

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

When using generative AI, use [AGENTS.md](AGENTS.md) for the project structure and development rules,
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
