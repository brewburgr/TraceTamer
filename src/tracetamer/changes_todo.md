# TraceTamer repair plan for review

Prepared: 28 November 2026. Source snapshot: checkout HEAD `c2be708`, including the currently saved working files. Implementation authorized on 30 November 2026; the sections below record the agreed scope and repair details. Existing edits in `main.py` are outside this plan.

Source paths below are relative to this document's directory, `src/tracetamer`. Function names are the primary anchors; line numbers describe this snapshot and will move during implementation. Test paths are relative to the repository root.

## Checklist and scope

| ID | Requested repair | Assessment | Main locations |
| --- | --- | --- | --- |
| 1 | Reduce the peak-table warning | Straightforward condition and message change | `peaks.py:1658`, `LoadPeaksDialog.run()` |
| 2 | Check/fix ABF event timestamps | Use the existing internal TDMS timestamp path | `extractor_utils/abf_reader.py`, `extractor_utils/traces.py`, `tab0_pyqtgraph.py` |
| 3 | Make the orange Tab 0 marker 30% smaller | Straightforward visual change | `tab0_pyqtgraph.py:2296`, `draw_event_overlays()` |
| 4 | Arrow navigation in Tabs 3/4 and suitable dialogs | Keep existing handlers; mirror preprocessing in peak preview | Tabs 3/4, `peaks.py`, `denoise.py`, `tab1_pyqtgraph.py` |
| 5 | Delete means category 10 in Tab 3; implement in Tab 4 | Tab 3 is a small fix; Tab 4 needs safe category/navigation handling | `tab3_pyqtgraph.py:616`, `tab4_singletrace.py:1717` |
| 6 | `i` = indices; `n` = selected count in Tabs 2/3 | Straightforward consistency change | `tab2_pyqtgraph.py:1866`, `tab3_pyqtgraph.py:616` |
| 7 | Q/E getting stuck in the peaks dialog | Reported symptom; exact trigger not yet reproduced | `peaks.py:657`, `PeakAnalysisDialog.eventFilter()` |
| 8 | Save embedding directly in Tab 2 | Reuse existing representation, but make disk persistence explicit | `tab2_pyqtgraph.py:2982`, `main.py:836` |
| 9 | Make Tab 4 peak editing/saving reliable | Several concrete risks; needs commit/save-path repair | `tab4_singletrace.py`, `main.py`, `hdf_saving.py` |
| 10 | Save measurement date/time with HDF5 | One optional Measurement_start_date string | Tab 0 handover, Tab 1 settings persistence, `main.py` |
| 11 | Tab 3 previous-page crash | Placeholder/axes mismatch confirmed with a minimal reproducer | `tab3_pyqtgraph.py:1183`, `create_subplots()` |

The implementation boxes below record completed code changes; validation limits are recorded at the end. The duplicated word “unchecked” in the supplied list was treated as checklist formatting, not an additional task. The earlier discussion about interface scaling/settings is not an additional implementation item here.

## 1. Show the peak-table warning only when nothing usable loads

- [x] Implement the condition and calmer message.

**Current problem.** `LoadPeaksDialog.run()` independently reads entries into `_loaded_frames`, but displays a warning whenever `failures` is nonempty, even if one or more peak analyses loaded successfully. This produces the supplied screenshot. `tests/test_peak_loading_resilience.py` currently expects that warning for every valid-table count, so its expected behaviour must change too.

**Suggested change.** Show a popup only when `failures` is nonempty **and** `_loaded_frames` is empty. Use an Information message box with title `Peak data unavailable` and text:

> There are entries in peakdata, but they could not be loaded.

Use the singular “There is an entry in peakdata, but it could not be loaded.” when appropriate. Keep exception names and per-entry details in diagnostic logging or optional expanded details, rather than the main message. When another table loads, continue normally without a failure popup. Preserve the existing no-entry behaviour when the user explicitly presses Load Peaks; that is a different condition from unreadable entries. Do not repair or delete HDF nodes as part of this presentation change.

**Acceptance.** Mixed valid/unreadable entries produce no failure popup and offer all readable analyses. All unreadable entries produce one calm message and leave the active analysis and file unchanged. No entries produce the existing explicit-load response. Update the existing resilience test, including its file-content preservation check.

## 2. ABF event timestamping

- [x] Supply ABF recording/sweep offsets to the existing internal event timestamp logic.

**Confirmed problem.** ABF traces already carry seconds per sample, but were created without `experiment_time_offset`. The existing `EventManager.experiment_time_bounds()` consequently returned `None`.

**Agreed change (30 November).** Use the same internal timestamp calculation and Tab 0 -> Tab 1 handover as ordinary TDMS recordings. Read ABF recording start/sweep offsets, retain gaps, and supply the missing trace offsets. Event time remains `trace_offset + raw_event_index * seconds_per_sample`. Keep raw/downsampled exports in physical seconds and missing timing unknown. Use a common earliest valid recording start for ABF files, and refresh cached event offsets when the selection is rebuilt.

Do not add ABF equivalents of external Event statistics files, Jamie timestamps, or new timestamp import modes. The relative event timestamps are separate from the measurement-date string in item 10.

**Validation.** Check metadata-only loading, sweep/file gaps, internal handover, and timestamp persistence using the existing timing tests and focused arithmetic coverage. Actual acquisition-file interpretation remains limited by the ABF examples available locally.

## 3. Reduce the orange Tab 0 marker by 30%

- [x] Scale the orange current-event arrow's dimensions to 70%.

**Suggested change.** In `draw_event_overlays()`, multiply all four arrow dimensions by `0.7`: `headLen` 32 -> 22.4, `headWidth` 22 -> 15.4, `tailLen` 16 -> 11.2, `tailWidth` 5 -> 3.5. A named scale constant will make the intent clear. `position_current_event_arrow()` already reads the arrow's actual dimensions, so retain that calculation and the separate 10-pixel clearance. Leave the shaded event span and orange colour unchanged.

**Acceptance.** Visually inspect the arrow at normal and 150% Windows scaling, after zoom/pan and event changes. It should remain visible, point to the same event midpoint, and remain inside the plot. No new test is needed just to repeat these constants.

## 4. Add arrow keys where appropriate, with existing handlers

- [x] Keep the change local and straightforward.

**What exists.** Tabs 3/4 and the denoising dialog already have Q/Left and E/Right navigation. The preprocessing dialog has working Q/E handling through `keyPressEvent()`. The peak dialog instead captures keys through a filter installed on itself and all its children.

**Agreed change (30 November).** A navigation-key helper would have been a shared function for interpreting Q/E and arrows; it is not needed here and will not be introduced. Keep existing working handlers. Add Left/Right aliases to the preprocessing and peak dialogs, and handle the peak dialog's keys in the same simple `keyPressEvent()` style as preprocessing (item 7). Preserve editors' native key handling and existing Space trial behaviour at dialog level.

Leave Tabs 0 and 2 unchanged: their arrows already have separate functions. Do not add global shortcuts, new event-routing infrastructure, auto-repeat policies, or additional tests for items 4/7.

## 5. Delete shortcut: category 10, including Tab 4

- [x] Correct Tab 3's category code.
- [x] Add safe Delete handling to Tab 4.

**Confirmed Tab 3 defect.** `ClassVisualizer.on_key_press()` documents category 10 but sets `cat_code = 11` for Delete. Category 11 is Filtered; it is not the manual Deleted category. Change that assignment to 10 and retain the existing category-creation and selected-event assignment path. Do not renumber categories 11/12 or migrate old assignments automatically.

**Tab 4 proposal.** Add Delete -> category 10 for the current event. Extract the existing digit-assignment logic into a method such as `assign_current_event_category(cat_code)` and use it for both digits and Delete. Ensure category 10 is created as `Deleted` if absent; keep `D` as the separate peak-removal control.

Before reassigning an event or rebuilding its category list, commit/resolve pending peak edits using the same guarded transition as item 9. Current digit handling can change `trace_idx` and call `re_init()` without this step, which risks losing edits. Copy `parent.selected` when building `trace_indices` instead of aliasing and mutating it via `.pop()`.

**Proposed navigation behaviour.** Retain the current event in All events / Currently selected views. In a category-filtered view, move to the next remaining event after reassignment. If the category becomes empty, switch to All events without indexing an empty list. Refresh counts and category controls. Delete inside a text editor must still delete text.

**Acceptance.** Check category 10 creation and assignment in both tabs, multiple selected events in Tab 3, last-event/empty-category behaviour in Tab 4, and save/reopen. Check that peak edits survive reassignment and that selection lists are not unintentionally changed. Extend category/trace-view tests; use item 9's save tests for persistence.

## 6. Standardize selected-event information shortcuts

- [x] Use `i` for selected indices and `n` for the selected count in Tabs 2/3.

**Current state.** Tab 3 already implements the requested `i` and `n` actions, although its handler docstring still describes older P/L bindings. In Tab 2, P prints indices and there is no matching N count branch. P/L in Tab 3 currently perform peak detection/loading, so preserve those functions.

**Suggested change.** Replace Tab 2's P information branch with I and add N, using the same output labels as Tab 3. Update handler documentation and keyboard-help text. Apply the editor/focus rules from item 4.

**Acceptance.** Empty and nonempty selections print the correct IDs/count in both tabs; the keys do not modify selection, categories, peaks, or typed text. Preserve Tab 3's P/L peak actions. A small focused key-event/output check is sufficient.

## 7. Make peak-dialog Q/E work like the preprocessing dialog

- [x] Replace the peak dialog's blanket child event filter with ordinary dialog key handling.

**Problem.** The peak dialog installs its Q/E/Space event filter on itself and every child, unlike the working preprocessing dialog. That can intercept keys intended for an editor. The exact historical stuck-key sequence has not been reproduced.

**Agreed change (30 November).** Remove those filter installations and the filter handler. Add `keyPressEvent()` like preprocessing: Q/Left calls `previous_preview_trace()`, E/Right calls `next_preview_trace()`, Space calls the existing trial action, and other keys go to the superclass. Keep the existing preview methods. No shared navigation helper, repeat/re-entry machinery, or additional tests are requested for this change.

## 8. Add “Save embedding” directly in Tab 2

- [x] Add the button and a shared save operation.

**Current problem.** `prompt_keep_embedding()` offers to retain an embedding when replacing it or leaving the tab. It adds named dimension columns to `metadata_df` and deletes `embedding_result`; disk persistence is separate, through the later `parent.save_hdf()` call. Connecting a new button to the existing prompt alone would not guarantee an immediate HDF save.

**Suggested change.** Add `Save embedding` next to the Run button in the embedding controls. Enable it only for a finished, unsaved result and when no embedding calculation is running. The click should request the name directly, without first asking whether to keep it.

Extract the shared operation into a helper such as `save_current_embedding(name, persist=True)`. Keep the established `<name> dim1`, `<name> dim2`, ... columns, excluded-event NaNs, and all supported embedding methods. Validate the name, result shape and row alignment; ask before replacing an existing set of dimension columns. Prepare candidate metadata and labels, call `parent.save_hdf()` for immediate persistence, and only then clear the unsaved result and update the button state. If naming is cancelled or persistence fails, retain the unsaved embedding and allow retry; restore candidate metadata/axis changes after a failed save.

Refactor `prompt_keep_embedding()` to reuse the same column-building/save logic, preserving the existing replace/exit choices rather than creating two incompatible save paths. Avoid a second copy of the embedding in a new HDF schema or an unrelated CSV-export feature.

**Acceptance.** Compute a small deterministic result, click Save, stay on Tab 2, and read/reopen the HDF to confirm named columns and NaN row alignment. Test cancelling the name, duplicate names, save failure followed by retry, and computing another embedding. Verify saving once prevents the exit prompt for that result. Extend `tests/test_visualization.py` and relevant atomic-save checks in `tests/test_saving_failures.py`; expensive algorithms need not be rerun just to test persistence.

## 9. Reliable Tab 4 peak commits and persistence

- [x] Consolidate pending-edit commits and exercise every save/transition path.

**Interpretation.** Treat “assigning peaks” as manual add/delete/move/refit and their saved peak tables. Event category assignment is item 5. The exact intermittent user sequence is unknown; the following are concrete code risks, not a claim that every one caused the report.

**Findings.**

- `on_prev_trace()` / `on_next_trace()` call `check_update()`, but `on_combo_change()` and `on_trace_source_changed()` reload the event without that guard. Digit-based category reassignment can call `re_init()` too. `_sync_with_parent()` then reloads metadata from disk, which can overwrite unsaved session changes.
- The main Save HDF / Save As path calls `save_hdf()` without committing pending Tab 4 markers or including peaks. Tab exit, manual Update DF, and application close use different preparation paths. Reset also uses the generic save path.
- `load_data()` builds marker pairs from actual peak rows, but `update_df()` looks existing peaks up with a counter assumed to be `peak_id`. A skipped invalid pair or noncontiguous IDs can mismatch a pair and its saved peak. A lookup failure currently skips a peak and may later replace the event's rows with only the surviving ones.
- The early `has_bigaussian` check in `update_df()` filters by event ID but not Dataset, unlike later fit operations. A Bi-Gaussian result for a different source can select the wrong branch.
- `update_df()` only processes ordinary peaks inside `if len(self.data_list) > 2`. Clearing all peaks needs an explicit empty replacement rather than leaving old rows. Empty HDF table persistence also needs a defined representation; a zero-row table write must not leave an old node or lead to `get_storer()` on a missing node.

**Suggested implementation.**

1. Introduce one pending-edit preparation operation, returning success/cancel/failure. Use it before event, source, category and tab changes, and before explicit Save, Save As, Reset and close. Guard incomplete ordinary dragging as well as add/delete and Bi-Gaussian editing. Restore the previous combo value when a transition is declined. Keep explicit Reset positions as a deliberate discard/reload action.
2. Give each marker pair a stable source peak identity when `load_data()` creates it, including the `(trace_id, Dataset, peak_id)` association. Resolve existing rows by that identity; added pairs get new identity on commit. Renumber sequential peak IDs only after the candidate event result is valid. Validate finite integer bounds and a nonempty sample slice before measurements. A failed lookup or invalid range must abort the commit without deleting valid saved rows.
3. Build candidate metadata, peak rows, companion fit rows and analysis attributes before publishing changes. Scope every ordinary/Bi-Gaussian operation to the current event **and** source. A source switch commits under the old source before changing `trace_source`. Treat zero remaining peaks as an intentional empty replacement. For a completely empty analysis, explicitly replace an existing table with a normalized empty fixed-format DataFrame (or another reader-compatible empty representation proven by round-trip testing); preserve analysis attributes and remove obsolete companion fit data. Do not add fake scientific peaks to avoid an empty-table case.
4. Keep preview commits separate from disk saves. Event/source/category transitions use the existing update choice before reloading; session metadata is copied from the active session rather than reread from an older HDF. Declined preview edits are left out of the session commit. Use the existing update/save boundaries without introducing a separate dirty-state framework.
5. Reuse `staged_hdf_save()` to persist metadata, peak table, fit table and fit attributes together. Existing atomic saves are useful and should remain. Coordinate the explicit Save/Save As/close/exit paths through a shared preparation step without recursively calling `save_hdf()` from itself. Preserve auto-update-off choices, and ensure a declined/cancelled/failed commit stops the dependent transition. On disk failure, keep dirty session edits available for retry and leave the existing file unchanged. Only report success after persistence succeeds.

**Acceptance.** Round-trip add, drag, delete one, delete all, and Bi-Gaussian refit in raw and denoised sources. Include noncontiguous peak IDs, skipped/invalid bounds, another source's Bi-Gaussian rows, and repeated edits of the same event. Exercise Q/E/arrows, event/category/source dropdowns, digit/Delete reassignment, Update DF, Save, Save As, Reset, tab exit and application close. Check auto-update on/off and cancellation. Inject a persistence failure to verify original-file preservation and successful retry. Extend `tests/test_peaks.py`, `tests/test_trace_views.py`, and `tests/test_saving_failures.py`; add a dedicated Tab 4 editing regression module if this keeps scenarios clearer.

## 10. Save Measurement_start_date as one date/time string

- [x] Hand one optional string to Tab 1 and save it as `Measurement_start_date`.

**Agreed change (30 November).** At Tab 0 handover, read the earlier valid creation/modification time of the first selected physical input file and format it as a single date-and-time string. For ABF sweep labels, use the underlying `.abf` file. Remember the first physical source when files are initially chosen, without changing the sorted display/detection order; reset it when the selection is cleared.

Use `st_birthtime` where available and `st_mtime`; fall back to modification time if creation time is unavailable. Missing/unreadable dates yield `None` and do not block handover. The string includes the local timezone offset.

Pass the string to `on_traces_loaded(measurement_start_date=...)` and retain it on Tab 1 as `Measurement_start_date`. If present when the HDF is created/written, save that exact string in `/program_attributes/Measurement_start_date`. Restore it when importing an HDF and clear it for a newly loaded dataset. Keep `CreationDate` and event `Timestamps` separate. No provenance record, extra date attributes, or new data structure is needed.

**Validation.** Check the earlier timestamp selection, HDF save/reload, and clearing for a subsequent dataset. Existing files without the new attribute remain readable.

Reference: [Python file timestamps](https://docs.python.org/3.14/library/os.html#os.stat_result.st_birthtime).

## 11. Tab 3 previous-page crash: integer placeholder instead of Axes

- [x] Make subplot reuse safe when a page needs a previously unused cell.

**Confirmed cause.** `clear_axes()` initializes `axcontainer` with `np.zeros(..., dtype=object)`. `create_subplots()` creates Axes only for occupied cells. A sparse initial page therefore leaves integer zeros. `prev_page()` requests `replot_only=True`; if that page needs an unused cell, the reuse branch calls `.clear()` on its integer placeholder. A read-only invocation of the current `create_subplots()` with one occupied slot and a zero-filled 2x2 container reproduced the exact `AttributeError: 'int' object has no attribute 'clear'`. This verifies the failure mechanism; it does not establish the precise historical sequence in the older checkout named in the traceback.

**Suggested change.** Use `np.full((ns, ns), None, dtype=object)` for empty cells. Before reuse, check that the container has the required shape and that a cell contains a live `Axes` belonging to the current figure. Clear/show valid axes; otherwise call `create_single_subplot(nx, ny)` and store its result. Apply this even for `replot_only=True`. Hide unused existing axes on sparse pages. If grid dimensions change, rebuild the container safely, removing only genuine axes.

Also clamp the page/offset after filtering or category changes so a nonempty category cannot leave an empty out-of-range slice. This avoids subsequent empty-array limit failures in the same navigation path. Preserve event-ID selection highlighting and existing source loading.

**Acceptance.** Start on a sparse page, navigate back to a fuller page, jump to Last first, then Previous, and repeat after category/source changes and grid-size changes. Include fewer than one page of events, an empty category, and events absent from a trace bundle. Verify no AttributeError, correct event IDs, no stale plots, and no accumulation of extra Axes. Extend `tests/test_trace_views.py`; its existing Last-page test checks arithmetic/callbacks but does not draw/reuse the grid.

## Implementation grouping

1. Items 1, 3 and 6: narrow UI changes.
2. Item 11: confirmed pagination crash.
3. Items 4 and 7 together: simple dialog key handling matching preprocessing.
4. Item 9 and the Tab 4 portion of item 5 together; the Tab 3 Delete correction can be independent.
5. Item 8: explicit embedding persistence, retaining the staged-save infrastructure.
6. Items 2 and 10: separate relative event timing from absolute measurement-date provenance.

## Agreed scope and validation status

Implemented choices are: an Information popup only when all peak loads fail; 70% linear arrow dimensions; Left/Right navigation only in browsing contexts; Delete reassigning the current Tab 4 event; named embedding columns saved immediately to HDF; earliest valid ABF header recording start as the ABF timing origin; and a single `Measurement_start_date` string from the first physical file.

Implemented on 30 November 2026 with the agreed simplifications in items 2, 4/7 and 10. The focused persistence/timing/peak/page checks passed: **111 tests**. The final marker refresh, legacy compatibility and save-failure checks passed: **66 tests**. The final full suite passed: **562 passed, 1 skipped, 88 warnings** in 171.17 seconds. The skip is a macOS-only pthread check; warnings include existing pandas deprecations. Tests ran with Qt offscreen. Windows sandbox temp-directory permissions required running pytest outside the restricted sandbox; this was resolved before the reported validation runs. No new navigation-key tests or helper infrastructure were added for items 4/7. The original stuck-Q/E sequence on the other installation has not been reproduced; the peak dialog now follows the requested preprocessing-dialog approach. No manual GUI acceptance pass or validation against a new acquisition ABF has been performed.


### Implementation notes

- Peak edits now use the saved peak identity rather than a positional counter. A successful commit refreshes marker identities and redraws the preview, so repeated edits and saves remain consistent; invalid commits retain the previous session data.
- Tab 4 source/category changes use the existing update choice before reloading. Save/Save As, Reset, Update DF, close and automatic tab exit prepare peak state before the existing staged HDF save. An empty peak analysis is stored as an empty fixed-format DataFrame with its attributes, and remains loadable.
- Session updates remain local until a save, while `_sync_with_parent()` uses session metadata rather than rereading older disk metadata. The implementation uses the existing update/save boundaries rather than introducing a separate dirty-state framework.
- Embedding saves write the existing named metadata columns immediately. A failed save restores candidate metadata and retains the unsaved result; cancellation leaves it available as well.
- `Measurement_start_date` is the single optional string handed to Tab 1. No measurement-date provenance structure or extra HDF date fields were added.

Final reports: `.pytest_cache/repair-final-results.xml` (full suite) and `.pytest_cache/repair-refresh-results.xml` (final marker-refresh/compatibility/save checks). Temporary test directories created for this work have been removed.
