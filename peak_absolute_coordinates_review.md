# Absolute peak coordinates: review and implementation map

Implementation update: new ordinary peak tables contain only `_abs` coordinate
columns. Loaded legacy tables retain their existing relative columns alongside
the added absolute values. Editing, recalculation, merging and saving preserve
this distinction; bi-Gaussian naming is unchanged.

Ordinary `_abs` coordinates are now used throughout the
view/edit/recalculation paths. Only missing absolute values are filled from
available relative values. Bi-Gaussian fields keep their original names and use
full-event sample zero, including the baseline intercept. The original review
below records the preimplementation state; its proposal to suffix bi-Gaussian
positions and to retain relative fields in new ordinary tables were superseded
by the user's explicit naming and schema choices. Current behavior
is documented in `README.md` and `AGENTS.md`, with regression coverage in
`tests/test_absolute_peak_coordinates.py`.

Absolute-only schema verification on 1 December 2026: the complete suite passed
with **679 passed, 1 platform-specific skip, 249 warnings**. Coverage includes
new-table creation, empty analyses, both merge policies, legacy-column retention,
editing/recalculation and HDF save/reload. Logs and JUnit results are under
`.pytest_cache/absolute-only-full.*`.

Earlier coordinate-migration verification on 1 December 2026: the complete suite passed with
**671 passed, 1 platform-specific skip, 209 warnings** using verified CPython
3.14.10 and imports from this checkout. The checked-in HDF fixtures remained
unchanged under the suite's hash guard. Rendered Tab 3 overlays and Tab 4
labels/handles were also inspected on a synthetic mixed analysis with nonzero
`cut_start` and a sloped baseline. Test logs and JUnit results are under
`.pytest_cache/absolute-peaks-verified.*`; rendered checks are
`.pytest_cache/absolute-tab3.png` and `.pytest_cache/absolute-tab4-font.png`.

Reviewed against the saved source on 1 December 2026, including the uncommitted
`LoadPeaksDialog.check_for_and_add_new_columns` addition. This is a review and
implementation plan; no production code or tests were changed.

## Main findings

The proposed convention is workable. Ordinary peaks need an additive migration
that retains their relative columns. New bi-Gaussian results can stay in the
full-trace coordinates that the numerical fitter already returns.

Changing plotting alone is insufficient: detection, editing, recalculation,
merging, labels, HDF serialization and reloads must agree on the convention.
Otherwise a plot can look correct initially and move or revert after an edit or
reload.

The most consequential additional points are:

1. Distinguish a change of **storage coordinates** from a change of **detection
   window**. Ordinary detection currently analyses `full_trace[cut_start:]`.
   Analysing the complete trace instead could find different peaks.
2. Make absolute coordinates authoritative and keep relative compatibility
   columns synchronized after edits. Keeping both sets without a policy allows
   them to disagree.
3. Handle ordinary and fitted rows separately, even within the same DataFrame.
   Existing merge paths can combine them. Gaussian fallback rows are fitted rows.
4. New absolute positions need the existing integer/missing-value HDF handling;
   fractional SciPy boundaries and fitted centres must retain their precision.
5. Bi-Gaussian `fit_center`, companion-table core limits and baseline intercept
   must all refer to the same origin. Removing only the plotted offset is wrong.
6. “No backward compatibility for bi-Gaussian” still needs an explicit handling
   rule for old fits, so they cannot silently load as new absolute fits.

## Coordinate contract to implement

Here, **absolute** means a zero-based sample coordinate in the full stored event
`trace_i`, before peak-analysis cropping. It does not mean a sample index in the
original recording, elapsed time, or the numerical absolute value of a number.
Use the full raw/named-denoised event grid; stretched processed rows use a
different grid and are not interchangeable.

### Ordinary peaks

For a valid legacy origin `c`, derived using the existing `trace_cut_start`
resolution rules:

```text
peak_position_abs = peak_position + c
l_index_abs       = left_index + c
r_index_abs       = right_index + c
```

- Retain the old columns and their relative meaning. Loading should preserve
  valid old values, apart from the already verified legacy repair described below.
- Use the absolute columns for viewers, annotations, sorting within events,
  slicing and numerical updates. Apply the migration once, before use.
- Recommended transition policy: write both column sets for new ordinary peaks
  too. This keeps one ordinary schema for detection, loading, merging and editing.
  The user specifically required both for old frames; whether future new frames
  eventually omit relative columns remains a separate choice.
- On an ordinary edit, update absolute values and derive the relative aliases
  through a shared helper using the preserved origin. Keeping the conversion in
  `peaks.py` removes offset arithmetic from Tabs 3 and 4, but does not eliminate
  the need for the origin while relative aliases remain supported.
- Moving event `start` or `stop` must not move existing absolute peaks. Do not
  replace a valid historical `cut_start` with the newly edited event start.
- Existing absolute values must never have an origin added again. Fill missing
  ordinary cells only when their relative value and origin are usable. Treat
  contradictory pairs as a diagnostic/validation case, not a reason to silently
  overwrite saved absolute data.

### New bi-Gaussian peaks

- Create `peak_position_abs` directly at production. Store `fit_center`,
  `core_start` and `core_end` in full-event sample coordinates.
- Keep `fit_center` fractional. The detected sample position and the fitted
  centre are different quantities; do not substitute one for the other. Existing
  manual apex dragging deliberately rounds the dragged centre for the discrete
  position and should retain that behavior.
- Keep widths, sigmas, distance, prominence, amplitude and integral unchanged
  under an origin translation. A width is a difference, not a position.
- Leave left/right peak boundaries absent/NaN for fitted rows as they are today;
  continue deriving display bounds from centre, sigmas, noise and core limits.
  New ordinary absolute boundary columns need not acquire values on fitted rows.
- Do not run the ordinary legacy migration on fitted rows. If retaining an old
  `peak_position` column in the shared schema, explicitly document its new-fit
  meaning or leave it unused; do not let shared consumers assume it is relative.
- Persist a coordinate/schema marker on the analysis and validate it at load.
  A concrete proposal is `coordinate_system="full_event_samples"` plus a schema
  version. Keep the companion fit table under the same contract. Old unmarked
  fitted analyses should be identified as unsupported and require reanalysis;
  this does not require implementing an old-fit converter.

### Baseline and local fitting coordinates

For `x_abs = x_rel + c`, the same line is:

```text
y = m*x_rel + b_rel = m*x_abs + b_abs
b_abs = b_rel - m*c
```

The slope does not change. In new fits, `baseline_intercept` should be the
intercept at full-event sample zero, and every viewer should evaluate
`m*x_abs + b_abs`.

`fit_bigaussian_trace` already returns this convention: at `peaks.py:2123` it
stores full-event core bounds and subtracts the local core origin from the
intercept. Its `baseline_override` input also already expects a full-event
intercept (`peaks.py:1959`). Remove the later relative conversion and its inverse
operations in the UI. Do not remove the fitter's internal core-local coordinate
system: its seed mapping, optimization, reconstruction and intercept translation
are necessary and are independent of metadata `cut_start`.

## Review of `check_for_and_add_new_columns`

Location: `src/tracetamer/peaks.py:1737`.

The arithmetic is correct for ordinary rows with valid, correctly aligned
metadata. Selecting offsets by the repeated `trace_id` sequence and then using
`.values` preserves row order in the normal case where metadata indices are
unique. It also preserves fractional left/right boundaries.

It is not ready to be the shared migration as currently written:

| Finding | Required handling |
| --- | --- |
| No call site exists. | Route every saved-load path through shared normalization; also handle newly created rows. |
| The comment mentions bi-Gaussian detection, but there is no guard. | Use a row mask based on `bigaussian_status_mask`, including fallback and override statuses; validate analysis schema too. Do not use only `plot_slope`. |
| It checks column existence, not missing cells. | Outer concatenation can leave existing absolute columns NaN for old/new rows; fill eligible missing ordinary cells. |
| It returns immediately when all three columns exist. | Separately validate completeness, types and conflicting pairs. Existing columns can still contain unusable data. |
| It requires a literal `cut_start` column and accepts NaN offsets. | Reuse the established finite `cut_start`, then finite `start`, then zero resolution for genuine event rows. Keep missing event IDs distinct from missing origins. |
| One missing trace ID aborts the entire conversion. | Handle dummy ID `-1`, missing IDs and incomplete metadata per row; preserve readable valid rows. The checked-in legacy `peak_df_1` includes a dummy row. |
| Broad exception handling prints and returns without signalling incomplete state. | Return diagnostics or raise a specific actionable error at the load boundary; do not claim successful normalization if viewers will fail. Avoid partial parent-state mutation. |
| Source columns are assumed numeric and normalized. | Normalize IDs/statuses/missing masks first; reject invalid fractional IDs and non-finite positions appropriately. |
| It mutates the active parent frame. | Prefer a pure function returning a copy, allowing validation before replacing the active analysis. |
| It does not participate in integer/HDF normalization. | Add `peak_position_abs` to the discrete-position serialization contract; keep boundaries floating point. |
| It cannot recover stale absolute values after edits. | Update both representations at each producer/edit/recalculation path; a load-time helper cannot repair an unspecified conflict reliably. |

Recommended placement: a pure metadata-aware ordinary-coordinate helper in
`peaks.py`, called from `normalize_saved_peak_df` **after** the existing legacy
position repair, and from ordinary production/edit paths. Keep
`normalize_peak_df` responsible for schema, status and dtype normalization,
unless it gains an explicit optional metadata/origin argument. Its current
callers include HDF serialization and numerical fit output, so implicitly
requiring a GUI parent or metadata there would break existing uses.

`normalize_saved_peak_df` currently returns early when there is no
`modified_tab4` column, no repair candidate, or missing metadata. Restructure
those returns so ordinary absolute enrichment is not accidentally confined to
the legacy repair branch. Use a consistent metadata resolver: raw saved metadata
and `App.load_metadata_df()` do not currently perform identical fallback repairs.

## Problems and edge cases to account for

### Compatibility and origin recovery

- **Repair before deriving absolute positions.** Some old Added/Shifted rows
  saved `local_argmin - cut_start`, omitting their left boundary. The existing
  repair verifies the negative position against a raw segment and saved height
  before changing it. Preserve this conservative rule and derive the new
  position from the repaired result. Never apply `abs()` or assume every negative
  relative position is erroneous: peaks before the saved origin can be valid.
- **Unrecoverable origins.** A legacy file without an original `cut_start` can
  only use the existing `start`/zero fallback. If `start` was changed historically,
  the original origin may be unknowable; describe this limitation rather than
  guessing a new correction.
- **Idempotence and conflicting columns.** Load, normalize, save, reload and
  revisit must produce exactly one translation. Existing absolute columns are
  authoritative; partially missing cells can be completed, conflicts should be
  exposed. Define behavior when absolute values exist but relative aliases or
  their origin are missing.
- **Compatibility direction.** Reading older ordinary analyses in the new app
  is the main requirement. Retaining relative columns helps older software read
  new files, but does not guarantee safe round trips through an older editor:
  it can edit only the relative columns and leave the absolute columns stale.
  Document that limitation or add explicit conflict/provenance detection.
- **Multiple saved analyses.** Convert each analysis independently. Loading one
  must not rewrite all analyses, overwrite another analysis's origin/version,
  or discard its companion fits. Per-analysis HDF attributes are preferable to
  a single file-wide flag.
- **Mixed ordinary/fitted analyses.** Merging can produce different algorithms
  in one table and both raw/denoised sources. Process eligible rows, including
  ordinary rows in a mixed table. Preserve `Dataset` provenance and legacy
  `cut+filtered`/blank matching rules. Schema columns alone are not an algorithm
  discriminator; normalized ordinary rows can have unused fit columns.
- **Empty and baseline-only results.** An empty peak table can still have a
  non-empty fit table. Persist/validate the coordinate marker and fit convention
  even when no peak row exists. Dummy frames need no real trace lookup.

### Bounds, precision and scientific behavior

- **Fractional SciPy boundaries.** `left_ips` and `right_ips` are fractional.
  Translate them without rounding; cast only when indexing arrays. Keep the
  established rounding/truncation rule explicit, particularly for negative
  relative boundaries near zero.
- **Right endpoint semantics.** Ordinary plotting currently includes the right
  sample (`right + 1`), while ordinary recalculation/integration uses
  `trace[left:right]`. Tab 4 accepts `ri == len(trace)` during commit but clamps
  loaded peak handles to `len(trace)-1`. Event stop is explicitly exclusive;
  fitted `core_end` is currently inclusive. These are existing inconsistencies
  to specify and test, not silently change during an origin migration.
- **Invalid or missing coordinates.** Prevent `int(pd.NA)`, `int(NaN)`, infinity,
  empty/reversed slices and accidental negative NumPy indexing. Current viewers
  are not uniformly guarded. Distinguish invalid saved values from harmless
  display clipping; do not persist clipped values merely by viewing an event.
- **Invalidated recalculations.** Tab 3 currently clears position/height/integral
  for an empty segment but can leave `peak_position_updated` stale. Clear the new
  canonical position and any retained aliases together when no valid result exists.
- **Existing extra absolute-like column.** Tab 3 already writes
  `peak_position_updated` in absolute coordinates. Decide whether to preserve it
  as a synchronized deprecated alias. Do not automatically prefer it during
  migration: it may be stale after later Tab 4 edits or an invalid recalculation.
- **Detection-window preservation.** Keep ordinary local detection/custom-limit
  refinement and add the origin when publishing the result. Removing the crop
  would change the candidate peaks, ranking, endpoint behavior and integrals.
- **Sources and units.** Match both event ID and source; named denoised event
  arrays must share the event sample grid. Do not infer absolute positions from
  stretched arrays. Keep sample coordinates distinct from microseconds and
  preserve `us_per_sample` scaling for integrals at non-1-MHz rates.
- **Bi-Gaussian internal origin.** Leading NaNs, selected core modes, insets and
  explicit seeds introduce a separate local core origin. Removing metadata
  offsets must not remove these numerical translations. Test a nonzero core
  start and nonzero slope; zero-slope/zero-origin examples conceal errors.
- **Peak identity.** Sorting and renumbering must remain source/event scoped;
  markers must continue identifying the correct row after add/delete, sparse
  peak IDs and merges.

### Persistence and state

- **Integer persistence.** `PEAK_INTEGER_COLUMNS` currently excludes
  `peak_position_abs`; `prepare_peak_df_for_hdf` currently converts it to
  `float64`. Add it to integer normalization and missing-mask encoding/decoding.
  Preserve fractional centres/boundaries; do not add all new coordinates to the
  integer-ID validator indiscriminately.
- **Atomic migration state.** Normalize copies before changing an active frame.
  A failed conversion/save must preserve the selected analysis name, pending
  edits, metadata, fits and original HDF file. A read must not rewrite the file.
- **Shared GUI lifecycle.** Tab 4 may share a frame with Tab 3, copy it, or reload
  it from disk. Exercise initial load, repeated navigation, reset, source change,
  manual Update DF, category assignment, Save/Save As, tab exit and reopening.
- **Unsupported old fits.** Detect old fitted tables before treating their
  centres, cores and intercepts as absolute. Report that they require reanalysis,
  while retaining access to other readable analyses. Do not silently re-save an
  old fit with a new marker. Decide whether a mixed old-fit/ordinary analysis can
  expose its ordinary rows or is unavailable as a whole.
- **Merge behavior.** Normalize both inputs before merging and validate their
  coordinate versions. Existing duplicate handling is event-ID based, and
  analysis-wide fit/plot flags can be replaced by the latest run. Do not expand
  that behavior inadvertently; add tests covering mixed algorithms and sources.
- **External readers.** Saved tables are a public data surface. Document names,
  units, origin, endpoint rules and version in the repository so downstream
  notebooks do not continue adding `cut_start` to the new absolute columns.

## Source change map

Line numbers refer to the reviewed source, before any implementation. Rows marked
“verify” are lifecycle/support paths that may need no direct arithmetic edit.

### `src/tracetamer/peaks.py`

| Location | Change or verification |
| --- | --- |
| `PEAK_INTEGER_COLUMNS`, `normalize_integer_columns`, `store_integer_column` — lines 28–54 | Support integer `peak_position_abs` and nullable HDF round trips. |
| `bigaussian_status_mask` — line 96 | Reuse for ordinary migration exclusion; cover fallback and all manual override statuses. |
| `bigaussian_display_bounds` — line 113 | Verify full-event `fit_center` and full-event core bounds; retain derived boundaries. |
| `BIGAUSSIAN_FIT_COLUMNS`, `load_peak_fit_df`, `load_peak_attributes` — lines 131–189 | Define/load/validate fit coordinate version, including empty-peak analyses. Fit preparation selects a fixed column list, so a new version column would otherwise be discarded; analysis attributes avoid that issue. |
| `prepare_peak_df_for_hdf`, `prepare_peak_fit_df_for_hdf` — lines 192–239 | Preserve new positions, missing masks, fractional values, companion consistency and schema markers. |
| `PEAK_COLUMNS` — line 276 | Add or explicitly support the canonical absolute fields; account for shared ordinary/fitted and empty schemas. |
| `peak_dataset_mask`, `trace_cut_start` — lines 290–315 | Preserve source matching; keep origin resolution in the compatibility/ordinary-publication layer. Update the coordinate wording in the source-matching docstring. |
| `normalize_peak_df` — line 318 | Normalize the new fields without inventing origins or translating fitted rows; preserve copy semantics. |
| `normalize_saved_peak_df` — line 349 | Repair verified legacy positions first, then enrich ordinary rows regardless of repair-branch early returns; accept coordinate context/version. |
| `PeakAnalysisDialog.update_preview_trace` — lines 738–850 | Ordinary trial results need a clearly defined publication point into absolute coordinates; update shading accordingly. Bi-Gaussian preview is already full-event; stop requiring a metadata origin for that branch. |
| `bigaussian_args_for_trace` — line 1074 | Verify event limits remain full-event and independent of `cut_start`. |
| `make_bigaussian_coordinates_relative` — line 1083 | Remove its use for new fits; retire the helper after callers/tests move. |
| `run_analysis` — lines 1098–1239, especially 1171–1195 | Keep ordinary crop and publish both coordinate sets after custom refinement. Retain full-event bi-Gaussian outputs. Move/remove the common `cut_start >= len(trace)` guard for the fit branch, since it can wrongly skip a valid full-event fit. Normalize results before merge/save, including no peaks. |
| `build_peak_df`, `select_peaks` — lines 1274–1337 | Define local detector output versus stored canonical output; update schemas and position sorting at the appropriate stage. |
| `apply_custom_peak_limits`, `run_findpeaks` — lines 1339–1394 | Keep local waveform slices coherent; derive absolute columns after the last boundary refinement or synchronize them immediately. Preserve integrals. |
| `prompt_peak_df` — lines 1500–1629 | Normalize inputs, update required-column assumptions, prevent partly populated absolute columns and invalid-version merges; preserve both merge policies and companion fits. |
| `LoadPeaksDialog._read_df`, `run`, `load_df` — lines 1639–1735 | Centralize migration/version validation before installing active state; preserve partial-load resilience and selected names. |
| `check_for_and_add_new_columns` — line 1737 | Replace/absorb as the pure ordinary-coordinate helper described above. |
| `fit_bigaussian_trace` — lines 1831–2151, especially 1902, 1959, 2090–2149 | Produce canonical absolute position directly; retain already absolute centres, cores, intercept and overlays, and all internal local-core conversions. |

### `src/tracetamer/tab3_pyqtgraph.py`

| Location | Change or verification |
| --- | --- |
| `re_init` — lines 270–297 | Direct saved reload must use the same enrichment/version rules as the dialog. |
| `create_subplots` — line 1167; `color_peaks` — lines 1306–1347 | Read ordinary `l_index_abs`/`r_index_abs`; remove metadata origin addition; validate missing/out-of-range values before casting. |
| `color_bigaussian_peaks` — lines 1349–1403 | Use absolute core X directly for display, baseline, fitted components and derived bounds; remove `display_x = local_x + offset`. |
| `recalculate` — lines 1595–1678 | Slice with absolute boundaries and write `peak_position_abs`; synchronize relative aliases through the shared helper and define `peak_position_updated` policy. Preserve fitted/other-source rows, cancellation, single temporary event load and units. |
| `run_peak_detection`, `load_peaks`, `on_exit` — lines 1545, 1555, 1763 | Verify normalized frames survive analysis/load/save without reverting columns or schema context. |
| `save_traces_to_file` — lines 1680–1761 | Verify export separately. It calls `plot_trace`, whereas interactive peak coloring is added by `create_subplots`; it does not currently call `color_peaks` here. Adding exported peak overlays would be a separate behavior change. |

### `src/tracetamer/tab4_singletrace.py`

| Location | Change or verification |
| --- | --- |
| `__init__` — line 124 | Update default selected position attribute to the canonical absolute field or a semantic key mapped to it. |
| `load_dfs` — lines 332–421 | Cover dialog loads, copied frames and direct saved reload with identical normalization/version handling. |
| `_create_dummy_peak_df` — lines 423–456 | Initialize new columns without looking up dummy ID `-1`; preserve saved empty/dummy behavior. |
| `load_data` — lines 517–610 | Remove `self.offset` as a plotting requirement; read absolute ordinary boundaries; initialize fitted working state on the same grid. Handle invalid values safely. |
| `update_df` — lines 611–694, especially 663–678 | Write absolute positions/bounds from marker X; synchronize relative compatibility values through shared code; sort by absolute boundary and keep rollback semantics. |
| `plot_trace` — lines 696–781 | Verify marker-driven shading remains in absolute coordinates and endpoint rules are preserved. |
| `plot_bigaussian_overlay` — lines 790–882 | Remove display/core/area offset addition; evaluate baseline and components at absolute X. |
| `add_bigaussian_handles` — lines 884–977 | Width, apex and baseline/core handle positions become direct absolute values. |
| `on_bigaussian_handle_moved` — lines 994–1111 | Remove display-to-relative conversions for width/apex/core edits; use absolute X when computing intercepts and write canonical absolute sample positions. |
| `_fit_bigaussian_seeds` — lines 1128–1150 | Return fitter output directly without relative conversion. |
| `refit_bigaussian_working_core` — lines 1152–1177 | Pass absolute seed positions directly; core-bound clicks are already absolute. |
| `commit_bigaussian_working_state` — lines 1179–1261 | Sort/commit the new position field and preserve peak/fit coordinate agreement and dtypes. |
| `_default_peak_attributes`, `_available_peak_attributes` — lines 1263–1306 | Present absolute position/boundary values and compute widths from matching fields; account for fitted rows without stored boundaries. |
| `_current_peak_rows` — lines 1308–1323 | Sort by canonical absolute position for ordinary and fitted working rows. |
| `select_peak_attributes`, `_format_peak_attribute`, `plot_peak_attributes` — lines 1325–1483 | Update choices, labels, attribute order, width fallback and minimum-guide X; remove `peak_position + self.offset`. Keep fitted-centre precision. |
| `add_bigaussian_peak_at` — lines 2068–2148 | Remove seed/core offset addition, intercept de-offset and relative nearest-peak matching. All clicks, seeds, bounds and overrides must agree. |
| `delete_bigaussian_peak` — lines 2150–2202 | Apply the same seed/core/intercept changes for refitting remaining components, including deleting the last peak. |
| `_apply_recalc` — lines 2277–2377 | Verify changing event limits leaves absolute peaks unchanged and preserves any legacy origin. |
| `check_update`, reset, category assignment and navigation — lines 1866, 1923, 1642, 139–176 | Verify pending ordinary/fitted edits and resets retain the new coordinate contract. Mouse marker positions are already absolute; no extra origin should be introduced. |
| `_sync_bigaussian_state`, `_save_peak_df_to_hdf`, `on_exit`, `manual_update_df`, `prepare_save`, `_sync_with_parent` — lines 2056, 2379, 2418, 2457, 2488, 2500 | Preserve new columns, coordinate/version context and companion tables across copying, saving and failed-save retry. |

### Shared application, upstream metadata and documentation

| Location | Change or verification |
| --- | --- |
| `src/tracetamer/main.py:502` — `App.save_peak_df` | Persist coordinate/schema attributes with peak and fit tables in the existing staged save. Handle empty results and remove only genuinely obsolete companion tables. |
| `src/tracetamer/main.py:593` — `App.load_metadata_df` | Reconcile migration fallback with its `cut_start`/metadata recovery behavior; do not redefine valid historical origins. |
| `src/tracetamer/main.py:196`, `:869` — tab changes and `save_hdf` | Verify normalization and peak/metadata/fit persistence remain atomic; failed saves block navigation and preserve names. |
| `src/tracetamer/tab1_pyqtgraph.py:1783` | Creates `cut_start` at preprocessing. Retain this for existing metadata and ordinary compatibility; a coordinate migration does not justify deleting it from the file model. |
| `src/tracetamer/misc.py:691`, `:710` | Verify event-bound recalculation and integral inputs/units; these helpers need no origin translation themselves. |
| `src/tracetamer/denoise.py` | Verify full-event denoised sample alignment; keep stretched representations separate. No coordinate arithmetic change identified here. |
| `src/tracetamer/hdf_saving.py:82` | Preserve the existing staged-save contract; no new persistence mechanism is needed. |
| `AGENTS.md`, `README.md`, `tests/README.md` | After implementation, document schema/origin/version, ordinary compatibility, unsupported old fits and new test coverage. |

No active peak-coordinate consumers were found in Tabs 0–2. These upstream
paths do not need a coordinate rewrite; keep event IDs and sample grids intact.
Commented code and historical `changes_todo.md` are not implementation targets.

## Regression and backward-compatibility test plan

### Extend existing test modules

| Test module | Coverage to add/update |
| --- | --- |
| `tests/test_peak_backward_compatibility.py` | New absolute columns alongside unchanged legacy relative values; repair ordering; fallback origins; repeat loads; real legacy tables and old/new plotting equivalence. Replace tests asserting relative new-fit conversion with absolute-fit behavior. |
| `tests/test_peaks.py` | Schemas/dtypes; missing masks; ordinary generation and fractional boundaries; full-event fits/overlays; sloped baseline/core/seed overrides; failed/fallback/baseline-only fits. |
| `tests/test_peak_loading_resilience.py` | Unsupported old fits and bad-origin rows do not destroy active state or prevent unrelated readable analyses from loading; no write on read. |
| `tests/test_on_demand_recalculation.py` | Absolute slicing/positions, synchronized aliases, stale-position invalidation, mixed sources/fit preservation, non-1-MHz integrals and cancellation. |
| `tests/test_repair_persistence.py` | Ordinary add/move/delete, sparse IDs, repeat edits, category-triggered commits and deletion of the final peak through save/reload. |
| `tests/test_trace_views.py` | Absolute overlays/labels/handles with raw and named denoised events; preserve on-demand event loading. |
| `tests/test_saving_failures.py` | New fields/markers and companion fits survive successful saves; failed migration/write/replacement preserves file bytes, analysis names and pending state. |
| `tests/test_hdf_compatibility.py` | Immutable fixtures remain unchanged; save/reload uses copies and preserves unrelated datasets and old columns. |
| `tests/test_unprocessed_event_review.py` | Empty/dummy peak frames and filtered/problem event review still work with incomplete metadata. |

### Essential scenarios and assertions

1. **Ordinary conversion example:** `c=30`, `p=12`, `l=10.25`, `r=20.75`
   yields `42`, `40.25`, `50.75`. Old values remain. Use unsorted, noncontiguous
   frame indices and repeated trace IDs to verify alignment.
2. **Idempotence:** normalize twice, switch tabs repeatedly, save/reload twice;
   no additional shift and no loss of unknown extra columns/provenance.
3. **Incomplete schemas:** none/some/all absolute columns; missing cells in an
   existing column; existing absolute/relative conflicts; missing relative
   columns; numeric strings; missing/invalid origins and IDs; dummy/empty frames.
4. **Legacy repair:** retain the verified Added/Shifted repair and all negative
   controls (wrong status, height, position, source or unavailable trace). Derive
   absolute fields only after repair; preserve valid pre-origin peaks.
5. **Old/new ordinary equivalence:** checked-in `peak_compat_legacy` and
   `peak_compat_current` produce identical new absolute coordinates and marker/
   shaded-region arrays. Include `start != cut_start`, changed event limits,
   `cut+filtered`, blank sources and separate denoised sources.
6. **New ordinary results:** preserve detected peaks, selection order, custom
   limits and integrals relative to the current cropped algorithm; compare
   shifted local output to the new stored absolute output and preview.
7. **Editing and recalculation:** add/move/remove peaks, update twice, reset,
   navigate/category-change/save/reopen. Both ordinary representations agree;
   unchanged peaks stay fixed when only event bounds change. Invalid segments
   clear the canonical/alias position consistently.
8. **New fitted results:** with nonzero metadata `cut_start`, a full-event run
   and its preview agree directly. Include a deliberately unusable `cut_start`
   to demonstrate that fitting no longer depends on it.
9. **Slope correctness:** use `m != 0`, nonzero core origin, leading NaNs and
   fractional centres. Compare saved `m*x_abs+b_abs`, returned overlay baseline,
   component reconstruction and both tab plots numerically. Test every core mode,
   insets, explicit seeds and full baseline override.
10. **Fit interactions:** width/apex/core/baseline dragging, add/delete/refit and
    deleting the last component. Check seed identity, centres, intercepts, area
    hit targets and labels before/after commit/reload. Include up/down polarity,
    fallback Gaussian, manual overrides and failed fits.
11. **Mixed/empty analyses:** ordinary plus fitted rows, multiple datasets,
    both merge policies, no-peak/baseline-only fits and all-missing integer fields.
    Ensure ordinary migration never shifts a fitted row or creates fitted bounds.
12. **Serialization and failure:** integer absolute positions, fractional
    boundaries/centres, nullable masks, empty fixed-format peak tables, schema
    marker/companion consistency, read-only fixture hashes and staged rollback.
13. **Endpoint characterization:** zero/final sample, right boundary at trace
    length, fractional/negative boundaries, reversed and empty slices. Freeze
    existing scientific behavior or explicitly review any separate correction.
14. **Rendering:** inspect Tab 3/4 raw/denoised displays, ordinary minima labels,
    fitted baseline and handles; check existing SVG/PDF export paths separately.

Run focused modules first, then the complete suite for this shared change, using
a CPython 3.14 environment with the declared development dependencies installed.
Run commands from the repository root, for example:

```powershell
python -m pytest tests/test_peaks.py tests/test_peak_backward_compatibility.py tests/test_peak_loading_resilience.py tests/test_on_demand_recalculation.py tests/test_repair_persistence.py tests/test_trace_views.py tests/test_saving_failures.py tests/test_hdf_compatibility.py tests/test_unprocessed_event_review.py -q --timeout=300 --basetemp=.pytest_cache/peak-coordinate-tests
python -m pytest -q --timeout=300 --basetemp=.pytest_cache/full-suite
```

These are future implementation checks, not claims that migration tests already
exist or pass. Never save into the checked-in HDF fixtures.

## Suggested implementation order

1. Fix the contract above: absolute origin, ordinary alias policy, endpoint
   behavior and unsupported-old-fit detection/versioning.
2. Add pure ordinary enrichment/synchronization and schema/HDF support, with
   focused conversion, legacy-repair and round-trip tests.
3. Update ordinary generation, preview, editing and recalculation together with
   the Tab 3/4 consumers. Check every reload/copy path before relying on new fields.
4. Remove the bi-Gaussian relative-conversion layer, update interactions and
   enforce the new-fit marker. Verify nonzero-slope behavior numerically.
5. Exercise mixed/empty analyses, lifecycle/failure paths, real legacy fixtures,
   rendering and the full suite; then update project documentation.

## Validation performed for this review

- Read the current repository guide, working-tree diff, production coordinate
  references, relevant regression tests and the two legacy HDF fixtures. The
  existing user edit in `peaks.py` was preserved.
- Executed small in-memory checks against the supplied helper. Confirmed correct
  ordinary addition/fractional boundaries, and reproduced fitted-row conversion,
  missing-cell omission, missing/NaN-origin handling, dummy-ID failure and current
  `float64` HDF preparation of `peak_position_abs`.
- Verified CPython 3.14.10 and imports from this checkout's `src` via `PYTHONPATH`.
- Ran the available numerical subset:
  `py -3.14 -m pytest tests/test_peaks.py -q -k 'not hdf and not round_trip and not checked_in and not global_flags' -p no:cacheprovider`:
  **12 passed, 5 deselected**. Warnings: one unknown `qt_api` configuration warning
  and eleven existing Pandas `inplace` deprecation warnings.
- A broader three-module attempt was incomplete: this interpreter lacks
  `pytest-qt` and `pytest-timeout`; `--timeout=300` was rejected. A run without
  that option encountered setup errors and ended with Windows `PermissionError`
  accessing its pytest temporary directory. This is not evidence of a migration
  regression or a passing GUI/HDF suite. Dependencies/permissions were not changed.
- No coordinate migration was implemented; new GUI behavior and full backward
  compatibility therefore remain to be validated during implementation.
