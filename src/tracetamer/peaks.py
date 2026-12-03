# TraceTamer: extract and analyse events from solid-state nanopore current traces.
# Copyright (C) 2024-2026 Simon Brauburger, Max K. Earle, James Barrett
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option) any
# later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more
# details.
#
# You should have received a copy of the GNU Affero General Public License along
# with this program. If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

# Standard Library Imports
import inspect
import copy
import numpy as np
import pandas as pd
from . import misc
from matplotlib import cm

PEAK_FIT_SUFFIX = "_fits"
PEAK_INTEGER_COLUMNS = (
    "trace_id", "peak_id", "peak_position", "peak_position_abs", "peak_position_updated",
)
ORDINARY_COORDINATE_COLUMNS = {
    "peak_position": "peak_position_abs",
    "left_index": "l_index_abs",
    "right_index": "r_index_abs",
}
PEAK_COORDINATE_SYSTEM = "full_event_samples_v1"


def normalize_integer_columns(df, columns):
    """Keep IDs and discrete sample positions as integers, including blanks."""
    df = df.copy()
    for column in columns:
        if column not in df:
            continue
        values = pd.to_numeric(df[column], errors="raise")
        if column.startswith("peak_position"):
            values = values.round()
        elif values.dropna().mod(1).ne(0).any():
            raise ValueError(f"{column} must contain whole-number IDs")
        mask_column = f"_{column}_missing"
        if mask_column in df:
            values = values.astype("Int64").mask(df.pop(mask_column).astype(bool))
        df[column] = values.astype("Int64" if values.isna().any() else "int64")
    return df


def store_integer_column(df, column):
    """Encode optional blanks using a mask because HDF tables lack nullable ints."""
    missing = df[column].isna()
    if missing.any():
        df[f"_{column}_missing"] = missing.astype(np.int8)
    df[column] = df[column].fillna(0).astype("int64")

DEFAULT_BIGAUSSIAN_PARAMETERS = {
    "n_peaks": None,
    "prominence": None,
    "prominence_scale": 20.0,
    "distance": None,
    "rel_height": 0.5,
    "window_scale": 2.0,
    "polarity": "down",
    "core_mode": "Event start/stop",
    "start_inset": 0,
    "end_inset": 0,
    "edge_smooth_kernel": 15,
    "fit_method": "curve_fit",
    "anchor_amplitude": False,
}


def bigaussian_parameters(parameters=None):
    """Return a complete, independent set of persisted fit parameters."""
    result = copy.deepcopy(DEFAULT_BIGAUSSIAN_PARAMETERS)
    if isinstance(parameters, dict):
        result.update(
            {key: value for key, value in parameters.items() if key in result}
        )
    return result


def peak_colors(count, alpha=0.5):
    """Return the shared peak palette used by every peak display.

    The palette preserves the original tab 3 behaviour: evenly spaced colors
    across Matplotlib's full rainbow map, including both endpoints.
    """
    count = max(0, int(count))
    colors = cm.rainbow(np.linspace(0, 1, count))
    if count:
        colors[:, 3] = alpha
    return colors


def bigaussian_status_mask(frame):
    """Identify fitted and manually overridden bi-Gaussian peak rows."""
    if "edit_status" not in frame:
        return pd.Series(False, index=frame.index)
    status = frame["edit_status"].fillna("").astype(str)
    return status.str.startswith("bigaussian") | status.eq("gaussian(fallback)")


def bigaussian_full_integral(amplitude, sigma_left, sigma_right):
    """Analytic area between a complete bi-Gaussian and its baseline."""
    return float(
        abs(float(amplitude))
        * np.sqrt(np.pi / 2.0)
        * (abs(float(sigma_left)) + abs(float(sigma_right)))
    )


def bigaussian_display_bounds(peak, fit_row):
    """Derive finite plotting bounds without stored left/right indices."""
    amplitude = abs(float(peak["fit_amplitude"]))
    noise = abs(float(fit_row.get("noise_sigma", 0.0)))
    tolerance = max(0.01 * noise, np.finfo(float).eps)
    tail_factor = (
        np.sqrt(2.0 * np.log(amplitude / tolerance))
        if amplitude > tolerance
        else 3.0
    )
    center = float(peak["fit_center"])
    left = int(np.floor(center - tail_factor * abs(float(peak["fit_sigma_left"]))))
    right = int(np.ceil(center + tail_factor * abs(float(peak["fit_sigma_right"]))))
    return (
        max(left, int(fit_row["core_start"])),
        min(right, int(fit_row["core_end"])),
    )

BIGAUSSIAN_FIT_COLUMNS = [
    "trace_id",
    "Dataset",
    "algorithm",
    "core_start",
    "core_end",
    "baseline_slope",
    "baseline_intercept",
    "noise_sigma",
    "prominence_threshold",
    "distance",
    "polarity",
    "fit_method",
    "fit_status",
]


def peak_fit_key(name):
    return f"/peak_data/{name}{PEAK_FIT_SUFFIX}"


def load_peak_fit_df(store, name):
    key = peak_fit_key(name)
    frame = store[key] if key in store else pd.DataFrame(columns=BIGAUSSIAN_FIT_COLUMNS)
    return normalize_integer_columns(frame, ("trace_id",))


def load_peak_attributes(store, name, raw_df=None):
    """Load analysis-wide flags, including migration from legacy columns."""
    attributes = {
        "plot_slope": False,
        "anchor_amplitude": False,
        "fit_parameters": bigaussian_parameters(),
    }
    try:
        attrs = store.get_storer(f"/peak_data/{name}").attrs
        for key in attributes:
            if hasattr(attrs, key):
                value = getattr(attrs, key)
                attributes[key] = (
                    bigaussian_parameters(value)
                    if key == "fit_parameters"
                    else bool(value)
                )
    except (KeyError, AttributeError):
        pass
    if raw_df is not None:
        for key in ("plot_slope", "anchor_amplitude"):
            if key in raw_df.columns and raw_df[key].notna().any():
                attributes[key] = bool(raw_df[key].fillna(False).astype(bool).any())
    legacy_fit_key = peak_fit_key(name)
    if legacy_fit_key in store:
        legacy_fit_df = store[legacy_fit_key]
        for key in ("plot_slope", "anchor_amplitude"):
            if key in legacy_fit_df.columns and legacy_fit_df[key].notna().any():
                attributes[key] = bool(
                    legacy_fit_df[key].fillna(False).astype(bool).any()
                )
    else:
        legacy_fit_df = pd.DataFrame()
    has_fits = not legacy_fit_df.empty or (
        raw_df is not None and bigaussian_status_mask(normalize_peak_df(raw_df)).any()
    )
    if has_fits:
        attrs = store.get_storer(f"/peak_data/{name}").attrs
        if getattr(attrs, "coordinate_system", None) != PEAK_COORDINATE_SYSTEM:
            raise ValueError(
                "This bi-Gaussian analysis uses an unsupported coordinate convention. "
                "Run a new bi-Gaussian analysis using full-event sample coordinates."
            )
        if not legacy_fit_df.empty:
            fit_attrs = store.get_storer(legacy_fit_key).attrs
            if getattr(fit_attrs, "coordinate_system", None) != PEAK_COORDINATE_SYSTEM:
                raise ValueError("Peak and companion fit coordinate conventions disagree.")
    return attributes


def prepare_peak_df_for_hdf(df):
    """Coerce mixed peak results to stable scalar HDF table columns."""
    df = normalize_peak_df(df)
    string_columns = {"Dataset", "edit_status", "fit_status"}
    boolean_columns = set()
    for column in df.columns:
        if column in PEAK_INTEGER_COLUMNS:
            store_integer_column(df, column)
        elif column in string_columns:
            df[column] = df[column].fillna("").astype(str)
        elif column in boolean_columns:
            # Store flags as ordinary 0/1 values. Some HDF viewers render
            # native HDF boolean/enum columns as dictionary-like objects.
            df[column] = df[column].fillna(False).astype(bool).astype(np.int8)
        else:
            numeric = pd.to_numeric(df[column], errors="coerce")
            if df[column].notna().any() and not numeric.notna().any():
                df[column] = df[column].fillna("").astype(str)
            else:
                df[column] = numeric.astype(float)
    return df


def prepare_peak_fit_df_for_hdf(df):
    """Coerce the companion event-fit DataFrame to a native HDF table."""
    df = df.copy()
    string_columns = {"Dataset", "algorithm", "polarity", "fit_method", "fit_status"}
    boolean_columns = set()
    for column in BIGAUSSIAN_FIT_COLUMNS:
        if column not in df:
            if column in boolean_columns:
                df[column] = False
            elif column in string_columns:
                df[column] = ""
            else:
                df[column] = np.nan
    df = normalize_integer_columns(df, ("trace_id",))
    df = df[BIGAUSSIAN_FIT_COLUMNS]
    for column in df.columns:
        if column == "trace_id":
            store_integer_column(df, column)
        elif column in string_columns:
            df[column] = df[column].fillna("").astype(str)
        elif column in boolean_columns:
            df[column] = df[column].fillna(False).astype(bool).astype(np.int8)
        else:
            df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    return df


from PyQt6.QtWidgets import (
    QDialog,
    QLabel,
    QComboBox,
    QLineEdit,
    QPushButton,
    QMessageBox,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
    QScrollArea,
    QMainWindow,
    QCheckBox,
    QProgressDialog,
    QGridLayout,
    QGroupBox,
)
from PyQt6.QtCore import Qt, QEvent
from PyQt6.QtWidgets import QApplication
import tables as tb
import scipy
import pyqtgraph as pg
from scipy.optimize import curve_fit
from scipy.signal import medfilt, peak_widths

try:
    import pywt
except ImportError:
    pywt = None

#
# SciPy for peak detection algorithm
from scipy.signal import find_peaks

LEGACY_PEAK_COLUMNS = [
    "trace_id",
    "peak_id",
    "peak_position",
    "peak_heights",
    "prominences",
    "left_index",
    "right_index",
    "integral (fC)",
    "Dataset",
    "edit_status",
]
PEAK_COLUMNS = [ORDINARY_COORDINATE_COLUMNS.get(column, column) for column in LEGACY_PEAK_COLUMNS]
BIGAUSSIAN_PEAK_COLUMNS = LEGACY_PEAK_COLUMNS + [
    "fit_status", "fit_amplitude", "fit_center", "fit_sigma_left", "fit_sigma_right",
]


def peak_dataset_mask(frame, source):
    """Match saved peaks to a viewer source without rewriting their provenance.

    Legacy cut+filtered peaks and manually added rows without a Dataset can
    be overlaid on the raw trace after ordinary coordinate normalization.
    Named denoised datasets must still match their own source exactly.
    """
    if "Dataset" not in frame:
        return pd.Series(source == "Raw traces", index=frame.index)
    labels = frame["Dataset"].fillna("")
    if source == "Raw traces":
        return labels.isin(["Raw traces", "cut+filtered", ""])
    return labels.eq(source)


def trace_cut_start(metadata, trace_id):
    """Resolve the saved peak origin, falling back to start only if absent."""
    row = metadata.loc[trace_id]
    for column in ("cut_start", "start"):
        value = row.get(column, np.nan)
        try:
            if pd.notna(value) and np.isfinite(float(value)):
                return max(0, int(value))
        except (TypeError, ValueError):
            continue
    return 0


def _ordinary_peak_origins(df, metadata, mask):
    """Resolve origins once per real event; dummy/missing IDs stay unavailable."""
    origins = {}
    for trace_id in df.loc[mask, "trace_id"].dropna().unique():
        if trace_id >= 0 and trace_id in metadata.index:
            origins[trace_id] = trace_cut_start(metadata, trace_id)
    return pd.to_numeric(df["trace_id"].map(origins), errors="coerce")


def add_missing_absolute_peak_coordinates(df, metadata):
    """Translate only missing ordinary coordinates, retaining both representations.

    Existing absolute cells are authoritative, including zero. Fitted rows use
    their unsuffixed full-event coordinates and must never enter this migration.
    """
    df = df.copy()
    ordinary = ~bigaussian_status_mask(df)
    if not ordinary.any():
        return df
    for relative, absolute in ORDINARY_COORDINATE_COLUMNS.items():
        if absolute not in df:
            df[absolute] = pd.Series(np.nan, index=df.index, dtype=float)
        if relative not in df:
            continue
        values = pd.to_numeric(df[relative], errors="raise")
        missing = ordinary & df[absolute].isna() & values.notna()
        if not missing.any():
            continue
        offsets = _ordinary_peak_origins(df, metadata, missing)
        eligible = missing & offsets.notna() & np.isfinite(values.astype(float))
        df.loc[eligible, absolute] = (values + offsets).loc[eligible]
    return df


def sync_relative_peak_coordinates(df, metadata, mask, legacy_df=None):
    """Refresh existing legacy aliases without introducing them into new tables.

    A row newly added to an old table inherits that table's compatibility fields.
    Unsuffixed columns supplied only by fitted rows are not ordinary aliases.
    """
    df = df.copy()
    mask = mask & ~bigaussian_status_mask(df)
    reference = df if legacy_df is None else legacy_df
    ordinary = reference.loc[~bigaussian_status_mask(reference)]
    legacy_columns = [column for column in ORDINARY_COORDINATE_COLUMNS if column in reference]
    if not any(ordinary[column].notna().any() for column in legacy_columns):
        if not reference.empty or "fit_center" in reference:
            legacy_columns = []
    offsets = _ordinary_peak_origins(df, metadata, mask) if legacy_columns else None
    for relative in legacy_columns:
        absolute = ORDINARY_COORDINATE_COLUMNS[relative]
        if absolute in df:
            values = pd.to_numeric(df[absolute], errors="raise") - offsets
            dtype = "Int64" if relative == "peak_position" else float
            original = df.get(relative, pd.Series(np.nan, index=df.index))
            df[relative] = pd.to_numeric(original, errors="raise").astype(dtype)
            df.loc[mask, relative] = values.loc[mask].astype(dtype)
    if "peak_position_updated" in df and "peak_position_abs" in df:
        df["peak_position_updated"] = df["peak_position_updated"].astype("Int64")
        df.loc[mask, "peak_position_updated"] = df.loc[mask, "peak_position_abs"].astype("Int64")
    return normalize_peak_df(df)


def peak_sample_positions(df):
    """Return full-event positions for ordinary and fitted rows on one grid."""
    positions = pd.to_numeric(df.get("peak_position_abs", pd.Series(np.nan, index=df.index)))
    fitted = bigaussian_status_mask(df)
    return positions.where(~fitted, df.get("peak_position", pd.Series(np.nan, index=df.index)))


def normalize_peak_df(df, metadata=None):
    """Return a peak DataFrame using the current in-memory schema.

    Metadata enables additive ordinary-coordinate migration. Without metadata,
    local detector output and full-event fitted output retain their coordinates.
    """
    df = df.copy()
    df.drop(
        columns=["plot_slope", "anchor_amplitude"],
        errors="ignore",
        inplace=True,
    )
    if "modified_tab4" in df.columns and "edit_status" not in df.columns:
        df.rename(columns={"modified_tab4": "edit_status"}, inplace=True)
    if "edit_status" not in df.columns:
        df["edit_status"] = pd.NA
    df["edit_status"] = df["edit_status"].replace(
        {
            "Original": "scipy.find_peaks",
            "Added": "Added in Tab4",
            "Shifted": "Shifted in Tab4",
        }
    )
    legacy_schema = (
        any(column in df for column in ORDINARY_COORDINATE_COLUMNS)
        or bigaussian_status_mask(df).any()
    )
    columns = LEGACY_PEAK_COLUMNS if legacy_schema or "fit_center" in df else PEAK_COLUMNS
    for column in columns:
        if column not in df.columns:
            df[column] = pd.NA
    df = normalize_integer_columns(df, PEAK_INTEGER_COLUMNS)
    if metadata is not None:
        df = add_missing_absolute_peak_coordinates(df, metadata)
        df = normalize_integer_columns(df, PEAK_INTEGER_COLUMNS)
    for column in ("l_index_abs", "r_index_abs"):
        if column in df:
            df[column] = pd.to_numeric(df[column], errors="raise").astype(float)
    extra_columns = [column for column in df.columns if column not in columns]
    return df[columns + extra_columns]


def normalize_saved_peak_df(store, raw_df, metadata=None):
    """Repair verified legacy positions, then fill missing ordinary absolutes once."""
    df = _repair_saved_peak_positions(store, raw_df)
    metadata_key = "/trace_metadata/trace_metadata_table"
    if metadata is None:
        metadata = store[metadata_key] if metadata_key in store else pd.DataFrame()
    return normalize_peak_df(df, metadata)


def _repair_saved_peak_positions(store, raw_df):
    """Normalize saved rows and recover a verified legacy editing error.

    Some legacy Added/Shifted rows stored local_argmin - cut_start, omitting
    left_index. Only repair negative positions that reproduce that formula
    and whose saved height matches the raw segment minimum. Valid positions
    and the source HDF file are left untouched.
    """
    df = normalize_peak_df(raw_df)
    if "modified_tab4" not in raw_df or "peak_position" not in raw_df:
        return df
    candidates = (
        raw_df["modified_tab4"].isin(["Added", "Shifted"])
        & pd.to_numeric(df["peak_position"], errors="coerce").lt(0)
        & peak_dataset_mask(df, "Raw traces")
        & ~bigaussian_status_mask(df)
    )
    if "peak_position_abs" in df:
        candidates &= df["peak_position_abs"].isna()
    metadata_key = "/trace_metadata/trace_metadata_table"
    if not candidates.any() or metadata_key not in store:
        return df
    try:
        metadata = store[metadata_key]
    except Exception:
        return df
    for index in df.index[candidates]:
        try:
            row = df.loc[index]
            trace_id = int(row["trace_id"])
            offset = trace_cut_start(metadata, trace_id)
            left, right = int(row["left_index"]), int(row["right_index"])
            trace = store.get_node(
                f"/trace_data/raw_traces/trace_{trace_id}"
            )
            if left + offset < 0 or right + offset > len(trace) or right <= left:
                continue
            segment = trace[left + offset:right + offset]
            if not np.isfinite(segment).all():
                continue
            local_min = int(np.argmin(segment))
            if (
                float(raw_df.at[index, "peak_position"]) == local_min - offset
                and np.isclose(abs(float(row["peak_heights"])), abs(float(segment[local_min])))
            ):
                df.at[index, "peak_position"] = local_min + left
        except (KeyError, TypeError, ValueError, OverflowError, tb.NoSuchNodeError):
            # Incomplete legacy metadata must not block other saved peaks.
            continue
    return df


'''
Rorys code
@dataclass
class Algorithm:
    name: str
    function: Callable
    args: Dict[str, Any]
    description: str
    dialog_options: Dict[str, Any]

def new_algorithm_dialog(algorithm: Algorithm):
    ...

    for opt in algorithm.dialog_options:
        if opt == "dropdown":
            dialog.add_dropdown(opt, algorithm.dialog_options[opt])
        elif opt == "number":
            ...
        elif opt == "dropdown":
            ...

    return Qdialog

    def test_create_hdf(self):
        """Test function to create a new HDF5 file."""
        self.create_hdf()
        self.unlock_tabs()
        assert 
'''


class PeakAnalysisDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.setWindowTitle("Peak analysis")
        self.setMinimumWidth(900)
        self.main_layout = QGridLayout(self)

        # Column 1: scope and trace source.
        selection_widget = QWidget()
        selection_layout = QVBoxLayout(selection_widget)
        self.selection_label = QLabel("Run peak analysis on on")
        self.selection_dropdown = QComboBox()
        self.selection_dropdown.addItems(
            ["Current Category", "Selected events", "All events"]
        )
        selection_layout.addWidget(self.selection_label)
        selection_layout.addWidget(self.selection_dropdown)

        self.traces_label = QLabel("Event data")
        self.traces_dropdown = QComboBox()
        self.refresh_trace_sources()
        selection_layout.addWidget(self.traces_label)
        selection_layout.addWidget(self.traces_dropdown)

        self.maxpeak_label = QLabel("Maximum number of peaks:")
        self.maxpeak_input = QLineEdit("None")
        selection_layout.addWidget(self.maxpeak_label)
        selection_layout.addWidget(self.maxpeak_input)

        self.preview_scope_label = QLabel("Preview events")
        self.preview_scope_dropdown = QComboBox()
        self.preview_scope_dropdown.addItems(["Current category", "All events"])
        selection_layout.addWidget(self.preview_scope_label)
        selection_layout.addWidget(self.preview_scope_dropdown)
        selection_layout.addStretch()
        self.main_layout.addWidget(selection_widget, 0, 0)

        # Column 2: scipy.find_peaks and its collapsible parameters.
        self.algorithm_group = QGroupBox("Peak algorithm")
        algorithm_layout = QVBoxLayout(self.algorithm_group)
        self.filetype_label = QLabel("Algorithm:")
        self.filetype_dropdown = QComboBox()
        self.filetype_dropdown.addItems(["scipy.find_peaks", "Bi-Gaussian fit"])
        algorithm_layout.addWidget(self.filetype_label)
        algorithm_layout.addWidget(self.filetype_dropdown)

        self.algorithm = find_peaks
        self.args = self.get_args()
        self.lineedits = []
        self.scipy_parameter_widgets = []
        self.algorithm_more_widget = QWidget()
        algorithm_more_layout = QGridLayout(self.algorithm_more_widget)
        algorithm_more_layout.setContentsMargins(0, 0, 0, 0)
        visible_algorithm_layout = QGridLayout()
        visible_row = 0
        advanced_row = 0
        defaults = {"height": 0.1, "prominence": 0.05, "width": 5, "rel_height": 0.3}
        for arg, default in self.args:
            arg_label = QLabel(arg.replace("_", " ").title())
            arg_input = QLineEdit(str(defaults.get(arg, default)))
            arg_input.setObjectName(arg)
            self.lineedits.append(arg_input)
            self.scipy_parameter_widgets.extend([arg_label, arg_input])
            if arg in {"prominence", "width"}:
                visible_algorithm_layout.addWidget(arg_label, visible_row, 0)
                visible_algorithm_layout.addWidget(arg_input, visible_row, 1)
                visible_row += 1
            else:
                algorithm_more_layout.addWidget(arg_label, advanced_row, 0)
                algorithm_more_layout.addWidget(arg_input, advanced_row, 1)
                advanced_row += 1
        algorithm_layout.addLayout(visible_algorithm_layout)
        self.algorithm_more_widget.setVisible(False)
        algorithm_layout.addWidget(self.algorithm_more_widget)

        self.bigaussian_widget = QWidget()
        bigaussian_layout = QGridLayout(self.bigaussian_widget)
        self.bigaussian_inputs = {}
        bigaussian_defaults = [
            (
                "prominence_scale",
                "Auto prominence (noise multiplier)",
                "20.0",
            ),
            ("window_scale", "Peak width expansion", "2.0"),
            ("distance", "Minimum peak distance", "None"),
            ("prominence", "Absolute prominence", "None"),
            ("rel_height", "Width relative height", "0.5"),
            ("edge_smooth_kernel", "Core smoothing kernel", "15"),
            ("start_inset", "Start inset (points)", "0"),
            ("end_inset", "End inset (points)", "0"),
        ]
        for row, (name, label, default) in enumerate(bigaussian_defaults):
            widget = QLineEdit(default)
            self.bigaussian_inputs[name] = widget
            bigaussian_layout.addWidget(QLabel(label), row, 0)
            bigaussian_layout.addWidget(widget, row, 1)
            if row >= 2:
                widget.setVisible(False)
                bigaussian_layout.itemAtPosition(row, 0).widget().setVisible(False)
        row = len(bigaussian_defaults)
        anchor_label = QLabel("Force fitted depth to observed maximum")
        anchor_widget = QCheckBox()
        anchor_label.setProperty("alwaysVisible", True)
        anchor_widget.setProperty("alwaysVisible", True)
        self.bigaussian_inputs["anchor_amplitude"] = anchor_widget
        bigaussian_layout.addWidget(anchor_label, row, 0)
        bigaussian_layout.addWidget(anchor_widget, row, 1)
        row += 1
        for name, label, values in [
            (
                "core_mode",
                "Core segment",
                ["Event start/stop", "Auto", "Full trace"],
            ),
            ("polarity", "Peak polarity", ["down", "up"]),
            ("fit_method", "Fit method", ["curve_fit"]),
        ]:
            widget = QComboBox()
            for value in values:
                label = {"Event start/stop": "Event limit detection", "Full trace": "Full event"}.get(value, value)
                widget.addItem(label, value)
            self.bigaussian_inputs[name] = widget
            label_widget = QLabel(label)
            bigaussian_layout.addWidget(label_widget, row, 0)
            bigaussian_layout.addWidget(widget, row, 1)
            widget.setVisible(False)
            label_widget.setVisible(False)
            row += 1
        self.bigaussian_widget.setVisible(False)
        algorithm_layout.addWidget(self.bigaussian_widget)
        self.algorithm_more_button = QPushButton("▼ More parameters")
        self.algorithm_more_button.clicked.connect(self.toggle_algorithm_parameters)
        algorithm_layout.addWidget(self.algorithm_more_button)
        algorithm_layout.addStretch()
        self.main_layout.addWidget(self.algorithm_group, 0, 1)
        self.filetype_dropdown.currentTextChanged.connect(self.on_algorithm_changed)

        # Column 3: custom peak-width calculation and advanced settings.
        self.peakwidth_group = QGroupBox("Peak-width calculation")
        peakwidth_layout = QVBoxLayout(self.peakwidth_group)
        self.run_peakwidth_checkbox = QCheckBox("Custom peakwidth calculation")
        self.run_peakwidth_checkbox.setChecked(True)
        peakwidth_layout.addWidget(self.run_peakwidth_checkbox)

        self.peakwidth_maxsteps_label = QLabel("Peak-width maximum steps:")
        self.peakwidth_maxsteps_input = QLineEdit("80")
        peakwidth_layout.addWidget(self.peakwidth_maxsteps_label)
        peakwidth_layout.addWidget(self.peakwidth_maxsteps_input)

        self.peakwidth_smoothing_label = QLabel("Peak-width smoothing:")
        self.peakwidth_smoothing_input = QLineEdit("5")
        self.peakwidth_tolerance_label = QLabel("Peak-width number of strides:")
        self.peakwidth_tolerance_input = QLineEdit("2")
        peakwidth_layout.addWidget(self.peakwidth_tolerance_label)
        peakwidth_layout.addWidget(self.peakwidth_tolerance_input)

        self.peakwidth_more_widget = QWidget()
        peakwidth_more_layout = QVBoxLayout(self.peakwidth_more_widget)
        peakwidth_more_layout.setContentsMargins(0, 0, 0, 0)

        self.maxpeakwidth_label = QLabel("Recalculate peak width if larger than:")
        self.maxpeakwidth_input = QLineEdit("100")
        peakwidth_more_layout.addWidget(self.maxpeakwidth_label)
        peakwidth_more_layout.addWidget(self.maxpeakwidth_input)

        peakwidth_more_layout.addWidget(self.peakwidth_smoothing_label)
        peakwidth_more_layout.addWidget(self.peakwidth_smoothing_input)

        self.duplicate_tolerance_label = QLabel("Duplicate peak tolerance:")
        self.duplicate_tolerance_input = QLineEdit("10")
        peakwidth_more_layout.addWidget(self.duplicate_tolerance_label)
        peakwidth_more_layout.addWidget(self.duplicate_tolerance_input)
        self.peakwidth_more_widget.setVisible(False)
        peakwidth_layout.addWidget(self.peakwidth_more_widget)
        self.peakwidth_more_button = QPushButton("▼ More parameters")
        self.peakwidth_more_button.clicked.connect(self.toggle_peakwidth_parameters)
        peakwidth_layout.addWidget(self.peakwidth_more_button)
        peakwidth_layout.addStretch()
        self.main_layout.addWidget(self.peakwidth_group, 0, 2)

        self.parameter_explanation_button = QPushButton("Parameter explanation")
        self.parameter_explanation_button.clicked.connect(
            self.show_parameter_explanation
        )
        self.main_layout.addWidget(self.parameter_explanation_button, 1, 1, 1, 2)

        self.preview_plot = pg.PlotWidget(title="Peak preview")
        self.preview_plot.setMinimumHeight(300)
        self.preview_plot.setBackground("w")
        preview_item = self.preview_plot.getPlotItem()
        preview_item.setLabel("left", "Current (nA)", color="k")
        preview_item.setLabel("bottom", "Data points", color="k")
        preview_item.getAxis("left").setPen("k")
        preview_item.getAxis("bottom").setPen("k")
        preview_item.getAxis("left").setTextPen("k")
        preview_item.getAxis("bottom").setTextPen("k")
        self.main_layout.addWidget(self.preview_plot, 2, 0, 1, 3)

        self.previous_preview_button = QPushButton("← Previous event (Q)")
        self.previous_preview_button.clicked.connect(self.previous_preview_trace)
        self.main_layout.addWidget(self.previous_preview_button, 3, 0)

        self.trial_preview_button = QPushButton("Trial on current event")
        self.trial_preview_button.clicked.connect(self.trial_on_current_trace)
        self.main_layout.addWidget(self.trial_preview_button, 3, 1)

        self.next_preview_button = QPushButton("Next event → (E)")
        self.next_preview_button.clicked.connect(self.next_preview_trace)
        self.main_layout.addWidget(self.next_preview_button, 3, 2)

        self.run_button = QPushButton("Run")
        self.run_button.clicked.connect(self.run_analysis)
        self.main_layout.addWidget(self.run_button, 4, 0, 1, 3)
        for column in range(3):
            self.main_layout.setColumnStretch(column, 1)

        self.preview_trace_ids = []
        self.preview_position = 0
        self.preview_scope_dropdown.currentTextChanged.connect(
            self.refresh_preview_indices
        )
        self.traces_dropdown.currentTextChanged.connect(self.update_preview_trace)
        self.refresh_preview_indices()

    def keyPressEvent(self, event):
        """Use the same dialog-level navigation as the preprocessing preview."""
        if event.key() in (Qt.Key.Key_Q, Qt.Key.Key_Left):
            self.previous_preview_trace()
        elif event.key() in (Qt.Key.Key_E, Qt.Key.Key_Right):
            self.next_preview_trace()
        elif event.key() == Qt.Key.Key_Space:
            self.trial_on_current_trace()
        elif event.key() == Qt.Key.Key_V:
            self.preview_plot.autoRange()
        else:
            super().keyPressEvent(event)

    def refresh_trace_sources(self):
        """Mirror Tab 3's raw/denoised trace-source choices."""
        current_source = self.traces_dropdown.currentData() or "Raw traces"
        sources = ["Raw traces"]
        if self.parent.is_data_denoised():
            sources.extend(
                name for name in self.parent.denoised_list if name != "Raw traces"
            )

        was_blocked = self.traces_dropdown.blockSignals(True)
        self.traces_dropdown.clear()
        for source in sources:
            self.traces_dropdown.addItem("Raw events" if source == "Raw traces" else source, source)
        if current_source in sources:
            self.traces_dropdown.setCurrentIndex(self.traces_dropdown.findData(current_source))
        self.traces_dropdown.blockSignals(was_blocked)

    def load_selected_trace_source(self, source, indices):
        """Load only the requested event IDs from the selected HDF trace source."""
        trace_ids = [int(index) for index in indices]
        if source == "Raw traces":
            return self.parent.parent.load_raw_traces(mode="selected", ids=trace_ids)

        hf_path = self.parent.parent.hdf_filepath
        traces = {}
        with tb.open_file(hf_path, mode="r") as f:
            denoised_root = f.root.trace_data.denoised_traces
            if not hasattr(denoised_root, source):
                raise ValueError(f"Event source no longer exists: {source}")
            source_group = denoised_root._f_get_child(source)
            for trace_id in trace_ids:
                node_name = f"trace_{trace_id}"
                if hasattr(source_group, node_name):
                    traces[node_name] = source_group._f_get_child(node_name).read()
        return traces

    def refresh_preview_indices(self, *_args):
        """Build the navigable event list for the selected preview scope."""
        if self.preview_scope_dropdown.currentText() == "Current category":
            category = self.parent.current_category
            indices = self.parent.metadata_df.index[
                self.parent.metadata_df["category"] == category
            ]
        else:
            indices = self.parent.metadata_df.index[
                ~self.parent.metadata_df["category"].isin([11, 12])
            ]

        self.preview_trace_ids = [int(index) for index in indices]
        self.preview_position = 0
        self.update_preview_trace()

    def current_preview_trace_id(self):
        if not self.preview_trace_ids:
            return None
        self.preview_position %= len(self.preview_trace_ids)
        return self.preview_trace_ids[self.preview_position]

    def previous_preview_trace(self):
        if self.preview_trace_ids:
            self.preview_position = (self.preview_position - 1) % len(
                self.preview_trace_ids
            )
            self.update_preview_trace()

    def next_preview_trace(self):
        if self.preview_trace_ids:
            self.preview_position = (self.preview_position + 1) % len(
                self.preview_trace_ids
            )
            self.update_preview_trace()

    def update_preview_trace(self, *_args, run_trial=False):
        """Display the current trace, optionally with trial peak shading."""
        self.preview_plot.clear()
        trace_id = self.current_preview_trace_id()
        if trace_id is None:
            self.preview_plot.setTitle("Peak preview — no events in this scope")
            return

        source = self.traces_dropdown.currentData()
        try:
            traces = self.load_selected_trace_source(source, [trace_id])
            trace = np.asarray(traces[f"trace_{trace_id}"], dtype=float)
        except (
            KeyError,
            AttributeError,
            FileNotFoundError,
            ValueError,
            tb.NoSuchNodeError,
        ):
            self.preview_plot.setTitle(
                f"Peak preview — event {trace_id} unavailable in {source}"
            )
            return

        plot_item = self.preview_plot.getPlotItem()
        plot_item.plot(np.arange(len(trace)), trace, pen=pg.mkPen("k", width=1))
        plot_item.setTitle(
            f"Peak preview — event {trace_id} "
            f"({self.preview_position + 1}/{len(self.preview_trace_ids)})"
        )

        if not run_trial:
            plot_item.autoRange()
            return

        try:
            args = self.get_algorithm_arguments()
            threshold_text = ""
            is_bigaussian_preview = False
            if self.filetype_dropdown.currentText() == "Bi-Gaussian fit":
                is_bigaussian_preview = True
                analysis_trace = trace.copy()
                fit_args = self.bigaussian_args_for_trace(args, trace_id)
                peak_df, _fit_df, overlay = fit_bigaussian_trace(
                    analysis_trace, trace_id, source, **fit_args
                )
                threshold_text = (
                    f", prominence threshold "
                    f"{_fit_df.iloc[0]['prominence_threshold']:.4g}"
                )
                overlay_x = overlay["x"]
                plot_item.plot(
                    overlay_x,
                    overlay["baseline"],
                    pen=pg.mkPen("b", width=2, style=Qt.PenStyle.DashLine),
                    name="Fitted baseline",
                )
                plot_item.plot(
                    overlay_x,
                    overlay["reconstructed"],
                    pen=pg.mkPen("r", width=2),
                    name="Bi-Gaussian reconstruction",
                )
            else:
                offset = trace_cut_start(self.parent.metadata_df, trace_id)
                analysis_trace = trace[offset:].copy()
                peak_df = self.run_findpeaks(analysis_trace, args, trace_id, source)
                if self.run_peakwidth_checkbox.isChecked():
                    peak_df = self.apply_custom_peak_limits(peak_df, analysis_trace)
                peak_df = normalize_peak_df(peak_df, self.parent.metadata_df)
                peak_df = normalize_peak_df(peak_df.drop(columns=list(ORDINARY_COORDINATE_COLUMNS)))

            peak_count = len(peak_df)
            colors = peak_colors(peak_count)
            for number, (_, peak) in enumerate(peak_df.iterrows()):
                if is_bigaussian_preview:
                    left, right = bigaussian_display_bounds(
                        peak, _fit_df.iloc[-1]
                    )
                else:
                    left = max(0, int(peak["l_index_abs"]))
                    right = min(
                        len(trace) - 1,
                        int(peak["r_index_abs"]),
                    )
                if right <= left:
                    continue
                x_values = np.arange(left, right + 1)
                if is_bigaussian_preview:
                    overlay_indices = x_values - int(overlay_x[0])
                    y_bottom = overlay["reconstructed"][overlay_indices]
                    y_top = overlay["baseline"][overlay_indices]
                else:
                    y_bottom = trace[left : right + 1]
                    y_top = np.interp(
                        x_values,
                        [left, right],
                        [y_bottom[0], y_bottom[-1]],
                    )
                bottom_curve = pg.PlotDataItem(x_values, y_bottom)
                top_curve = pg.PlotDataItem(x_values, y_top)
                color = tuple(int(round(channel * 255)) for channel in colors[number])
                plot_item.addItem(
                    pg.FillBetweenItem(
                        bottom_curve,
                        top_curve,
                        brush=pg.mkBrush(color),
                    )
                )

            plot_item.setTitle(
                f"Peak preview — event {trace_id}: {peak_count} peak(s)"
                f"{threshold_text}"
            )
            plot_item.autoRange()
        except Exception as exc:
            QMessageBox.warning(self, "Preview failed", str(exc))

    def trial_on_current_trace(self):
        self.update_preview_trace(run_trial=True)

    def toggle_algorithm_parameters(self):
        is_bigaussian = self.filetype_dropdown.currentText() == "Bi-Gaussian fit"
        expanded = not getattr(self, "algorithm_parameters_expanded", False)
        self.algorithm_parameters_expanded = expanded
        if is_bigaussian:
            layout = self.bigaussian_widget.layout()
            for row in range(3, layout.rowCount()):
                for column in range(2):
                    item = layout.itemAtPosition(row, column)
                    if (
                        item
                        and item.widget()
                        and not item.widget().property("alwaysVisible")
                    ):
                        item.widget().setVisible(expanded)
        else:
            self.algorithm_more_widget.setVisible(expanded)
        self.algorithm_more_button.setText(
            "▲ Fewer parameters" if expanded else "▼ More parameters"
        )

    def on_algorithm_changed(self, name):
        """Switch between the detector-specific parameter panels."""
        is_bigaussian = name == "Bi-Gaussian fit"
        self.algorithm = fit_bigaussian_trace if is_bigaussian else find_peaks
        for widget in self.scipy_parameter_widgets:
            widget.setVisible(not is_bigaussian)
        self.algorithm_more_widget.setVisible(False)
        self.bigaussian_widget.setVisible(is_bigaussian)
        self.peakwidth_group.setEnabled(not is_bigaussian)
        self.algorithm_parameters_expanded = False
        if is_bigaussian:
            layout = self.bigaussian_widget.layout()
            for row in range(3, layout.rowCount()):
                for column in range(2):
                    item = layout.itemAtPosition(row, column)
                    if (
                        item
                        and item.widget()
                        and not item.widget().property("alwaysVisible")
                    ):
                        item.widget().setVisible(False)
        self.update_preview_trace()

    def toggle_peakwidth_parameters(self):
        expanded = not self.peakwidth_more_widget.isVisible()
        self.peakwidth_more_widget.setVisible(expanded)
        self.peakwidth_more_button.setText(
            "▲ Fewer parameters" if expanded else "▼ More parameters"
        )

    def show_parameter_explanation(self):
        """Explain peak detection and peak-width settings in simple language."""
        if self.filetype_dropdown.currentText() == "Bi-Gaussian fit":
            QMessageBox.information(
                self,
                "Bi-Gaussian parameters",
                "Noise threshold multiplier controls how many noise standard "
                "deviations a candidate must exceed. Minimum peak distance "
                "prevents one broad feature being detected repeatedly. Maximum "
                "fitted peaks keeps only the strongest candidates. Peak window "
                "expansion widens both the fitted region and the region excluded "
                "from the baseline regression; increase it when broad tails are "
                "pulling the baseline toward the peaks.\n\n"
                "More parameters includes an absolute prominence override, the "
                "peak-width measurement level, down/up polarity, and automatic, "
                "full-trace, or metadata event-boundary core selection. Start and "
                "end insets shorten the metadata event window from each side.",
            )
            return
        text = (
            "SCIPY PEAK DETECTION\n\n"
            "Prominence\n"
            "How far a peak must stand out from the signal around it. Increasing it "
            "removes small bumps and keeps clearer peaks. Sensible range: 0.01-0.5; "
            "0.05-0.15 is a useful starting range.\n\n"
            "Width\n"
            "Minimum peak width in data points. Increase it to ignore narrow spikes; "
            "decrease it to retain short peaks. Sensible range: 1-50; default 5.\n\n"
            "Height\n"
            "Minimum peak height after the trace is inverted. Increase it to keep only "
            "deeper events. Sensible values depend on signal scale; start near 0.1.\n\n"
            "Threshold\n"
            "Required vertical difference from neighbouring points. Use None normally, "
            "or a small positive value to reject locally flat peaks.\n\n"
            "Distance\n"
            "Minimum gap between peaks in points. Closer peaks are merged by keeping "
            "the stronger one. Use None or roughly the shortest expected peak spacing.\n\n"
            "wlen\n"
            "Window used to measure prominence. Use None for the whole trace, or an odd "
            "number wider than a typical peak to make the measurement more local.\n\n"
            "Relative height\n"
            "Level used by SciPy to measure width. Range: 0-1; 0.5 measures near "
            "half-prominence, while larger values produce wider measurements.\n\n"
            "Plateau size\n"
            "Allowed length of a flat peak top. Usually use None; set a point range only "
            "when flat-topped peaks should be selected.\n\n"
            "CUSTOM PEAK-WIDTH CALCULATION\n\n"
            "Run Max' peakwidth\n"
            "Enables the custom boundary search after SciPy finds each peak. Turn it off "
            "to keep SciPy's original left and right width positions.\n\n"
            "Recalculate if larger than\n"
            "Widths above this many points are recalculated with a wider search. "
            "Sensible range: 50-300; default 100.\n\n"
            "Maximum steps\n"
            "Maximum distance searched from a peak for each boundary. Increase it for "
            "wide peaks, at the cost of more computation. Sensible range: 10-100.\n\n"
            "Number of strides\n"
            "How many consecutive gradient checks confirm a boundary. Increase it for "
            "smoother, wider boundaries. Sensible range: 1-10; default 2.\n\n"
            "Smoothing\n"
            "Amount of smoothing used during the boundary search. Increase it for noisy "
            "traces, but large values can hide short features. Sensible range: 1-15.\n\n"
            "Duplicate peak tolerance\n"
            "Peaks closer than this many points are treated as duplicates. Increase it "
            "to merge nearby detections. Sensible range: 1-50; default 10."
        )
        algorithm_marker = "SCIPY PEAK DETECTION\n\n"
        peakwidth_marker = "CUSTOM PEAK-WIDTH CALCULATION\n\n"
        algorithm_text, peakwidth_text = text.split(peakwidth_marker, maxsplit=1)
        algorithm_text = algorithm_text.removeprefix(algorithm_marker)

        dialog = QDialog(self)
        dialog.setWindowTitle("Peak parameter explanation")
        dialog.resize(950, 600)
        dialog_layout = QGridLayout(dialog)

        explanation_columns = (
            ("SciPy peak detection", algorithm_text),
            ("Custom peak-width calculation", peakwidth_text),
        )
        for column, (title, explanation) in enumerate(explanation_columns):
            group = QGroupBox(title)
            group_layout = QVBoxLayout(group)

            explanation_label = QLabel(explanation)
            explanation_label.setWordWrap(True)
            explanation_label.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
            )
            explanation_label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )

            scroll_area = QScrollArea()
            scroll_area.setWidgetResizable(True)
            scroll_area.setFrameShape(QScrollArea.Shape.NoFrame)
            scroll_area.setWidget(explanation_label)
            group_layout.addWidget(scroll_area)

            dialog_layout.addWidget(group, 0, column)
            dialog_layout.setColumnStretch(column, 1)

        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.accept)
        dialog_layout.addWidget(close_button, 1, 0, 1, 2)
        dialog.exec()

    def get_args(self):
        sig = inspect.signature(self.algorithm)
        all_args = []
        for name, param in sig.parameters.items():
            all_args.append(
                (name, param.default)
                if param.default is not inspect.Parameter.empty
                else (name, None)
            )
        # remove x from arguments
        all_args = all_args[1:]
        return all_args

    def get_algorithm_arguments(self):
        """Read the currently visible and advanced SciPy parameter fields."""
        if self.filetype_dropdown.currentText() == "Bi-Gaussian fit":
            args = {}
            integer_names = {
                "distance",
                "n_peaks",
                "edge_smooth_kernel",
                "start_inset",
                "end_inset",
            }
            for name, widget in self.bigaussian_inputs.items():
                if isinstance(widget, QComboBox):
                    value = widget.currentData()
                elif isinstance(widget, QCheckBox):
                    value = widget.isChecked()
                else:
                    value = widget.text().strip()
                    if not value or value.lower() == "none":
                        value = None
                    else:
                        value = int(value) if name in integer_names else float(value)
                args[name] = value
            max_peaks = self.maxpeak_input.text().strip()
            args["n_peaks"] = (
                None if not max_peaks or max_peaks.lower() == "none" else int(max_peaks)
            )
            return args
        args = {}
        for arg, default in self.args:
            arg_input = self.findChild(QLineEdit, arg)
            if arg_input is None:
                args[arg] = default
                continue
            value = arg_input.text()
            try:
                value = float(value)
            except ValueError:
                pass
            if value == "None":
                value = None
            args[arg] = value
        return args

    def bigaussian_args_for_trace(self, args, trace_id):
        """Add event boundaries required by the event-window core mode."""
        args = args.copy()
        args["sample_rate_khz"] = self.parent.parent.sample_rate_khz
        args["event_start"] = self.parent.metadata_df.at[trace_id, "start"]
        args["event_end"] = self.parent.metadata_df.at[trace_id, "stop"]
        return args

    def run_analysis(self):
        args = self.get_algorithm_arguments()
        self.parent.peak_plot_slope = self.algorithm != find_peaks
        self.parent.peak_anchor_amplitude = bool(args.get("anchor_amplitude", False))
        self.parent.peak_fit_parameters = (
            bigaussian_parameters(args) if self.algorithm != find_peaks else {}
        )

        print(args)
        # run algorithm
        if self.selection_dropdown.currentText() == "Current Category":
            # get categories of dataframe
            c = self.parent.current_category
            indices = self.parent.metadata_df[
                self.parent.metadata_df["category"] == c
            ].index
        elif self.selection_dropdown.currentText() == "Selected events":
            indices = self.parent.parent.selected
        elif self.selection_dropdown.currentText() == "All events":
            indices = self.parent.metadata_df[
                self.parent.metadata_df["category"] != 11
            ].index
        indices = [int(index) for index in indices]
        if not indices:
            QMessageBox.warning(self, "No events", "No events were selected.")
            return

        dataset = self.traces_dropdown.currentData()
        try:
            traces = self.load_selected_trace_source(dataset, indices)
        except (
            AttributeError,
            FileNotFoundError,
            ValueError,
            tb.NoSuchNodeError,
        ) as exc:
            QMessageBox.warning(
                self, "Unable to load events", f"Could not load {dataset}: {exc}"
            )
            return
        peak_frames = []
        fit_frames = []
        processed_trace_ids = []

        # Create and configure progress dialog
        progress = QProgressDialog(
            "Analyzing peaks...", "Cancel", 0, len(indices), self
        )
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)  # Show immediately
        progress.setValue(0)

        # Track if user cancelled
        cancelled = False

        for n, i in enumerate(indices):
            # Update progress dialog
            progress.setValue(n)
            progress.setLabelText(f"Processing trace {n+1} of {len(indices)} (ID: {i})")

            # Process events to update the dialog and check for cancellation
            QApplication.processEvents()

            # Check if user cancelled
            if progress.wasCanceled():
                cancelled = True
                break

            trace_name = f"trace_{i}"
            if trace_name not in traces:
                print(f"Skipping missing trace {i} in {dataset}")
                continue
            full_trace = np.asarray(traces[trace_name], dtype=float).copy()
            try:
                if self.algorithm == find_peaks:
                    offset = trace_cut_start(self.parent.metadata_df, i)
                    if offset >= len(full_trace):
                        print(f"Skipping trace {i}: cut_start {offset} is outside the trace")
                        continue
                    trace = full_trace[offset:].copy()
                    trace_peak_df = self.run_findpeaks(trace, args, i, dataset)
                    if self.run_peakwidth_checkbox.isChecked():
                        trace_peak_df = self.apply_custom_peak_limits(
                            trace_peak_df, trace
                        )
                    trace_peak_df = normalize_peak_df(trace_peak_df, self.parent.metadata_df)
                    trace_peak_df = normalize_peak_df(
                        trace_peak_df.drop(columns=list(ORDINARY_COORDINATE_COLUMNS))
                    )
                else:
                    fit_args = self.bigaussian_args_for_trace(args, i)
                    trace_peak_df, trace_fit_df, _overlay = fit_bigaussian_trace(
                        full_trace, i, dataset, **fit_args
                    )
                    trace_peak_df = normalize_peak_df(trace_peak_df)
                    fit_frames.append(trace_fit_df)
                if trace_peak_df.empty:
                    print(f"No peaks found in trace {i}")
                peak_frames.append(trace_peak_df)
                processed_trace_ids.append(i)
            except Exception as exc:
                print(f"Skipping trace {i}: peak analysis failed: {exc}")
                continue

        # Close progress dialog
        progress.setValue(len(indices))
        progress.close()

        # If user cancelled, don't proceed with saving
        if cancelled:
            print("Peak analysis cancelled by user.")
            return
        df = (
            pd.concat(peak_frames, ignore_index=True)
            if peak_frames
            else pd.DataFrame(columns=(
                PEAK_COLUMNS if self.algorithm == find_peaks else BIGAUSSIAN_PEAK_COLUMNS
            ))
        )
        df.attrs["fit_parameters"] = copy.deepcopy(
            self.parent.peak_fit_parameters
        )
        self.new_peak_fit_df = (
            pd.concat(fit_frames, ignore_index=True)
            if fit_frames
            else pd.DataFrame(columns=BIGAUSSIAN_FIT_COLUMNS)
        )
        self.processed_trace_ids = processed_trace_ids
        if hasattr(self.parent, "peak_df"):
            # open saving/appending prompt
            self.prompt_peak_df(df)
        else:
            self.parent.peak_df = df
            self.parent.peak_fit_df = self.new_peak_fit_df
            self.parent.parent.save_peak_df(object=self)
        if hasattr(self.parent, "peak_df"):
            self.parent.peak_df.attrs["fit_parameters"] = copy.deepcopy(
                self.parent.peak_fit_parameters
            )
        # Return a successful dialog result so Tab 3 enables and redraws the
        # peak overlay. QDialog.close() reports a rejected result instead.
        self.accept()

    def check_interpeakdistance(self, peaks, properties):
        # check if peaks are too close to each other
        # get value from textfield
        duplicate_tolerance = self.duplicate_tolerance_input.text().strip()
        if duplicate_tolerance.isdigit():
            duplicate_tolerance = int(duplicate_tolerance)
            if len(peaks) > 1:
                for n in range(len(peaks) - 1, 0, -1):  # Iterate backwards
                    if peaks[n] - peaks[n - 1] < duplicate_tolerance:
                        old_size = len(peaks)
                        peaks = np.delete(peaks, n - 1)
                        for name, values in properties.items():
                            if len(values) == old_size:
                                properties[name] = np.delete(values, n - 1)
        return peaks, properties

    def check_peakwidth(self, peaks, properties, trace):
        maxwidth = self.maxpeakwidth_input.text().strip()
        if maxwidth.isdigit():
            maxwidth = int(maxwidth)
            for n, peak in enumerate(peaks):
                if (
                    abs(properties["right_ips"][n] - properties["left_ips"][n])
                    > maxwidth
                ):
                    left, right = self.find_peak_lims(
                        trace, peak, mode="both", maxstepsfactor=2
                    )
                    properties["left_ips"][n] = left
                    properties["right_ips"][n] = right
        return peaks, properties

    @staticmethod
    def build_peak_df(peaks, properties, trace_id, dataset, algorithm_name):
        """Build local detector results before publishing absolute coordinates.

        A future detector only needs to provide peak positions plus property
        arrays.  Missing optional properties are represented by NaN rather than
        changing the column order.
        """
        peaks = np.asarray(peaks)
        size = len(peaks)

        def property_values(name):
            values = properties.get(name)
            if values is None:
                return np.full(size, np.nan)
            values = np.asarray(values)
            if len(values) != size:
                raise ValueError(
                    f"Peak property {name!r} has {len(values)} values for "
                    f"{size} peaks"
                )
            return values

        return normalize_peak_df(pd.DataFrame(
            {
                "trace_id": np.full(size, trace_id),
                "peak_id": np.arange(size),
                "peak_position": peaks,
                "peak_heights": property_values("peak_heights"),
                "prominences": property_values("prominences"),
                "left_index": property_values("left_ips"),
                "right_index": property_values("right_ips"),
                "integral (fC)": property_values("integral (fC)"),
                "Dataset": np.full(size, dataset, dtype=object),
                "edit_status": np.full(size, algorithm_name, dtype=object),
            },
            columns=LEGACY_PEAK_COLUMNS,
        ))

    def select_peaks(self, peak_df):
        """Select the strongest peaks, then number them from left to right."""
        if peak_df.empty:
            return peak_df.copy()

        try:
            n_maxpeak = int(self.maxpeak_input.text())
        except ValueError:
            n_maxpeak = len(peak_df)
        n_maxpeak = min(max(n_maxpeak, 0), len(peak_df))

        metric = None
        for column in ("prominences", "peak_heights"):
            values = pd.to_numeric(peak_df[column], errors="coerce")
            if values.notna().any() and values.fillna(0).ne(0).any():
                metric = values
                break

        if metric is None:
            selected = peak_df.iloc[:n_maxpeak].copy()
        else:
            selected = peak_df.loc[metric.nlargest(n_maxpeak).index].copy()

        selected.sort_values("peak_position", inplace=True, ignore_index=True)
        selected["peak_id"] = np.arange(len(selected))
        return selected

    def apply_custom_peak_limits(self, peak_df, trace):
        """Refine boundaries and integrals using named DataFrame columns."""
        peak_df = peak_df.copy()
        for row_index, peak in peak_df.iterrows():
            old_left = peak["left_index"]
            old_right = peak["right_index"]
            left = self.find_peak_lims(trace, old_left, mode="left")
            right = self.find_peak_lims(trace, old_right, mode="right")
            if abs(left - old_left) < 150 and abs(right - old_right) < 150:
                peak_df.at[row_index, "left_index"] = left
                peak_df.at[row_index, "right_index"] = right
            left_index = int(peak_df.at[row_index, "left_index"])
            right_index = int(peak_df.at[row_index, "right_index"])
            peak_df.at[row_index, "integral (fC)"] = misc.calc_integral(
                -trace[left_index:right_index],
                misc.us_per_sample(self.parent.parent.sample_rate_khz),
            )
        return peak_df

    def run_findpeaks(self, trace, args, i, dataset, printpeaks=False):
        trace *= -1
        peaks, properties = find_peaks(trace, **args)
        if printpeaks:
            print(peaks)
            print(properties["peak_heights"])
            print(properties["prominences"])
        # delete peaks if they are too close to each other - i.e. for every peak,
        # check if the previous peak is within 10 points of the current peak, and if so
        # delete it
        peaks, properties = self.check_interpeakdistance(peaks, properties)
        # check if peaks are too wide
        peaks, properties = self.check_peakwidth(peaks, properties, trace)
        peaks = np.array(peaks)
        # get integrals of peaks
        # add integrals to properties
        properties.setdefault("integral (fC)", [])
        for n_peak, p in enumerate(peaks):
            # get left and right index of peak
            # offset = self.parent.metadata_df.at[i, "cut_start"]
            left_index = int(properties["left_ips"][n_peak])
            right_index = int(properties["right_ips"][n_peak])
            # calculate integral of peak
            integral = misc.calc_integral(
                -trace[left_index:right_index],
                misc.us_per_sample(self.parent.parent.sample_rate_khz),
            )
            # add integral to properties
            properties["integral (fC)"].append(integral)
        peak_df = self.build_peak_df(
            peaks,
            properties,
            trace_id=i,
            dataset=dataset,
            algorithm_name="scipy.find_peaks",
        )
        return self.select_peaks(peak_df)

    def find_peak_lims(self, dt0, peak_loc, mode="both", maxstepsfactor=1):
        strikes_total = 0
        lftdlt = 0
        lftlim = None
        lgrad = 0

        rgtdlt = 0
        rgtlim = None
        rgrad = 0
        if mode == "both":
            rgtdone = False
            lftdone = False
        elif mode == "left":
            rgtdone = True
            lftdone = False
        elif mode == "right":
            rgtdone = False
            lftdone = True
        else:
            self.parent.warning("Invalid peak limit mode. Defaulting to 'both'.")
            rgtdone = False
            lftdone = False
        peak_loc = int(peak_loc)

        # First find left limit
        # get values from textboxes
        peakwidth_tolerance = self.peakwidth_tolerance_input.text().strip()
        peakwidth_smoothing = self.peakwidth_smoothing_input.text().strip()
        peakwidth_maxsteps = self.peakwidth_maxsteps_input.text().strip()

        if not peakwidth_tolerance.isdigit():
            peakwidth_tolerance = 2
            self.parent.warning("Peakwidth tolerance must be an integer. Defaulting to 2.")
        else:
            peakwidth_tolerance = int(peakwidth_tolerance)
        if not peakwidth_smoothing.isdigit():
            peakwidth_smoothing = 5
            self.parent.warning("Peakwidth smoothing must be an integer. Defaulting to 5.")
        else:
            peakwidth_smoothing = int(peakwidth_smoothing)

        if not peakwidth_maxsteps.isdigit():
            peakwidth_maxsteps = None
            self.parent.warning("Peakwidth maxsteps must be an integer. Defaulting to None.")
        else:
            peakwidth_maxsteps = int(peakwidth_maxsteps) * maxstepsfactor
        # perform smoothing
        dt = scipy.ndimage.gaussian_filter(dt0, sigma=peakwidth_smoothing)
        strikes = peakwidth_tolerance
        while not lftdone:
            lftdlt += 1
            if peak_loc - lftdlt <= 0:
                lftlim = 0
                lftdone = True
            else:
                lgradnew = (dt[peak_loc - lftdlt] - dt[peak_loc - lftdlt + 1]) / np.abs(
                    (dt[peak_loc - lftdlt] - dt[peak_loc - lftdlt + 1])
                )
                if lgradnew * lgrad < 0:
                    strikes_total += 1
                    if strikes_total >= strikes:
                        lftlim = peak_loc - lftdlt + 1 + strikes_total
                        lftdone = True
                else:
                    strikes_total = 0
                    lgrad = lgradnew

        strikes_total = 0

        # Finding right limit
        while not rgtdone:
            rgtdlt += 1
            if peak_loc + rgtdlt > (len(dt) - 1):
                rgtlim = len(dt) - 1
                rgtdone = True
            else:
                rgradnew = (dt[peak_loc + rgtdlt] - dt[peak_loc + rgtdlt - 1]) / np.abs(
                    (dt[peak_loc + rgtdlt] - dt[peak_loc + rgtdlt - 1])
                )
                if rgradnew * rgrad < 0:
                    strikes_total += 1
                    if strikes_total >= strikes:
                        rgtlim = peak_loc + rgtdlt - 1 - strikes_total
                        rgtdone = True
                else:
                    strikes_total = 0
                    rgrad = rgradnew
        # check if peakwidth is an integer
        if isinstance(peakwidth_maxsteps, int):
            if mode == "both" or mode == "left":
                if np.abs(lftlim - peak_loc) > int(peakwidth_maxsteps):
                    lftlim = peak_loc - int(peakwidth_maxsteps)
            if mode == "both" or mode == "right":
                if np.abs(rgtlim - peak_loc) > int(peakwidth_maxsteps):
                    rgtlim = peak_loc + int(peakwidth_maxsteps)
        if lftlim == 0:
            lftlim = 5
        if mode == "both":
            return lftlim, rgtlim
        elif mode == "left":
            return lftlim
        elif mode == "right":
            return rgtlim

    def prompt_peak_df(self, new_df):
        # Create a message box
        # check if dataframes have the same columns
        self.parent.peak_df = normalize_peak_df(self.parent.peak_df, self.parent.metadata_df)
        new_df = normalize_peak_df(new_df, self.parent.metadata_df)
        msg_box = QMessageBox()
        msg_box.setWindowTitle("Found existing peak_dataframe")
        # Coordinate fields differ between ordinary, fitted and legacy tables.
        columns = [
            "trace_id",
            "peak_id",
            "peak_heights",
            "integral (fC)",
        ]
        dfcols = new_df.columns.tolist()
        parentcols = self.parent.peak_df.columns.tolist()
        # check that all columns are in the new_df
        check_columns1 = all([col in dfcols for col in columns])
        # check that all columns are in the old_df
        check_columns2 = all([col in parentcols for col in columns])

        if not check_columns1 or not check_columns2:
            msg_box.setText(
                "How would you like to proceed? \n Merging of dataframes not possible due to central missing columns"
            )
            discard_button = msg_box.addButton(
                "Overwrite old", QMessageBox.ButtonRole.ActionRole
            )
            replace_button = msg_box.addButton(
                "Keep old (choose different name)", QMessageBox.ButtonRole.ActionRole
            )
            reduced = True
        else:
            if len(dfcols) == len(parentcols) and (dfcols == parentcols):
                msg_box.setText("How would you like to proceed?")
            else:
                msg_box.setText(
                    "How would you like to proceed? \n Columns inconsistent, but merging is possible"
                )
            # Add custom buttons
            keep_button = msg_box.addButton(
                "Merge dataframes \n (overwrite indices if duplicate)",
                QMessageBox.ButtonRole.ActionRole,
            )
            keep2_button = msg_box.addButton(
                "Merge dataframes \n (keep old indices if duplicate)",
                QMessageBox.ButtonRole.ActionRole,
            )
            discard_button = msg_box.addButton(
                "Discard old", QMessageBox.ButtonRole.ActionRole
            )
            replace_button = msg_box.addButton(
                "Keep old (choose different name)", QMessageBox.ButtonRole.ActionRole
            )
            reduced = False
        # Show the message box and wait for the user's response
        msg_box.exec()
        # Action: Discard old DataFrame
        if msg_box.clickedButton() == discard_button:
            self.parent.peak_df = new_df
            self.parent.peak_fit_df = self.new_peak_fit_df.copy()
            self.parent.parent.save_peak_df(object=self, name="old")
            print("Old DataFrame discarded. New DataFrame is now active.")
        # Action: Save old DataFrame and replace
        elif msg_box.clickedButton() == replace_button:
            # Save old DataFrame with a timestamp
            # open promt for filename with default text
            self.parent.peak_df = new_df
            self.parent.peak_fit_df = self.new_peak_fit_df.copy()
            self.parent.parent.save_peak_df(object=self)
            # Replace old with new
            print("New DataFrame is now active.")
        if not reduced:
            # Action: Merge and overwrite duplicates
            if msg_box.clickedButton() == keep_button:
                # Remove duplicates from the old DataFrame
                indices = new_df["trace_id"].unique()
                self.parent.peak_df = self.parent.peak_df[
                    ~self.parent.peak_df["trace_id"].isin(indices)
                ]
                # Concatenate new data
                self.parent.peak_df = pd.concat(
                    [self.parent.peak_df, new_df], ignore_index=True, join="outer"
                )
                # sort by trace_id and peak_id
                self.parent.peak_df.sort_values(
                    by=["trace_id", "peak_id"], ignore_index=True, inplace=True
                )
                old_fit_df = getattr(
                    self.parent,
                    "peak_fit_df",
                    pd.DataFrame(columns=BIGAUSSIAN_FIT_COLUMNS),
                )
                old_fit_df = old_fit_df[
                    ~old_fit_df["trace_id"].isin(self.processed_trace_ids)
                ]
                self.parent.peak_fit_df = pd.concat(
                    [old_fit_df, self.new_peak_fit_df], ignore_index=True
                )
                self.parent.parent.save_peak_df(object=self, name="old")
                print("Merged dataframes (overwritten duplicates).")

            # Action: Merge but keep old duplicates
            elif msg_box.clickedButton() == keep2_button:
                # Keep old duplicates by filtering out new ones that already exist
                indices = self.parent.peak_df["trace_id"].unique()
                new_df = new_df[~new_df["trace_id"].isin(indices)]
                # Concatenate only new non-duplicate data
                self.parent.peak_df = pd.concat(
                    [self.parent.peak_df, new_df], ignore_index=True, join="outer"
                )
                # sort by trace_id and peak_id
                self.parent.peak_df.sort_values(
                    by=["trace_id", "peak_id"], ignore_index=True, inplace=True
                )
                old_fit_df = getattr(
                    self.parent,
                    "peak_fit_df",
                    pd.DataFrame(columns=BIGAUSSIAN_FIT_COLUMNS),
                )
                new_fit_df = self.new_peak_fit_df[
                    ~self.new_peak_fit_df["trace_id"].isin(indices)
                ]
                self.parent.peak_fit_df = pd.concat(
                    [old_fit_df, new_fit_df], ignore_index=True
                )
                self.parent.parent.save_peak_df(object=self, name="old")
                print("Merged dataframes (kept old duplicates).")


class LoadPeaksDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.path = self.parent.parent.hdf_filepath
        # Open the HDF5 file to check for subgroups

    def _read_df(self, df_name):
        """Read all saved peak state before changing the active analysis."""
        with pd.HDFStore(self.path, mode="r") as store:
            raw_df = store[f"/peak_data/{df_name}"]
            if not isinstance(raw_df, pd.DataFrame) or not {
                "trace_id", "peak_id"
            }.issubset(raw_df.columns) or not {
                "peak_position", "peak_position_abs"
            }.intersection(raw_df.columns):
                raise ValueError("Not a peak DataFrame (missing peak identifiers).")
            attributes = load_peak_attributes(store, df_name, raw_df)
            df = normalize_saved_peak_df(
                store, raw_df, getattr(self.parent, "metadata_df", None)
            )
            fit_df = load_peak_fit_df(store, df_name)
        return df, fit_df, attributes

    def run(self, peakbutton=False):
        with tb.open_file(self.path, mode="r") as f:
            subgroups = (
                [name for name in f.root.peak_data._v_children
                 if not name.endswith(PEAK_FIT_SUFFIX)]
                if hasattr(f.root, "peak_data") else []
            )

        # Each entry is independent: extra or unreadable objects must not
        # prevent valid saved peak analyses from being selected.
        self._loaded_frames = {}
        failures = []
        for df_name in subgroups:
            try:
                self._loaded_frames[df_name] = self._read_df(df_name)
            except Exception as exc:
                failures.append(f"{df_name}: {type(exc).__name__}: {exc}")
        if failures:
            print("Skipped peak data entries:\n" + "\n".join(failures))
            if not self._loaded_frames:
                QMessageBox.information(
                    self, "Peak data unavailable",
                    "There are entries in peakdata, but they could not be loaded.",
                )
        if not self._loaded_frames:
            if peakbutton and not failures:
                QMessageBox.warning(
                    self, "No Peak Data", "No peak DataFrames found in peak_data."
                )
            return "Load0"
        if len(self._loaded_frames) == 1:
            self.load_df(next(iter(self._loaded_frames)))
            return "Load1"

        self.setWindowTitle("Load Peaks Data")
        self.setMinimumWidth(400)
        layout = QVBoxLayout(self)
        for df_name, (df, _, _) in self._loaded_frames.items():
            indices = df["trace_id"].dropna().unique()
            most_common_category = "N/A"
            if "category" in df.columns:
                metadata = self.parent.metadata_df
                if "category" in metadata.columns:
                    categories = metadata.loc[
                        metadata.index.isin(indices), "category"
                    ].mode()
                    if not categories.empty:
                        most_common_category = categories.iloc[0]
            button = QPushButton(
                f"{df_name} | Indices: {len(indices)} \n Total Peaks: {len(df)}"
                f" | Most Common Category: {most_common_category}"
            )
            button.clicked.connect(
                lambda checked, name=df_name: self.load_df(name)
            )
            layout.addWidget(button)
        return "Load2"

    def load_df(self, df_name):
        """Load the selected DataFrame and update parent object."""
        try:
            saved = getattr(self, "_loaded_frames", {})
            df, fit_df, attributes = (
                saved[df_name] if df_name in saved else self._read_df(df_name)
            )
        except Exception as exc:
            QMessageBox.warning(
                self, "Could Not Load Peak Data",
                f"{df_name}: {type(exc).__name__}: {exc}",
            )
            return False
        self.parent.peak_df = df
        self.parent.peak_fit_df = fit_df
        self.parent.peak_plot_slope = attributes["plot_slope"]
        self.parent.peak_anchor_amplitude = attributes["anchor_amplitude"]
        self.parent.peak_fit_parameters = attributes["fit_parameters"]
        self.parent.peak_df.attrs["fit_parameters"] = copy.deepcopy(
            attributes["fit_parameters"]
        )
        self.parent.peak_df_name = df_name
        print(f"Loaded peak DataFrame: {df_name}")
        QMessageBox.information(self, "Loaded", f"Loaded peak DataFrame: {df_name}")
        self.accept()
        return True

    def check_for_and_add_new_columns(self):
        """Use the shared, idempotent ordinary-coordinate migration."""
        self.parent.peak_df = normalize_peak_df(
            self.parent.peak_df, self.parent.metadata_df
        )

# ---------------------------------------------------------------------------
# Bi-Gaussian peak detection and baseline fitting
# ---------------------------------------------------------------------------

def _bigaussian_noise_std(y):
    if pywt is not None:
        detail = pywt.wavedec(y, "db4", level=1)[-1]
    else:
        detail = np.diff(y) / np.sqrt(2.0)
    sigma = np.nanmedian(np.abs(detail)) / 0.6745
    return float(sigma) if np.isfinite(sigma) else 0.0


def _bigaussian_shape(x, center, sigma_left, sigma_right):
    sigma = np.where(x < center, sigma_left, sigma_right)
    return np.exp(-0.5 * ((x - center) / sigma) ** 2)


def _extend_bigaussian_paint_window(
    model,
    popt,
    x,
    baseline_fn,
    left,
    right,
    cap_left,
    cap_right,
    tolerance,
    max_extend=5000,
):
    """Extend a fitted curve until it smoothly meets the fitted baseline."""
    paint_left, paint_right = left, right
    steps = 0
    while paint_left > cap_left and steps < max_extend:
        candidate = paint_left - 1
        deviation = model(np.array([x[candidate]]), *popt)[0] - baseline_fn(
            x[candidate]
        )
        if abs(deviation) < tolerance:
            break
        paint_left = candidate
        steps += 1
    steps = 0
    while paint_right < cap_right and steps < max_extend:
        deviation = model(np.array([x[paint_right]]), *popt)[0] - baseline_fn(
            x[paint_right]
        )
        if abs(deviation) < tolerance:
            break
        paint_right += 1
        steps += 1
    return max(paint_left, 0), min(paint_right, len(x))


def find_bigaussian_core_segment(y, polarity="down", smooth_kernel=15):
    n = len(y)
    if n < 3:
        return 0, max(n - 1, 0)
    kernel = min(max(1, int(smooth_kernel) | 1), n if n % 2 else n - 1)
    smooth = medfilt(y, kernel_size=kernel)
    edge_n = min(max(int(n * 0.05), 3), max(n // 2 - 1, 1))
    open_level = np.median(np.r_[smooth[:edge_n], smooth[-edge_n:]])
    middle = smooth[edge_n:-edge_n]
    core_level = np.median(middle) if len(middle) else np.median(smooth)
    crossing = open_level + 0.5 * (core_level - open_level)
    mask = smooth <= crossing if polarity == "down" else smooth >= crossing
    indices = np.flatnonzero(mask)
    return (int(indices[0]), int(indices[-1])) if len(indices) else (0, n - 1)


def fit_bigaussian_trace(
    y,
    trace_id,
    dataset,
    n_peaks=None,
    prominence=None,
    prominence_scale=4.0,
    distance=None,
    rel_height=0.5,
    window_scale=2.0,
    polarity="down",
    core_mode="Auto",
    event_start=None,
    event_end=None,
    start_inset=10,
    end_inset=10,
    edge_smooth_kernel=15,
    fit_method="curve_fit",
    anchor_amplitude=False,
    peak_positions=None,
    core_bounds=None,
    baseline_override=None,
    sample_rate_khz=1000.0,
):
    """Fit one trace and return peak rows, one event-fit row, and overlay data."""
    y = np.asarray(y, dtype=float)
    finite = np.flatnonzero(np.isfinite(y))
    if len(finite) < 5:
        raise ValueError("Fewer than five finite samples")
    valid_start, valid_end = int(finite[0]), int(finite[-1])
    clean = y[valid_start : valid_end + 1].copy()
    bad = ~np.isfinite(clean)
    if bad.any():
        good = np.flatnonzero(~bad)
        clean[bad] = np.interp(np.flatnonzero(bad), good, clean[good])

    if core_bounds is not None:
        local_start = int(round(core_bounds[0])) - valid_start
        local_end = int(round(core_bounds[1])) - valid_start
    elif core_mode == "Auto":
        local_start, local_end = find_bigaussian_core_segment(
            clean, polarity=polarity, smooth_kernel=edge_smooth_kernel
        )
    elif core_mode == "Event start/stop":
        if event_start is None or event_end is None:
            raise ValueError("Event limit metadata is unavailable")
        local_start = int(event_start) + int(start_inset) - valid_start
        local_end = int(event_end) - int(end_inset) - valid_start
    else:
        local_start, local_end = 0, len(clean) - 1
    local_start = max(0, local_start)
    local_end = min(len(clean) - 1, local_end)
    if local_end - local_start < 4:
        raise ValueError("Core segment is too short")

    core = clean[local_start : local_end + 1]
    x = np.arange(len(core), dtype=float)
    baseline_level = float(np.median(core))
    signal = baseline_level - core if polarity == "down" else core - baseline_level
    sigma_noise = _bigaussian_noise_std(core)
    threshold = (
        float(prominence)
        if prominence is not None
        else max(float(prominence_scale) * sigma_noise, np.finfo(float).eps)
    )
    separation = max(int(distance or max(len(core) * 0.02, 1)), 1)
    if peak_positions is None:
        found, properties = find_peaks(
            signal, prominence=threshold, distance=separation
        )
    else:
        # Explicit seeds use full-trace coordinates. Tab 4 supplies them when
        # adding a peak so the entire event remains one coherent fit.
        core_origin = valid_start + local_start
        requested = sorted(
            {
                int(round(position)) - core_origin
                for position in peak_positions
                if np.isfinite(position)
                and 0 <= int(round(position)) - core_origin < len(core)
            }
        )
        search_radius = max(2, separation // 2)
        refined = []
        for position in requested:
            search_left = max(0, position - search_radius)
            search_right = min(len(core), position + search_radius + 1)
            refined.append(
                search_left + int(np.argmax(signal[search_left:search_right]))
            )
        found = np.asarray(sorted(set(refined)), dtype=int)
        if len(found):
            from scipy.signal import peak_prominences

            properties = {"prominences": peak_prominences(signal, found)[0]}
        else:
            properties = {"prominences": np.array([], dtype=float)}
    if peak_positions is None and n_peaks is not None and len(found) > int(n_peaks):
        chosen = np.sort(np.argsort(properties["prominences"])[::-1][: int(n_peaks)])
        found = found[chosen]
        properties = {name: values[chosen] for name, values in properties.items()}

    if len(found):
        _, _, left_ips, right_ips = peak_widths(
            signal, found, rel_height=float(rel_height)
        )
        left = np.floor(left_ips).astype(int)
        right = np.ceil(right_ips).astype(int)
        scale = max(float(window_scale), 1.0)
        for index, peak in enumerate(found):
            left_span = peak - left[index]
            right_span = right[index] - peak
            left[index] = max(0, int(np.floor(peak - scale * left_span)))
            right[index] = min(
                len(core) - 1,
                int(np.ceil(peak + scale * right_span)),
            )
        for index in range(len(found) - 1):
            if right[index] >= left[index + 1]:
                midpoint = (found[index] + found[index + 1]) // 2
                right[index] = midpoint
                left[index + 1] = midpoint + 1
    else:
        left = right = np.array([], dtype=int)

    baseline_mask = np.ones(len(core), dtype=bool)
    for lo, hi in zip(left, right):
        baseline_mask[max(lo, 0) : min(hi + 1, len(core))] = False
    if baseline_override is not None:
        slope = float(baseline_override[0])
        global_origin = valid_start + local_start
        intercept = float(baseline_override[1]) + slope * global_origin
    elif baseline_mask.sum() >= 2:
        slope, intercept = np.polyfit(x[baseline_mask], core[baseline_mask], 1)
    else:
        slope, intercept = 0.0, baseline_level
    baseline = slope * x + intercept

    def baseline_fn(values):
        return slope * values + intercept

    reconstructed = baseline.copy()
    peak_rows = []
    sign = -1.0 if polarity == "down" else 1.0

    for peak_id, (peak, lo, hi, peak_prominence) in enumerate(
        zip(found, left, right, properties.get("prominences", []))
    ):
        lo, hi = max(int(lo), 0), min(int(hi) + 1, len(core))
        fit_status, shape_name, popt, model_used = "failed", "", None, None
        if hi - lo >= 4 and fit_method == "curve_fit":
            x_window, y_window = x[lo:hi], core[lo:hi]
            span = max(x_window[-1] - x_window[0], 1.0)
            amplitude = max(abs(signal[peak]), 1e-12)

            def bi_model(values, amplitude, center, sigma_left, sigma_right):
                return (
                    slope * values
                    + intercept
                    + sign
                    * amplitude
                    * _bigaussian_shape(values, center, sigma_left, sigma_right)
                )

            def gaussian_model(values, amplitude, center, sigma):
                return (
                    slope * values
                    + intercept
                    + sign * amplitude * np.exp(-0.5 * ((values - center) / sigma) ** 2)
                )

            minimum_sigma = max(0.01 * span, 0.25)
            attempts = [
                (
                    "bigaussian",
                    bi_model,
                    [amplitude, peak, span / 4, span / 4],
                    (
                        [0, x_window[0], minimum_sigma, minimum_sigma],
                        [np.inf, x_window[-1], span * 3, span * 3],
                    ),
                ),
                (
                    "gaussian(fallback)",
                    gaussian_model,
                    [amplitude, peak, span / 4],
                    (
                        [0, x_window[0], minimum_sigma],
                        [np.inf, x_window[-1], span * 3],
                    ),
                ),
            ]
            for shape_name, model, initial, bounds in attempts:
                try:
                    candidate, _ = curve_fit(
                        model,
                        x_window,
                        y_window,
                        p0=initial,
                        bounds=bounds,
                        maxfev=20000,
                    )
                    if np.all(np.isfinite(candidate)):
                        popt = candidate
                        fit_status = "success"
                        model_used = model
                        break
                except (RuntimeError, ValueError, FloatingPointError):
                    continue

            if popt is not None and anchor_amplitude:
                observed_depth = float(np.max(np.abs(core[lo:hi] - baseline[lo:hi])))
                popt = popt.copy()
                popt[0] = observed_depth

            if popt is not None:
                sigma_right_value = popt[3] if len(popt) == 4 else popt[2]
                natural_extent = 6 * max(popt[2], sigma_right_value)
                extend_cap = max(int(np.ceil(natural_extent)), 10 * (hi - lo), 20)
                cap_left = max(
                    (right[peak_id - 1] + 1) if peak_id > 0 else 0,
                    lo - extend_cap,
                )
                cap_right = min(
                    left[peak_id + 1] if peak_id + 1 < len(found) else len(core),
                    hi + extend_cap,
                )
                tolerance = max(0.01 * sigma_noise, np.finfo(float).eps)
                lo, hi = _extend_bigaussian_paint_window(
                    model_used,
                    popt,
                    x,
                    baseline_fn,
                    lo,
                    hi,
                    cap_left,
                    cap_right,
                    tolerance,
                )
                painted = model_used(x[lo:hi], *popt)
                painted = np.where(np.isfinite(painted), painted, baseline[lo:hi])
                reconstructed[lo:hi] = painted

        amplitude = float(popt[0]) if popt is not None else np.nan
        center = float(popt[1]) if popt is not None else float(peak)
        sigma_left = float(popt[2]) if popt is not None else np.nan
        sigma_right = (
            float(popt[3]) if popt is not None and len(popt) == 4 else sigma_left
        )
        area = (
            bigaussian_full_integral(amplitude, sigma_left, sigma_right)
            * misc.us_per_sample(sample_rate_khz)
            if popt is not None
            else np.nan
        )
        peak_rows.append(
            {
                "trace_id": trace_id,
                "peak_id": peak_id,
                "peak_position": int(peak + valid_start + local_start),
                "peak_heights": amplitude,
                "prominences": float(peak_prominence),
                "left_index": np.nan,
                "right_index": np.nan,
                "integral (fC)": area,
                "Dataset": dataset,
                "edit_status": shape_name if shape_name else "bigaussian",
                "fit_status": fit_status,
                "fit_amplitude": amplitude,
                "fit_center": center + valid_start + local_start,
                "fit_sigma_left": sigma_left,
                "fit_sigma_right": sigma_right,
            }
        )

    global_core_start = valid_start + local_start
    global_core_end = valid_start + local_end
    reconstructed = baseline.copy()
    for peak_row in peak_rows:
        if peak_row["fit_status"] != "success":
            continue
        center_local = float(peak_row["fit_center"]) - global_core_start
        sigma = np.where(
            x < center_local,
            float(peak_row["fit_sigma_left"]),
            float(peak_row["fit_sigma_right"]),
        )
        reconstructed += (
            sign
            * float(peak_row["fit_amplitude"])
            * np.exp(-0.5 * ((x - center_local) / sigma) ** 2)
        )
    fit_row = {
        "trace_id": trace_id,
        "Dataset": dataset,
        "algorithm": "bigaussian.curve_fit",
        "core_start": global_core_start,
        "core_end": global_core_end,
        "baseline_slope": float(slope),
        "baseline_intercept": float(intercept - slope * (valid_start + local_start)),
        "noise_sigma": sigma_noise,
        "prominence_threshold": threshold,
        "distance": separation,
        "polarity": polarity,
        "fit_method": "bigaussian",
        "fit_status": "success",
    }
    overlay_x = np.arange(global_core_start, global_core_end + 1)
    overlay = {
        "x": overlay_x,
        "baseline": (
            fit_row["baseline_slope"] * overlay_x + fit_row["baseline_intercept"]
        ),
        "reconstructed": reconstructed,
    }
    return (
        normalize_peak_df(pd.DataFrame(peak_rows, columns=BIGAUSSIAN_PEAK_COLUMNS)),
        normalize_integer_columns(
            pd.DataFrame([fit_row], columns=BIGAUSSIAN_FIT_COLUMNS), ("trace_id",)
        ),
        overlay,
    )
