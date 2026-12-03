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

"""Tab 0: extract events from raw TDMS/ABF traces before loading them in Tab 1."""

import os
import sys
from datetime import datetime
from copy import deepcopy
from dataclasses import dataclass, field
from functools import wraps

import numpy as np
from nptdms import TdmsFile
from PyQt6.QtCore import Qt, QTimer, QEventLoop, pyqtSlot
from PyQt6.QtGui import QColor, QBrush, QFontMetrics
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QProgressDialog,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QStyle,
    QVBoxLayout,
    QWidget,
)
import pyqtgraph as pg

from .extractor_utils.baseline import MeanEstimator, MorphologicalEstimator, RankEstimator
from .extractor_utils.event_detection import EventExtractor, join_open_events
from .extractor_utils.events import EventManager, EventRules
from .extractor_utils.traces import Trace, TracesManager, traces_manager_from_filelist
from .extractor_utils.live_folder import FolderFile, scan_tdms_folder
from .extractor_utils.abf_reader import (
    abf_available,
    abf_current_channels,
    open_abf,
    trace_sources,
    apply_abf_timing,
)
from .denoise import TraceDenoiser, available_filter_methods
from .extractor_utils.utils import select_tdms_channel

from .flow_layout import FlowLayout, PlotControlsLayout

# Seed the parameter fields from the extractor's own defaults so the GUI and
# the extraction API cannot drift apart.
_DEFAULT_RULES = EventRules([], [])
_DEFAULT_MORPHOLOGICAL = MorphologicalEstimator().get_settings()
_DEFAULT_RANK = RankEstimator().get_settings()
_MORPHOLOGICAL_HELP = MorphologicalEstimator().get_descriptions()
_RANK_HELP = RankEstimator().get_descriptions()
_MEAN_HELP = MeanEstimator().get_descriptions()

MORPHOLOGICAL = "Morphological"
RANK = "Percentile/median"
MEAN = "Mean"
TDMS_FILES = "TDMS (select files)"
TDMS_FOLDER = "TDMS (folder)"
TDMS_FOLDER_TS = "TDMS (folder, JB timestamp)"
ABF_FILES = ".abf"

ACCEPTED_EVENT_COLOR = (87, 227, 137)
REJECTED_EVENT_COLOR = (224, 27, 36)
CURRENT_EVENT_COLOR = (255, 123, 5)

# Event gallery view modes, mapping onto the Event data attributes.
RAW = "Raw"
DOWNSAMPLED = "Downsampled"
BASELINE_CORRECTED = "Baseline corrected"
DENOISED = "Denoised"
DENOISED_DOWNSAMPLED = "Denoised downsampled"

# Parameter entry widths, counted in digits rather than pixels. Fixed so that
# the value a field holds can never widen the layout and push controls
# off-screen, but fixed in characters because a pixel width holds fewer digits
# under a larger default font: Windows lays the GUI out at 9pt and macOS at
# 13pt, so a 60px field that fits a parameter on one clips it on the other.
# Parameters are short numbers; the time increment is the exception, holding a
# value in scientific notation such as -1.234e-06.
_FIELD_CHARS = 7
_WIDE_FIELD_CHARS = 14
# Room for the entry's frame and text margins on top of the digits themselves.
_FIELD_PADDING = 12

# Let the file list shrink to two rows on small screens. Neighbouring panels
# and the splitter can give it more height; this is only its minimum.
_FILE_LIST_MIN_ROWS = 2

# Characters a combo box asks for. Without this a combo demands the width of
# its longest entry, which is how one verbose option sets a minimum width the
# whole window then has to honour. The narrower count is for the combos in the
# rows beside the plots, where the width is worth more than the extra letters.
_COMBO_CHARS = 14
_NARROW_COMBO_CHARS = 10

# Gap used between panels, at the window edge, and inside the bottom panels, so
# the spacing is uniform and the panels stay short enough to leave the plots room.
_LAYOUT_GAP = 6
# Gap between the rows within a panel. A panel whose contents all sit at their
# minimum -- the input list does, because an Ignored policy leaves its preferred
# height out of the panel's own -- has nothing but this between one row and the
# next, so it has to be enough on its own for the rows not to touch.
_PANEL_ROW_GAP = 8

# Keyboard shortcuts, as (keys, what they do), shown in the key controls dialog.
# `keyPressEvent` is what actually implements them; these are only the labels.
_SHORTCUTS = [
    ("q / e", "Previous / next trace"),
    ("\u2190 / \u2192", "Previous / next event"),
    ("r", "Reject / next event"),
    ("a", "Accept / next event"),
    ("f", "Reject trace / next trace"),
    ("v", "Fit plot to trace (trace and event plots)"),
]

# Help for the controls that are neither event rules nor estimator settings, and
# so have nowhere in extractor_utils to be documented.
_TIME_INCREMENT_HELP = (
    "Seconds per raw sample, which every physical quantity downstream is "
    "derived from. The reciprocal of the sample rate."
)
_ESTIMATOR_HELP = (
    "The method used to estimate the baseline for each trace. "
    "See the documentation for each estimator for details. "
    "The percentile/median estimator is the default: it sits on the trace "
    "rather than above it, so boundary refinement finds its edges. The "
    "morphological estimator is under review and may be reworked or removed."
)


@dataclass
class PlottingRun:
    extractor: EventExtractor
    increment: float
    limits: dict
    settings: dict
    start: int
    next_index: int
    end: int
    replace_all: bool
    state: str = "running"
    pause_requested: bool = False
    stop_requested: bool = False
    skip_processed: bool = False
    attempted: int = 0
    completed: int = 0
    event_count: int = 0
    last_index: int | None = None
    last_source: str | None = None
    failures: list = field(default_factory=list)
    previews: list = field(default_factory=list)
    live: bool = False
    live_sources: set = field(default_factory=set)
    attempted_sources: set = field(default_factory=set)


def _file_list_operation(method):
    """Defer polling while an operation can pump Qt events over the file list."""
    @wraps(method)
    def guarded(self, *args, **kwargs):
        self._file_operations += 1
        try:
            return method(self, *args, **kwargs)
        finally:
            self._file_operations -= 1
            if self._folder_refresh_deferred and self._folder_update_safe():
                self._folder_refresh_deferred = False
                QTimer.singleShot(0, self.refresh_selected_folder)
    return guarded


class EventExtractorPyQtGraph(QWidget):
    """Tab 0: select raw recordings, tune detection parameters, extract events.

    This tab runs ahead of Tab 1: it turns continuous nanopore traces into
    individual events, which Tab 1 then imports and preprocesses into the HDF5
    analysis file.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

        # Input state
        self.tdms_files = []
        self._measurement_source = None
        self.input_folder = None
        self.abf_sources = {}
        self.traces_manager = None
        self.prefactor = 1
        self.current_trace_idx = 0
        self._tdms_increment = 1e-6
        self._timing_reference_increment = None

        # Extraction results
        self.event_manager = None
        self.events = []
        self.sending_blocked = False
        self.sending_blocked_message = (
            "Pre-processing has already completed or an HDF analysis has been loaded. "
            "You can still view the full traces in Tab 0, but cannot send events to Tab 1."
        )
        self.detected_traces = set()
        self.event_rules = None
        self.detected_trace_names = set()
        self.trace_detection_settings = {}
        self.rejected_trace_names = set()
        self.event_filters = {}
        self.analysis_mode = "manual"
        self.current_event_idx = 0
        self.current_event_region = None
        self.current_event_arrow = None
        self.threshold_line = None
        self._plotting_run = None
        self._plotting_timer = QTimer(self)
        self._plotting_timer.setSingleShot(True)
        self._plotting_timer.timeout.connect(self._advance_plotting_run)
        self._raw_sample_fields = []
        self._settings_dialogs = []
        self.has_tick_files = False
        self._selected_tdms_folder = None
        self._folder_files = {}
        self._folder_warnings = set()
        self._file_operations = 0
        self._folder_scanning = False
        self._folder_refresh_deferred = False
        self._folder_timer = QTimer(self)
        self._folder_timer.timeout.connect(self.refresh_selected_folder)

        self.setup_ui()
        self.connect_events()
        self._update_folder_monitor_availability()
        self.update_sample_readouts()

    # -------------------------------
    # UI construction
    # -------------------------------
    def setup_ui(self):
        """Build the tab layout: inputs and parameters on top, plots below."""
        main_layout = QVBoxLayout(self)
        # Outer margin matched to the spacing between panels, so the edges of the
        # window are no more generous than the gaps within it.
        main_layout.setContentsMargins(
            _LAYOUT_GAP, _LAYOUT_GAP, _LAYOUT_GAP, _LAYOUT_GAP
        )
        main_layout.setSpacing(_LAYOUT_GAP)

        # Event filters stay beside the input and detection controls for review.
        # Keep parameter panels compact; give spare width to the recording list.
        self.top_controls = self._flow_row(
            (self._build_input_group(), 1),
            (self._build_detection_group(), 0),
            (self._build_filter_group(), 0),
        )
        self.controls_layout = self.top_controls.layout()
        self.plot_area = QWidget()
        plot_area_layout = QGridLayout(self.plot_area)
        plot_area_layout.setContentsMargins(0, 0, 0, 0)
        plot_area_layout.setSpacing(_LAYOUT_GAP)
        # Share column boundaries so each control panel aligns with its plot.
        plot_area_layout.setColumnStretch(0, 2)
        plot_area_layout.setColumnStretch(1, 1)
        plot_area_layout.setRowStretch(2, 1)
        # Use the same native divider as Tab 2, following the current Qt theme.
        self.vertical_splitter = QSplitter(Qt.Orientation.Vertical)
        self.vertical_splitter.setChildrenCollapsible(False)
        self.vertical_splitter.addWidget(self.top_controls)
        self.vertical_splitter.addWidget(self.plot_area)
        self.vertical_splitter.setStretchFactor(0, 0)
        self.vertical_splitter.setStretchFactor(1, 1)
        main_layout.addWidget(self.vertical_splitter, stretch=1)

        self.plot_controls = QWidget()
        plot_controls_layout = PlotControlsLayout(
            self.plot_controls, plot_area_layout, spacing=_LAYOUT_GAP
        )
        plot_controls_layout.add(self._build_run_group(), 2)
        plot_controls_layout.add(self._build_trace_tools(), 0)
        plot_controls_layout.add(self._build_exploration_panel(), 1)
        plot_area_layout.addWidget(self.plot_controls, 0, 0, 1, 2)
        plot_area_layout.addWidget(self._build_plotting_progress_panel(), 1, 0, 1, 2)

        self.trace_plot = pg.PlotWidget(title="Trace and estimated baseline")
        self._style_plot(self.trace_plot, left="Current (nA)", bottom="Time (s)")
        # Full traces run to millions of samples; draw only what is on screen.
        self.trace_plot.setDownsampling(auto=True, mode="peak")
        self.trace_plot.setClipToView(True)
        self.trace_plot.addLegend(offset=(-10, 10))
        # The event marker hangs from the top of the axes, so it has to follow
        # the view as the user zooms or pans.
        self.trace_plot.getViewBox().sigRangeChanged.connect(
            self.on_trace_range_changed
        )
        self.trace_plot.getViewBox().sigResized.connect(self.on_trace_range_changed)
        self.trace_plot.scene().sigMouseClicked.connect(self.on_trace_plot_clicked)
        plot_area_layout.addWidget(self.trace_plot, 2, 0)

        self.event_plot = pg.PlotWidget(title="Extracted event")
        self._style_plot(self.event_plot, left="Current (nA)", bottom="Time (s)")
        plot_area_layout.addWidget(self.event_plot, 2, 1)
        self._plots_with_data = set()

        self.output_controls = self._build_output_group()
        main_layout.addWidget(self.output_controls)

        # Needed for the tab to receive the navigation key presses itself.
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # Buttons and the file list would otherwise keep focus once clicked and
        # swallow the navigation keys: Qt steers focus with the arrows, and a
        # list consumes letters for type-ahead. Neither needs keyboard focus.
        for widget in self.findChildren(QPushButton) + [self.file_list]:
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._set_trace_controls_enabled(False)

    def _build_input_group(self):
        """Recording selection and the acquisition time increment."""
        group = QGroupBox("Input files")
        layout = QVBoxLayout(group)
        self._tighten(layout)

        button_row = QHBoxLayout()
        self.input_format_combo = self._compact_combo(QComboBox())
        self.input_format_combo.addItems([TDMS_FILES, TDMS_FOLDER, TDMS_FOLDER_TS])
        if abf_available():
            self.input_format_combo.addItem(ABF_FILES)
        button_row.addWidget(self.input_format_combo, stretch=1)
        self.btn_select_input = QPushButton("Load traces")
        button_row.addWidget(self.btn_select_input)
        self.btn_clear_files = QPushButton("Clear")
        button_row.addWidget(self.btn_clear_files)
        layout.addLayout(button_row)

        self.current_folder_label = self._make_status_label("No folder selected.")
        self.current_folder_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.current_folder_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self.current_folder_label)

        self.file_list = QListWidget()
        self.file_list.setMinimumHeight(
            self._rows_height(self.file_list, _FILE_LIST_MIN_ROWS)
        )
        self.file_list.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
        )
        layout.addWidget(self.file_list, stretch=1)

        increment_field = QHBoxLayout()
        increment_field.setSpacing(_LAYOUT_GAP)
        increment_field.addWidget(QLabel("Time increment (s):"))
        self.time_increment_input = self._make_field("1e-6", _WIDE_FIELD_CHARS)
        increment_field.addWidget(self.time_increment_input)
        self.btn_get_increment = QPushButton("Get from file")
        increment_field.addWidget(self.btn_get_increment)
        increment_field.addWidget(
            self._help_icon("Time increment", _TIME_INCREMENT_HELP)
        )
        self.input_file_count_label = QLabel("0 files in folder")
        # Take the row's slack while keeping the file count readable.
        self.input_file_count_label.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred
        )
        self.input_file_count_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        increment_field.addWidget(self.input_file_count_label, stretch=1)
        self.btn_toggle_file_inclusion = QPushButton("Exclude file")
        self.btn_toggle_file_inclusion.setEnabled(False)
        increment_field.addWidget(self.btn_toggle_file_inclusion)
        layout.addLayout(increment_field)

        return group

    def _build_preprocessing_group(self):
        group = QGroupBox("Trace pre-processing")
        self.preprocessing_group = group
        layout = QFormLayout(group)
        self._tighten(layout)

        self.flip_traces_check = QCheckBox("Flip all traces")
        self.flip_traces_check.setToolTip(
            "Multiply recording samples by -1 before processing. "
            "Re-detect existing events to apply the new polarity."
        )
        layout.addRow(self.flip_traces_check)
        self.downsample_input = self._make_field(_DEFAULT_RULES["decimate factor"])
        self.decimate_input = self.downsample_input
        layout.addRow(
            "Downsample factor:",
            self._with_help(
                self.downsample_input,
                self._rule_help("decimate factor", "Downsample factor"),
            ),
        )
        self.slice_points_check = QCheckBox("Take every nth point (no anti-alias filter)")
        self.slice_points_check.setToolTip(
            "Use trace[::factor] instead of anti-aliased downsampling."
        )
        layout.addRow(self.slice_points_check)
        self.filter_after_downsampling_check = QCheckBox("Apply denoising after downsampling")
        self.filter_after_downsampling_check.setToolTip(
            "Filter the downsampled signal at its reduced sample rate. "
            "Full-resolution denoised views use the raw sample rate."
        )
        layout.addRow(self.filter_after_downsampling_check)

        self.denoising_combo = self._compact_combo(QComboBox())
        self.denoising_combo.addItems(["None", *available_filter_methods()])
        self.denoising_combo.setToolTip(
            "Denoise the trace before detection, in the selected preprocessing order. "
            "Uses the same filters as the denoising module."
        )
        layout.addRow("Denoising:", self.denoising_combo)
        self.denoising_stack = QStackedWidget()
        self.denoising_stack.addWidget(QWidget())

        lowpass_page = QWidget()
        lowpass_form = QFormLayout(lowpass_page)
        self._tighten(lowpass_form)
        lowpass_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.denoising_cutoff_input = self._make_field("50")
        self.denoising_cutoff_input.setToolTip(
            "Low-pass cutoff frequency in kHz."
        )
        self.denoising_order_input = self._make_field("5")
        self.denoising_order_input.setToolTip("Order of the low-pass filter.")
        lowpass_form.addRow("Cutoff (kHz):", self.denoising_cutoff_input)
        lowpass_form.addRow("Order:", self.denoising_order_input)
        self.denoising_stack.addWidget(lowpass_page)

        wavelet_page = QWidget()
        wavelet_form = QFormLayout(wavelet_page)
        self._tighten(wavelet_form)
        wavelet_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.denoising_wavelet_combo = self._compact_combo(QComboBox())
        self.denoising_wavelet_combo.addItems(["bior1.5"])
        self.denoising_level_input = self._make_field("4")
        self.denoising_level_input.setToolTip(
            "Number of wavelet decomposition levels."
        )
        self.denoising_threshold_combo = self._compact_combo(QComboBox())
        self.denoising_threshold_combo.addItem("Garrote (nanopore)", "garrote")
        self.denoising_threshold_combo.addItem("Hard (ion channel)", "hard")
        self.denoising_threshold_combo.addItem("Soft", "soft")
        wavelet_form.addRow("SWT wavelet:", self.denoising_wavelet_combo)
        wavelet_form.addRow("Level:", self.denoising_level_input)
        wavelet_form.addRow("Threshold:", self.denoising_threshold_combo)
        self.denoising_stack.addWidget(wavelet_page)
        self.denoising_stack.hide()
        layout.addRow(self.denoising_stack)
        return group

    def _build_detection_group(self):
        """Frequently used parameters, linked to the complete settings dialog."""
        self.extended_settings_dialog = QDialog(self)
        self.extended_settings_dialog.setWindowTitle("Extended settings")
        grid = QGridLayout(self.extended_settings_dialog)
        grid.addWidget(self._build_preprocessing_group(), 0, 0)
        grid.addWidget(self._build_baseline_group(), 0, 1)
        grid.addWidget(self._build_detection_settings_group(), 1, 0)
        grid.addWidget(self._build_other_group(), 1, 1)
        grid.addWidget(self._build_folder_monitor_group(), 2, 0, 1, 2)
        self._settings_dialogs.append(self.extended_settings_dialog)

        group = QGroupBox("Detection parameters")
        self.detection_parameters_group = group
        layout = QFormLayout(group)
        self._tighten(layout)
        self.quick_downsample_input = self._linked_field(self.downsample_input)
        layout.addRow("Downsample factor:", self.quick_downsample_input)
        self.rolling_window_input = self._make_field(self.rank_kernel_input.text())
        self.rolling_window_input.setToolTip(
            "Rolling baseline window in raw samples, for the selected estimator."
        )
        layout.addRow("Rolling window [raw samples]:", self.rolling_window_input)
        self.quick_threshold_input = self._linked_field(self.threshold_input)
        layout.addRow("Threshold (nA):", self.quick_threshold_input)
        self.quick_padding_input = self._linked_field(self.event_padding_input)
        layout.addRow("Event padding [raw samples]:", self.quick_padding_input)
        self.btn_extended_settings = QPushButton("Extended settings…")
        self.btn_extended_settings.clicked.connect(
            lambda: self._show_settings_dialog(self.extended_settings_dialog)
        )
        layout.addRow(self.btn_extended_settings)
        return group

    def _build_folder_monitor_group(self):
        group = QGroupBox("Live folder")
        layout = QVBoxLayout(group)
        self._tighten(layout)
        self.update_folder_check = QCheckBox("Update selected folder (experimental, TDMS)")
        self.update_folder_check.setToolTip(
            "Windows TDMS folder mode only. Waits for modification age and a closed writer. "
            "Unlimited automatic runs with plotting wait for new files until stopped. "
            "Boundary traces may need re-detection when a following file becomes ready."
        )
        layout.addWidget(self.update_folder_check)
        self.folder_monitor_controls = QWidget()
        form = QFormLayout(self.folder_monitor_controls)
        self._tighten(form)
        self.folder_refresh_input = self._make_field(10)
        self.folder_min_age_input = self._make_field(10)
        form.addRow("Refresh interval (s):", self.folder_refresh_input)
        form.addRow("Minimum time since modification (s):", self.folder_min_age_input)
        self.btn_update_folder = QPushButton("Update now")
        form.addRow(self.btn_update_folder)
        layout.addWidget(self.folder_monitor_controls)
        self.folder_monitor_controls.hide()
        self.update_folder_check.setEnabled(sys.platform == "win32")
        if sys.platform != "win32":
            self.update_folder_check.setToolTip("Live TDMS readiness checks require Windows.")
        return group

    def _linked_field(self, source):
        """A compact entry edits the same value as its settings-dialog entry."""
        field = self._make_field(source.text())
        field.textChanged.connect(source.setText)
        source.textChanged.connect(field.setText)
        field.editingFinished.connect(source.editingFinished.emit)
        return field

    def _build_detection_settings_group(self):
        group = QGroupBox("Detection")
        self.extended_detection_group = group
        layout = QFormLayout(group)
        self._tighten(layout)

        self.threshold_input = self._make_field(abs(_DEFAULT_RULES["threshold"]))
        layout.addRow(
            "Threshold (nA):",
            self._with_help(
                self.threshold_input,
                self._help_icon(
                    "Threshold",
                    "Blockade depth below the estimated baseline, in nA. "
                    "For example, 0.1 detects samples below -0.1 nA after baseline correction. "
                    "Negative entries are also interpreted as a blockade depth.",
                ),
            ),
        )

        self.dip_tolerance_input = self._make_field(
            _DEFAULT_RULES["dip tolerance"] * _DEFAULT_RULES["decimate factor"]
        )
        self._add_raw_sample_row(
            layout,
            "Gap window [raw samples]:",
            self.dip_tolerance_input,
            "Window used to join brief interruptions above the detection threshold. "
            "Entered in raw samples, then divided by the downsampling factor and "
            "rounded up to an odd window. Larger windows can join separate events. "
            "A window of N downsampled samples fills gaps of up to N-1 samples. "
            "After refinement, overlapping candidates are absorbed and neighbouring "
            "events are joined if their raw-sample gap is smaller than N times the "
            "downsampling factor.",
            "odd window",
        )

        self.edge_sigma_input = self._make_field(_DEFAULT_RULES["edge noise sigma"])
        layout.addRow(
            "Edge sensitivity:",
            self._with_help(
                self.edge_sigma_input,
                self._rule_help("edge noise sigma", "Edge sensitivity"),
            ),
        )

        return group

    def _build_other_group(self):
        group = QGroupBox("Other")
        self.other_settings_group = group
        layout = QFormLayout(group)
        self._tighten(layout)
        self.event_padding_input = self._make_field(_DEFAULT_RULES["event padding"])
        self._add_raw_sample_row(
            layout, "Event padding [raw samples]:", self.event_padding_input,
            _DEFAULT_RULES.descriptions["event padding"], "raw",
        )
        self.join_traces_check = QCheckBox("Join events between traces")
        self.join_traces_check.setChecked(_DEFAULT_RULES["join traces"])
        self.join_traces_check.setToolTip(_DEFAULT_RULES.descriptions["join traces"])
        layout.addRow(self.join_traces_check)
        return group

    def _build_filter_group(self):
        """Editable lower/upper limits for optional event filters."""
        group = QGroupBox("Filter events")
        self.event_filter_group = group
        grid = QGridLayout(group)
        self._tighten(grid)
        grid.addWidget(QLabel("Lower limit"), 0, 1)
        grid.addWidget(QLabel("Upper limit"), 0, 2)
        grid.addWidget(QLabel("Current event\n(raw trace)"), 0, 3)
        self.filter_fields = {}
        self.metric_labels = {}
        # The order of the definitions is the order they appear in the GUI.
        # Each definition contains the key, label, tooltip, checked state and limits.
        definitions = [
            (
                "charge",
                "Charge deficit (fC)",
                "Negative integral of the raw event current relative to its leading "
                "padding baseline. Event padding is excluded.",
                True,
                5,
                5000,
            ),
            (
                "duration",
                "Duration (\u00b5s)",
                "Duration between the detected limits, excluding padding, in microseconds.",
                True,
                50,
                None,
            ),
            (
                "peak_current",
                "Peak current (nA)",
                "Peak blockade depth below the leading-padding baseline, expressed as a positive "
                "magnitude. Padding is excluded; an upper limit of 2 rejects dips deeper than 2 nA.",
                True,
                None,
                2.0,
            ),
            (
                "mean_current",
                "Mean current (nA)",
                "Mean event current after subtracting the leading-padding baseline. "
                "Negative for a blockade; padding is excluded.",
                False,
                None,
                None,
            ),
            (
                "noise",
                "Noise level (nA)",
                "Standard deviation of the raw padding samples before and after the event. "
                "Events without padding fail this filter.",
                False,
                None,
                0.01,
            ),
        ]
        for row, (key, label, help_text, checked, lowerval, upperval) in enumerate(
            definitions, 1
        ):
            check = QCheckBox(label)
            check.setToolTip(help_text)
            lower = self._make_field(
                str(lowerval) if lowerval is not None else "", _FIELD_CHARS + 1
            )
            upper = self._make_field(
                str(upperval) if upperval is not None else "", _FIELD_CHARS + 1
            )
            self._set_placeholder(lower, "-inf")
            self._set_placeholder(upper, "+inf")
            lower.setToolTip("Inclusive lower limit. Leave blank for no lower limit.")
            upper.setToolTip("Inclusive upper limit. Leave blank for no upper limit.")
            self.filter_fields[key] = (check, lower, upper)
            check.setChecked(checked)
            grid.addWidget(check, row, 0)
            grid.addWidget(lower, row, 1)
            grid.addWidget(upper, row, 2)
            value = QLabel("--")
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value.setToolTip(help_text)
            self.metric_labels[key] = value
            grid.addWidget(value, row, 3)
        grid.setColumnStretch(0, 1)
        grid.setRowStretch(len(definitions) + 1, 1)
        return group

    def _build_baseline_group(self):
        """Baseline estimator choice, with per-estimator parameters stacked."""
        group = QGroupBox("Baseline estimation")
        self.baseline_group = group
        layout = QVBoxLayout(group)
        self._tighten(layout)

        # Combo order must match the pages in the stack. The default is selected
        # after all pages have been added.
        self.estimator_combo = self._compact_combo(QComboBox())
        self.estimator_combo.addItems([RANK, MORPHOLOGICAL, MEAN])
        layout.addLayout(
            self._with_help(
                self.estimator_combo,
                self._help_icon("Baseline estimator", _ESTIMATOR_HELP),
            )
        )

        self.estimator_stack = QStackedWidget()

        rank_page = QWidget()
        rank_form = QFormLayout(rank_page)
        self._tighten(rank_form)
        self.rank_kernel_input = self._make_field(
            _DEFAULT_RANK["kernel_size"] * _DEFAULT_RULES["decimate factor"]
        )
        self._add_raw_sample_row(
            rank_form,
            "Window [raw samples]:",
            self.rank_kernel_input,
            _RANK_HELP["kernel_size"].replace("downsampled samples", "raw samples")
            + " Converted to downsampled samples internally, rounding up.",
            "window",
        )
        self.rank_full_trace_check = QCheckBox("Full trace")
        self.rank_full_trace_check.setToolTip(
            "Use one constant percentile of the whole trace; at 50 this is its median."
        )
        rank_form.addRow(self.rank_full_trace_check)
        self.rank_percentile_input = self._make_field(_DEFAULT_RANK["rank"])
        rank_form.addRow(
            "Percentile:",
            self._with_help(
                self.rank_percentile_input,
                self._help_icon("Percentile", _RANK_HELP["rank"]),
            ),
        )
        self.estimator_stack.addWidget(rank_page)

        morphological_page = QWidget()
        morphological_form = QFormLayout(morphological_page)
        self._tighten(morphological_form)
        self.morph_kernel_input = self._make_field(
            _DEFAULT_MORPHOLOGICAL["kernel_size"] * _DEFAULT_RULES["decimate factor"]
        )
        self._add_raw_sample_row(
            morphological_form,
            "Window [raw samples]:",
            self.morph_kernel_input,
            _MORPHOLOGICAL_HELP["kernel_size"].replace(
                "downsampled samples", "raw samples"
            )
            + " Converted to downsampled samples internally, rounding up.",
            "window",
        )
        self.morph_smoothing_input = self._make_field(
            _DEFAULT_MORPHOLOGICAL["smoothing"] * _DEFAULT_RULES["decimate factor"]
        )
        self._add_raw_sample_row(
            morphological_form,
            "Smoothing width [raw samples]:",
            self.morph_smoothing_input,
            _MORPHOLOGICAL_HELP["smoothing"]
            + " Width means the Gaussian standard deviation (sigma), entered in raw "
            "samples. It is divided by the downsampling factor without integer rounding. "
            "Zero disables smoothing.",
            "sigma",
        )
        self.estimator_stack.addWidget(morphological_page)

        mean_page = QWidget()
        mean_form = QFormLayout(mean_page)
        self._tighten(mean_form)
        self.mean_kernel_input = self._make_field(
            MeanEstimator().get_settings()["kernel_size"]
            * _DEFAULT_RULES["decimate factor"]
        )
        self._add_raw_sample_row(
            mean_form,
            "Window [raw samples]:",
            self.mean_kernel_input,
            _MEAN_HELP["kernel_size"].replace("downsampled samples", "raw samples")
            + " Converted to downsampled samples internally, rounding up.",
            "window",
        )
        self.mean_full_trace_check = QCheckBox("Full trace")
        self.mean_full_trace_check.setToolTip(
            "Use one constant mean of the whole trace."
        )
        mean_form.addRow(self.mean_full_trace_check)
        self.estimator_stack.addWidget(mean_page)

        layout.addWidget(self.estimator_stack)
        self.estimator_combo.setCurrentText(RANK)
        self.estimator_stack.setCurrentIndex(self.estimator_combo.currentIndex())
        # One conversion reference outside the estimator parameter pages.
        self.sample_time_label = self._make_status_label("")
        self.sample_time_label.setWordWrap(True)
        layout.addWidget(self.sample_time_label)
        return group

    def _build_trace_tools(self):
        """Shared trace controls between navigation and event exploration."""
        group = QGroupBox("Controls")
        self.trace_tools_group = group
        layout = QVBoxLayout(group)
        self._tighten(layout)
        self.btn_key_controls = QPushButton("Key controls…")
        layout.addWidget(self.btn_key_controls)
        return group

    def _build_run_group(self):
        """Trace navigation and the choice of what the trace plot shows."""
        group = QGroupBox("Trace")
        layout = QHBoxLayout(group)

        self.btn_prev_trace = QPushButton("Prev (q)")
        self.btn_prev_trace.setToolTip("Previous trace (q)")
        layout.addWidget(self.btn_prev_trace)
        self.btn_next_trace = QPushButton("Next (e)")
        self.btn_next_trace.setToolTip("Next trace (e)")
        layout.addWidget(self.btn_next_trace)

        # These display controls do not change event detection.
        self.trace_view_combo = self._compact_combo(
            QComboBox(), _NARROW_COMBO_CHARS
        )
        self.trace_view_combo.addItems([DOWNSAMPLED, RAW, BASELINE_CORRECTED])
        self.trace_view_combo.setToolTip("Which version of the trace to plot")
        layout.addWidget(self.trace_view_combo)

        self.show_baseline_check = QCheckBox("Baseline")
        self.show_baseline_check.setToolTip(
            "Draw the estimated baseline over the trace."
        )
        layout.addWidget(self.show_baseline_check)
        self.show_events_check = QCheckBox("Highlight")
        self.show_events_check.setChecked(True)
        self.show_events_check.setToolTip(
            "Show detected event regions and the current-event marker on the trace."
        )
        layout.addWidget(self.show_events_check)
        self.reset_view_check = QCheckBox("Fit plot to trace")
        self.reset_view_check.setChecked(True)
        self.reset_view_check.setToolTip(
            "Fit trace and event plots to their data when the display changes. "
            "Untick to keep both axes, including during automatic plotting."
        )
        layout.addWidget(self.reset_view_check)

        self.status_label = self._make_status_label("No files selected.")
        layout.addWidget(self.status_label, stretch=1)

        return group

    def _build_output_group(self):
        """Detection, manual filtering, and sending in separate panels."""
        self.manual_controls = self._flow_row(
            (self._build_detection_panel(), 2),
            (self._build_manual_filtering_panel(), 1),
        )
        self.automatic_controls = self._flow_row(
            (self._build_automatic_panel(), 2),
            (self._build_sending_panel(), 1),
        )
        container = self._flow_row(
            (self.manual_controls, 1),
            (self.automatic_controls, 1),
        )
        self._set_event_controls_enabled(False)
        return container

    def on_key_controls_clicked(self):
        rows = "".join(
            f"<tr><td><b>{keys}</b></td><td>{action}</td></tr>"
            for keys, action in _SHORTCUTS
        )
        QMessageBox.information(self, "All key controls", f"<table>{rows}</table>")

    def _build_detection_panel(self):
        """Detection and review of individual traces, retaining other results."""
        group = QGroupBox("Detection - manual analysis")
        rows = QVBoxLayout(group)
        self._tighten(rows)

        detect_row = QHBoxLayout()
        # Labels are kept short so a row does not set a minimum width that the
        # whole window then has to honour; the tooltips carry the full meaning.
        self.continuous_detection_check = QCheckBox("Continuous")
        self.continuous_detection_check.setChecked(True)
        self.continuous_detection_check.setToolTip(
            "Detect in the first loaded trace and each trace visited. Event navigation continues past empty traces. "
            "Detect newly visited traces while browsing and retain previous events and decisions. "
            "Changing detection or filter settings re-detects only the current trace. "
            "With this off, navigation never detects events."
        )
        detect_row.addWidget(self.continuous_detection_check)

        self.btn_detect_this_trace = QPushButton("Detect in trace")
        self.btn_detect_this_trace.setToolTip(
            "Detect events in the current trace, replacing only that trace's previous results."
        )
        detect_row.addWidget(self.btn_detect_this_trace)

        self.detection_status_label = self._make_status_label("No files selected.")
        detect_row.addWidget(self.detection_status_label, stretch=1)
        self.trace_event_count_label = QLabel("")
        self.trace_event_count_label.setToolTip(
            "Number of detected events in the displayed trace, including rejected events."
        )
        detect_row.addWidget(self.trace_event_count_label)
        # detect_row.addStretch(1)
        rows.addLayout(detect_row)

        review_row = QHBoxLayout()
        self.btn_reject_event = QPushButton("Reject (r)")
        self.btn_reject_event.setToolTip(
            "Reject the displayed event and move to the next (r)"
        )
        self.btn_accept_event = QPushButton("Accept (a/\u2192)")
        self.btn_accept_event.setToolTip(
            "Accept the displayed event and move to the next (a)"
        )
        self.btn_reject_trace = QPushButton("Reject trace (f)")
        self.btn_reject_trace.setToolTip(
            "Reject all events in the displayed trace and move to the next trace (f)"
        )
        self.btn_clear_events = QPushButton("Clear all")
        self.btn_clear_events.setToolTip(
            "Delete all detected events and their accept/reject decisions"
        )
        for button in (
            self.btn_reject_event,
            self.btn_accept_event,
            self.btn_reject_trace,
            self.btn_clear_events,
        ):
            review_row.addWidget(button)
        rows.addLayout(review_row)
        return group

    def _build_manual_filtering_panel(self):
        self.manual_filter_group = QGroupBox("Filtering - manual analysis")
        rows = QVBoxLayout(self.manual_filter_group)
        self._tighten(rows)
        column = QHBoxLayout()
        self.filter_new_events_check = QCheckBox("Filter new events")
        self.filter_new_events_check.setChecked(True)
        self.filter_new_events_check.setToolTip(
            "Apply the checked filters to newly detected manual traces. Revisiting a detected trace "
            "keeps its existing review decisions."
        )
        rows.addWidget(self.filter_new_events_check)

        self.btn_filter_current_trace = QPushButton("Current trace")
        self.btn_filter_current_trace.setToolTip(
            "Update filter rejection for events in the displayed trace, preserving manual rejections."
        )
        column.addWidget(self.btn_filter_current_trace)
        rows.addLayout(column)

        self.btn_filter_all_events = QPushButton("All events")
        self.btn_filter_all_events.setToolTip(
            "Replace all previous event decisions with the results of the checked filters, after confirmation."
        )
        column.addWidget(self.btn_filter_all_events)
        return self.manual_filter_group

    def _build_automatic_panel(self):
        group = QGroupBox("Detection - automatic")
        rows = QVBoxLayout(group)
        self._tighten(rows)
        option_row = QHBoxLayout()
        self.automatic_append_check = QCheckBox("Append from next file")
        self.automatic_append_check.setChecked(True)
        self.automatic_append_check.setToolTip(
            "Start after the displayed file. Keep the current and earlier files, and replace events only "
            "in files successfully processed by this run."
        )
        option_row.addWidget(self.automatic_append_check)
        stop_after_text = QLabel("Files:")
        stop_after_text.setToolTip("How many further files the run stops after.")
        option_row.addWidget(stop_after_text)
        self.stop_after_input = self._make_field("")
        self._set_placeholder(self.stop_after_input, "No limit")
        self.stop_after_input.setToolTip(
            "Starting file counts as 0: 2 processes the starting file and the next two. "
            "Leave blank or enter None to process all remaining files."
        )
        option_row.addWidget(self.stop_after_input)
        option_row.addStretch(1)
        rows.addLayout(option_row)
        action_row = QHBoxLayout()
        self.apply_filtering_check = QCheckBox("Apply filtering")
        self.apply_filtering_check.setChecked(True)
        self.apply_filtering_check.setToolTip(
            "Apply only the checked event filters with their current limits during Detect in all. "
            "Manual filtering is controlled in Filtering - manual analysis."
        )
        action_row.addWidget(self.apply_filtering_check)
        self.automatic_plotting_check = QCheckBox("Plotting")
        self.automatic_plotting_check.setToolTip(
            "Display every processed trace and detected event. Show a persistent "
            "progress panel with pause, review, resume and stop controls."
        )
        action_row.addWidget(self.automatic_plotting_check)
        self.btn_detect_all_traces = QPushButton("Detect in all")
        action_row.addWidget(self.btn_detect_all_traces)
        rows.addLayout(action_row)
        return group

    def _build_plotting_progress_panel(self):
        self.plotting_progress_panel = QGroupBox("Automatic detection progress")
        rows = QVBoxLayout(self.plotting_progress_panel)
        self._tighten(rows)
        self.plotting_progress_label = self._make_status_label(
            "Ready to detect with plotting."
        )
        rows.addWidget(self.plotting_progress_label)
        controls = QHBoxLayout()
        self.plotting_progress_bar = QProgressBar()
        self.plotting_progress_bar.setValue(0)
        controls.addWidget(self.plotting_progress_bar, stretch=1)
        self.btn_pause_automatic = QPushButton("Pause")
        controls.addWidget(self.btn_pause_automatic)
        self.automatic_resume_combo = self._compact_combo(QComboBox())
        self.automatic_resume_combo.addItem("From next file", False)
        self.automatic_resume_combo.addItem("From next unprocessed", True)
        self.automatic_resume_combo.setCurrentIndex(1)
        self.automatic_resume_combo.setToolTip(
            "Where Resume restarts: from the next file, overriding whatever this run "
            "already assigned to the files after it, or from the next file this run "
            "has not processed. Either way it resumes after the file where detection "
            "paused -- browsing does not change that position -- using the current "
            "detection settings and the run's remaining file limit."
        )
        controls.addWidget(self.automatic_resume_combo)
        self.btn_resume_automatic = QPushButton("Resume")
        controls.addWidget(self.btn_resume_automatic)
        self.btn_stop_automatic = QPushButton("Stop")
        controls.addWidget(self.btn_stop_automatic)
        rows.addLayout(controls)
        for widget in (
            self.btn_pause_automatic,
            self.automatic_resume_combo,
            self.btn_resume_automatic,
            self.btn_stop_automatic,
        ):
            widget.setEnabled(False)
        self.plotting_progress_panel.hide()
        return self.plotting_progress_panel

    def _build_sending_panel(self):
        group = QGroupBox("Sending")
        rows = QVBoxLayout(group)
        self._tighten(rows)
        self.sending_status_label = QLabel("Sending 0 of 0 detected events.")
        self.sending_status_label.setWordWrap(True)
        rows.addWidget(self.sending_status_label)
        send_row = QHBoxLayout()
        self.send_format_combo = self._compact_combo(
            QComboBox(), _NARROW_COMBO_CHARS
        )
        self.send_format_combo.addItems([RAW, DOWNSAMPLED])
        self.send_format_combo.setToolTip(
            "Send the raw samples of each event, or the downsampled ones."
        )
        send_row.addWidget(self.send_format_combo)
        self.btn_send_to_tab1 = QPushButton("Send to Tab 1")
        self.btn_send_to_tab1.setToolTip(
            "Hand the extracted events to Tab 1 for loading and pre-processing"
        )
        send_row.addWidget(self.btn_send_to_tab1)
        rows.addLayout(send_row)
        return group

    def _build_exploration_panel(self):
        """Browsing the detected events one at a time."""
        group = QGroupBox("Event exploration")
        rows = QVBoxLayout(group)
        self._tighten(rows)

        browse_row = QHBoxLayout()
        self.btn_prev_event = QPushButton("Prev (\u2190)")
        self.btn_prev_event.setToolTip("Previous event (left arrow)")
        browse_row.addWidget(self.btn_prev_event)
        self.btn_next_event = QPushButton("Next (a/\u2192)")
        self.btn_next_event.setToolTip(
            "Next event (right arrow); accept and advance with a"
        )
        browse_row.addWidget(self.btn_next_event)

        self.event_view_combo = self._compact_combo(
            QComboBox(), _NARROW_COMBO_CHARS
        )
        self.event_view_combo.addItems([RAW, DOWNSAMPLED])
        self.event_view_combo.setToolTip("Which representation of the event to show")
        browse_row.addWidget(self.event_view_combo)

        # Inspection only: what gets sent to Tab 1 is always offset corrected.
        self.event_corrected_check = QCheckBox("Corrected")
        self.event_corrected_check.setToolTip(
            "Show the event baseline corrected. Events are always sent to Tab 1 "
            "corrected, whatever this is set to."
        )
        browse_row.addWidget(self.event_corrected_check)
        self.skip_rejected_events_check = QCheckBox("Skip rejected")
        self.skip_rejected_events_check.setChecked(False)
        self.skip_rejected_events_check.setToolTip(
            "Skip filtered and rejected events when moving to the previous or next event."
        )
        browse_row.addWidget(self.skip_rejected_events_check)
        browse_row.addStretch(1)
        rows.addLayout(browse_row)

        return group

    def _tighten(self, layout):
        """Trim a panel's internal padding to the standard gap."""
        layout.setContentsMargins(_LAYOUT_GAP, _LAYOUT_GAP, _LAYOUT_GAP, _LAYOUT_GAP)
        layout.setSpacing(_PANEL_ROW_GAP)

    def _text_width(self, text):
        """Width `text` occupies in this widget's font.

        Every width in this tab is derived from this rather than hardcoded,
        because the default font differs between platforms and a layout sized
        in pixels on one of them does not fit on the other.
        """
        return QFontMetrics(self.font()).horizontalAdvance(text)

    def _make_field(self, value, chars=_FIELD_CHARS):
        """Parameter entry wide enough for `chars` digits, and no wider.

        Fixed rather than merely capped, so that neither the value it holds nor
        the space its row happens to have can change how wide it is.
        """
        field = QLineEdit(str(value))
        field.setFixedWidth(self._text_width("0" * chars) + _FIELD_PADDING)
        return field

    def _rows_height(self, view, rows):
        """Height for `rows` entries of `view`, measured from a real one.

        An item view pads each row beyond its text, by an amount that is the
        style's business rather than the font's, so a height of rows times the
        font height shows noticeably fewer rows than it promises.
        """
        view.addItem("")
        row = max(view.sizeHintForRow(0), QFontMetrics(view.font()).height())
        view.clear()
        return rows * row + 2 * view.frameWidth()

    def _set_placeholder(self, field, text):
        """Set a field's placeholder, widening the field if it would not fit.

        The placeholder is what the field shows until it is filled in, so it is
        what has to be legible; a width chosen for digits alone clips a word
        like "No limit".
        """
        field.setPlaceholderText(text)
        # A character of slack, so the placeholder is not flush to the frame.
        needed = self._text_width(text + "0") + _FIELD_PADDING
        if field.minimumWidth() < needed:
            field.setFixedWidth(needed)
        return field

    def _compact_combo(self, combo, chars=_COMBO_CHARS):
        """Stop a combo box demanding the width of its longest entry.

        By default a combo's minimum width is set by its longest item, so a
        descriptive option can widen the window past the screen. The popup
        still lists every entry in full, and the tooltip keeps the long form of
        whichever one is selected.
        """
        combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        combo.setMinimumContentsLength(chars)
        if not combo.toolTip():
            # Short enough to elide, so the full entry has to be readable
            # somewhere other than the popup.
            combo.currentTextChanged.connect(combo.setToolTip)
            combo.setToolTip(combo.currentText())
        return combo

    def _flow_row(self, *panels):
        """Lay panels out side by side, wrapping when the width runs short.

        Each row of panels gets its own container so the wrapping layout only
        ever reports a minimum height for a widget it owns outright.
        """
        container = QWidget()
        flow = FlowLayout(container, spacing=_LAYOUT_GAP)
        for panel, stretch in panels:
            flow.add(panel, stretch)
        return container

    def _show_settings_dialog(self, dialog):
        """Show a settings window, raising it if it is already open."""
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _add_raw_sample_row(self, layout, title, field, description, conversion):
        label = QLabel(title)
        label.setWordWrap(True)
        icon = self._help_icon(title.rstrip(":"), description)
        layout.addRow(
            label,
            self._with_help(field, icon),
        )
        self._raw_sample_fields.append((field, icon, icon.toolTip(), conversion))

    def downsample_factor(self):
        factor = int(self.downsample_input.text())
        if factor < 1:
            raise ValueError("Downsample factor must be a positive integer.")
        return factor

    def downsampled_window(self, field, odd=False):
        raw_samples = int(field.text())
        if raw_samples < 1:
            raise ValueError("Window size must be a positive number of raw samples.")
        factor = self.downsample_factor()
        window = (raw_samples + factor - 1) // factor
        return window + 1 if odd and window % 2 == 0 else window

    def downsampled_smoothing(self):
        sigma = float(self.morph_smoothing_input.text())
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("Gaussian width must be finite and non-negative.")
        return sigma / self.downsample_factor()

    def update_sample_readouts(self, *_):
        try:
            increment = float(self.time_increment_input.text())
            if not np.isfinite(increment) or increment <= 0:
                raise ValueError
        except ValueError:
            increment = None
        duration = f"{increment * 1e6:g} ms" if increment is not None else "? ms"
        self.sample_time_label.setText(f"1000 raw samples = {duration}")
        for field, icon, help_text, conversion in self._raw_sample_fields:
            try:
                raw_samples = (
                    float(field.text()) if conversion == "sigma" else int(field.text())
                )
                if not np.isfinite(raw_samples) or raw_samples < (
                    0 if conversion in ("sigma", "raw") else 1
                ):
                    raise ValueError
                duration = (
                    f"{raw_samples * increment * 1000:g} ms"
                    if increment is not None
                    else "? ms"
                )
                details = f"{raw_samples:g} raw samples = {duration}."
                if conversion == "raw":
                    details += "\nUsed directly in raw samples."
                else:
                    effective = (
                        self.downsampled_smoothing()
                        if conversion == "sigma"
                        else self.downsampled_window(
                            field, odd=conversion == "odd window"
                        )
                    )
                    effective_raw = effective * self.downsample_factor()
                    effective_time = (
                        f"{effective_raw * increment * 1000:g} ms"
                        if increment is not None
                        else "? ms"
                    )
                    details += (
                        f"\nUsed internally: {effective:g} downsampled samples "
                        f"= {effective_raw:g} raw samples = {effective_time}."
                    )
            except ValueError:
                details = "Enter valid raw samples and a positive downsample factor."
            field.setToolTip(details)
            icon.setToolTip(help_text + "<br><br>" + details.replace("\n", "<br>"))

    def _help_icon(self, title, body):
        """An information icon whose tooltip explains one control.

        The tooltip is rich text so that Qt wraps it; as plain text a paragraph
        would be laid out as a single unreadable line.
        """
        icon = QLabel()
        pixmap = (
            self.style()
            .standardIcon(QStyle.StandardPixmap.SP_MessageBoxInformation)
            .pixmap(14, 14)
        )
        if pixmap.isNull():
            icon.setText("ⓘ")  # circled latin small letter i
        else:
            icon.setPixmap(pixmap)
        icon.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        icon.setToolTip(f"<b>{title}</b><br>{body}")
        return icon

    def _rule_help(self, key, title=None):
        """Help icon for an event rule, described in EventRules itself."""
        return self._help_icon(
            title or key.capitalize(), _DEFAULT_RULES.descriptions[key]
        )

    def _with_help(self, widget, icon, stretch=False):
        """Lay a control out with its help icon immediately to the right."""
        row = QHBoxLayout()
        row.addWidget(widget)
        row.addWidget(icon)
        if stretch:
            row.addStretch(1)
        else:
            row.setAlignment(Qt.AlignmentFlag.AlignLeft)
        return row

    def _make_status_label(self, text):
        """Status label that takes leftover space without ever demanding more.

        An Ignored horizontal policy keeps the label's (content-driven) size hint
        out of the layout calculation, so long messages cannot push the
        surrounding controls off-screen.
        """
        label = QLabel(text)
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        label.setToolTip(text)
        return label

    def _style_plot(self, plot, left, bottom):
        """Apply the white-background/black-axis styling used across the tabs."""
        plot.setBackground("w")
        plot_item = plot.getPlotItem()
        plot_item.setLabel("left", left, color="k")
        plot_item.setLabel("bottom", bottom, color="k")
        for axis_name in ("left", "bottom"):
            plot_item.getAxis(axis_name).setPen("k")
            plot_item.getAxis(axis_name).setTextPen("k")
        plot_item.titleLabel.setAttr("color", "k")

    def connect_events(self):
        """Wire the controls to their handlers."""
        self.update_folder_check.toggled.connect(self.on_folder_monitor_changed)
        self.folder_refresh_input.editingFinished.connect(self.on_folder_monitor_changed)
        self.folder_min_age_input.editingFinished.connect(self.on_folder_monitor_changed)
        self.btn_update_folder.clicked.connect(self.refresh_selected_folder)
        self.input_format_combo.currentIndexChanged.connect(self._update_folder_monitor_availability)
        self.btn_select_input.clicked.connect(self.on_select_input_clicked)
        self.btn_clear_files.clicked.connect(self.on_clear_files_clicked)
        # Borrowing a neighbour's samples changes every baseline, so anything
        # already prepared has to be estimated again.
        self.join_traces_check.toggled.connect(self.on_baseline_changed)
        self.flip_traces_check.toggled.connect(self.on_flip_traces_changed)
        self.btn_get_increment.clicked.connect(self.on_get_increment_clicked)
        self.threshold_input.textChanged.connect(self.on_threshold_changed)
        self.time_increment_input.textChanged.connect(self.update_sample_readouts)
        self.time_increment_input.textChanged.connect(self.on_time_increment_changed)
        self.time_increment_input.editingFinished.connect(self.format_time_increment)
        self.downsample_input.textChanged.connect(self.update_sample_readouts)
        for field, _, _, _ in self._raw_sample_fields:
            field.textChanged.connect(self.update_sample_readouts)
        self.estimator_combo.currentIndexChanged.connect(
            self.estimator_stack.setCurrentIndex
        )
        self.estimator_combo.currentIndexChanged.connect(self.on_baseline_changed)
        self.estimator_combo.currentIndexChanged.connect(self.sync_rolling_window)
        self.rolling_window_input.textChanged.connect(
            lambda text: self.baseline_window_input().setText(text)
        )
        self.rolling_window_input.editingFinished.connect(self.on_baseline_changed)
        for field in (self.rank_kernel_input, self.mean_kernel_input, self.morph_kernel_input):
            field.textChanged.connect(self.sync_rolling_window)
        for field in (
            self.downsample_input,
            self.time_increment_input,
            self.rank_kernel_input,
            self.rank_percentile_input,
            self.morph_kernel_input,
            self.morph_smoothing_input,
            self.mean_kernel_input,
        ):
            field.editingFinished.connect(self.on_baseline_changed)
        for check, field in (
            (
                self.rank_full_trace_check,
                self.rank_kernel_input,
            ),
            (
                self.mean_full_trace_check,
                self.mean_kernel_input,
            ),
        ):
            check.toggled.connect(field.setDisabled)
            check.toggled.connect(self.on_baseline_changed)
            check.toggled.connect(self.sync_rolling_window)
        self.denoising_combo.currentIndexChanged.connect(
            lambda _: self.on_denoising_changed(reset_views=True)
        )
        for field in (
            self.denoising_cutoff_input,
            self.denoising_order_input,
            self.denoising_level_input,
        ):
            field.editingFinished.connect(self.on_denoising_changed)
        self.denoising_wavelet_combo.currentIndexChanged.connect(
            self.on_denoising_changed
        )
        self.denoising_threshold_combo.currentIndexChanged.connect(
            self.on_denoising_changed
        )
        self.filter_after_downsampling_check.toggled.connect(self.on_denoising_changed)
        self.slice_points_check.toggled.connect(self.on_denoising_changed)
        self.btn_prev_trace.clicked.connect(self.on_prev_trace_clicked)
        self.btn_next_trace.clicked.connect(self.on_next_trace_clicked)
        self.trace_view_combo.currentIndexChanged.connect(self.on_trace_view_changed)
        self.show_baseline_check.toggled.connect(self.on_trace_view_changed)
        self.show_events_check.toggled.connect(self.refresh_trace_plot)
        self.btn_detect_this_trace.clicked.connect(self.on_detect_this_trace_clicked)
        self.btn_detect_all_traces.clicked.connect(self.on_detect_all_traces_clicked)
        self.automatic_plotting_check.toggled.connect(
            self.plotting_progress_panel.setVisible
        )
        self.btn_pause_automatic.clicked.connect(self.on_pause_automatic_clicked)
        self.btn_resume_automatic.clicked.connect(self.on_resume_automatic_clicked)
        self.btn_stop_automatic.clicked.connect(self.on_stop_automatic_clicked)
        self.btn_prev_event.clicked.connect(self.on_prev_event_clicked)
        self.btn_next_event.clicked.connect(self.on_next_event_clicked)
        self.event_view_combo.currentIndexChanged.connect(self.on_event_view_changed)
        self.event_corrected_check.toggled.connect(self.on_event_view_changed)
        self.btn_reject_event.clicked.connect(self.on_reject_event_clicked)
        self.btn_accept_event.clicked.connect(self.on_accept_event_clicked)
        self.btn_reject_trace.clicked.connect(self.on_reject_trace_clicked)
        self.btn_clear_events.clicked.connect(self.on_clear_events_clicked)
        self.continuous_detection_check.toggled.connect(
            self.on_continuous_detection_toggled
        )
        self.btn_send_to_tab1.clicked.connect(self.on_send_to_tab1_clicked)
        self.btn_filter_current_trace.clicked.connect(
            self.on_filter_current_trace_clicked
        )
        self.btn_filter_all_events.clicked.connect(self.on_filter_all_events_clicked)
        self.btn_key_controls.clicked.connect(self.on_key_controls_clicked)
        self.file_list.itemClicked.connect(self.on_input_file_clicked)
        self.file_list.currentRowChanged.connect(self.update_file_inclusion)
        self.btn_toggle_file_inclusion.clicked.connect(
            self.on_toggle_file_inclusion_clicked
        )

        # Use the settings-dialog controls as the sources: compact entries
        # already forward their edits there, so they must not trigger twice.
        fields = [self.time_increment_input, self.rolling_window_input]
        combos = []
        checks = [self.filter_new_events_check]
        for group in (
            self.preprocessing_group, self.baseline_group,
            self.extended_detection_group, self.other_settings_group,
            self.event_filter_group,
        ):
            fields.extend(group.findChildren(QLineEdit))
            combos.extend(group.findChildren(QComboBox))
            checks.extend(group.findChildren(QCheckBox))
        self._detection_parameter_readers = (
            [field.text for field in fields if field is not self.rolling_window_input]
            + [combo.currentIndex for combo in combos]
            + [check.isChecked for check in checks]
        )
        self._detection_parameter_values = tuple(
            read() for read in self._detection_parameter_readers
        )
        for widgets, signal in (
            (fields, "editingFinished"), (combos, "currentIndexChanged"),
            (checks, "toggled"),
        ):
            for widget in widgets:
                getattr(widget, signal).connect(self.on_detection_parameters_changed)

    def on_detection_parameters_changed(self, *_):
        """Re-detect a committed edit; return whether detection handled the refresh."""
        values = tuple(read() for read in self._detection_parameter_readers)
        if values == self._detection_parameter_values:
            return False  # Enter followed by focus loss is still just one edit.
        self._detection_parameter_values = values
        if (
            not self.continuous_detection_check.isChecked()
            or self._plotting_run is not None
            or self._file_operations
            or self.traces_manager is None
            or not self.tdms_files
            or not self.traces_manager[self.current_trace_idx].include
        ):
            return False
        self.on_detect_this_trace_clicked()
        return True

    # -------------------------------
    # Parameter helpers
    # -------------------------------
    def read_event_filters(self):
        limits = {}
        for key, (check, lower_field, upper_field) in self.filter_fields.items():
            if not check.isChecked():
                continue
            lower = float(lower_field.text().strip() or "-inf")
            upper = float(upper_field.text().strip() or "inf")
            if np.isnan(lower) or np.isnan(upper) or lower > upper:
                raise ValueError(
                    f"{check.text()}: lower limit must be <= upper limit; NaN is invalid."
                )
            limits[key] = (lower, upper)
        return limits

    def on_filter_current_trace_clicked(self):
        """Re-filter the displayed trace without changing other reviews."""
        if (
            self._plotting_is_running()
            or self.event_manager is None
            or self.traces_manager is None
        ):
            return
        found = self.events_in_trace(self.traces_manager[self.current_trace_idx])
        self.apply_manual_filters(found)

    def on_filter_all_events_clicked(self):
        """Replace all manual assignments only after the user confirms."""
        if self._plotting_is_running() or self.event_manager is None or not self.events:
            return
        try:
            limits = self.read_event_filters()
        except ValueError as exc:
            self.warning(f"Invalid event filter: {exc}")
            return
        reply = QMessageBox.question(
            self,
            "Override manual assignments?",
            "Applying filters to all detected events will override manual accept/reject "
            "assignments, including rejected traces.\n\nDo you want to continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.apply_manual_filters(self.events, limits=limits, override_manual=True)

    def apply_manual_filters(self, events, limits=None, override_manual=False):
        try:
            if limits is None:
                limits = self.read_event_filters()
            self.event_manager.apply_filters(
                limits, events=events, override_manual=override_manual
            )
        except ValueError as exc:
            self.warning(f"Invalid event filter: {exc}")
            return
        self.event_filters = limits
        for source in {event.file for event in events}:
            self.trace_detection_settings[source] = self.settings_with_filters(
                self.trace_detection_settings.get(source, self.event_rules or {}),
                limits,
            )
        if override_manual:
            self.rejected_trace_names.difference_update(event.file for event in events)
        self._set_event_controls_enabled(bool(self.events))
        self.refresh_trace_plot()
        self.plot_current_event()
        rejected = sum(event.reject for event in events)
        self.set_detection_status(
            f"Filters applied: {rejected} of {len(events)} event(s) rejected."
        )

    def accepted_events(self):
        included = self.included_sources()
        pending = [trace.get_name() for trace in self.traces_manager
                   if trace.read_block_reason is not None] if self.traces_manager else []
        order = self._file_order() if pending else {}
        return [
            event
            for event in self.events
            if not event.reject and event.file in included
            and not getattr(event, "source_stale", False)
            and not any(self._event_uses_source(event, source, order) for source in pending)
        ]

    def included_sources(self):
        return (
            {trace.get_name() for trace in self.traces_manager if trace.include}
            if self.traces_manager is not None
            else set()
        )

    def update_file_inclusion(self, *_):
        """Reflect the selected file's session-only inclusion flag."""
        included = self.included_sources()
        known_sources = (
            {trace.get_name() for trace in self.traces_manager}
            if self.traces_manager is not None else set()
        )
        for index, source in enumerate(self.tdms_files):
            item = self.file_list.item(index)
            if item is not None:
                font = item.font()
                font.setStrikeOut(source in known_sources and source not in included)
                item.setFont(font)
                state = self._folder_files.get(source)
                pending = state is not None and not state.ready
                item.setForeground(QBrush(QColor("#db7900")) if pending else QBrush())
                item.setToolTip(source + ("\n" + state.reason if state else ""))
        row = self.file_list.currentRow()
        selected = self.traces_manager is not None and 0 <= row < len(self.tdms_files)
        self.btn_toggle_file_inclusion.setEnabled(
            selected and not self._plotting_is_running()
        )
        self.btn_toggle_file_inclusion.setText(
            "Include file"
            if selected and not self.traces_manager[row].manual_include
            else "Exclude file"
        )
        current_included = (
            self.traces_manager is not None
            and bool(self.tdms_files)
            and self.traces_manager[self.current_trace_idx].include
        )
        self.btn_detect_this_trace.setEnabled(current_included)
        self.btn_detect_all_traces.setEnabled(bool(included) or self._folder_monitor_active())
        self._update_plotting_control_locks()

    def on_toggle_file_inclusion_clicked(self):
        if self._plotting_is_running() or self.traces_manager is None:
            return
        row = self.file_list.currentRow()
        if not 0 <= row < len(self.tdms_files):
            return
        trace = self.traces_manager[row]
        trace.include = not trace.manual_include
        self.update_file_inclusion()
        self._set_event_controls_enabled(bool(self.events))
        self.set_status(
            f"{os.path.basename(trace.get_name())}: "
            + ("included in analysis." if trace.include else "excluded from analysis.")
        )

    def current_event(self):
        if not self.events or not 0 <= self.current_event_idx < len(self.events):
            return None
        event = self.events[self.current_event_idx]
        if (
            self.traces_manager is not None
            and event.file != self.traces_manager[self.current_trace_idx].get_name()
        ):
            return None
        return event

    def build_rules(self):
        """Read the detection fields into an EventRules instance."""
        sigma = float(self.edge_sigma_input.text())
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Edge sensitivity must be finite and positive.")
        keys = [
            "decimate factor",
            "threshold",
            "dip tolerance",
            "event padding",
            "edge noise sigma",
            "join traces",
        ]
        vals = [
            self.downsample_factor(),
            -abs(float(self.threshold_input.text())),
            self.downsampled_window(self.dip_tolerance_input, odd=True),
            int(self.event_padding_input.text()),
            sigma,
            self.join_traces_check.isChecked(),
        ]
        return EventRules(keys, vals)

    def build_baseline_estimator(self):
        """Construct the baseline estimator selected in the combo box."""
        if self.estimator_combo.currentText() == MORPHOLOGICAL:
            return MorphologicalEstimator(
                kernel_size=self.downsampled_window(self.morph_kernel_input),
                smoothing=self.downsampled_smoothing(),
            )
        if self.estimator_combo.currentText() == MEAN:
            return MeanEstimator(
                kernel_size=(
                    None
                    if self.mean_full_trace_check.isChecked()
                    else self.downsampled_window(self.mean_kernel_input)
                ),
            )
        return RankEstimator(
            kernel_size=(
                None
                if self.rank_full_trace_check.isChecked()
                else self.downsampled_window(self.rank_kernel_input)
            ),
            percentile=float(self.rank_percentile_input.text()),
        )

    def baseline_window_input(self):
        return {
            RANK: self.rank_kernel_input,
            MEAN: self.mean_kernel_input,
            MORPHOLOGICAL: self.morph_kernel_input,
        }[self.estimator_combo.currentText()]

    def sync_rolling_window(self, *_):
        """The compact window follows the active estimator, including full-trace mode."""
        field = self.baseline_window_input()
        blocked = self.rolling_window_input.blockSignals(True)
        self.rolling_window_input.setText(field.text())
        self.rolling_window_input.blockSignals(blocked)
        full_trace = (
            self.rank_full_trace_check.isChecked() if self.estimator_combo.currentText() == RANK
            else self.mean_full_trace_check.isChecked() if self.estimator_combo.currentText() == MEAN
            else False
        )
        self.rolling_window_input.setEnabled(not full_trace)

    def build_denoiser(self):
        method = self.denoising_combo.currentText()
        if method == "None":
            return None
        if method == "Stationary wavelet":
            level = int(self.denoising_level_input.text())
            if not 1 <= level <= 12:
                raise ValueError(
                    "Wavelet decomposition level must be between 1 and 12."
                )
            return TraceDenoiser(
                method,
                wavelet=self.denoising_wavelet_combo.currentText(),
                level=level,
                threshold_mode=self.denoising_threshold_combo.currentData(),
            )
        order = int(self.denoising_order_input.text())
        return TraceDenoiser(
            method, cutoff_khz=float(self.denoising_cutoff_input.text()), order=order
        )

    def on_baseline_changed(self, *_):
        if self.traces_manager is None:
            return
        for trace in self.traces_manager:
            trace.baseline = None
            trace.baseline_removed = None
        if not self.on_detection_parameters_changed():
            self.on_trace_view_changed()

    def on_denoising_changed(self, *_, reset_views=False):
        method = self.denoising_combo.currentText()
        active = method != "None"
        self.denoising_stack.setCurrentIndex(
            2 if method == "Stationary wavelet" else 1 if active else 0
        )
        self.denoising_stack.setVisible(active)
        for combo, base_options, default in (
            (
                self.trace_view_combo,
                [DOWNSAMPLED, RAW, BASELINE_CORRECTED],
                DENOISED_DOWNSAMPLED,
            ),
            (self.event_view_combo, [RAW, DOWNSAMPLED], DENOISED),
            (self.send_format_combo, [RAW, DOWNSAMPLED], DENOISED),
        ):
            selected = combo.currentText()
            options = base_options + (
                [DENOISED, DENOISED_DOWNSAMPLED] if active else []
            )
            if active and reset_views:
                selected = default
            if selected not in options:
                selected = DOWNSAMPLED if selected == DENOISED_DOWNSAMPLED else RAW
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(options)
            combo.setCurrentText(selected)
            combo.blockSignals(False)
        if self.traces_manager is not None:
            self.on_baseline_changed()
            self.plot_current_event()

    def _set_event_controls_enabled(self, enabled):
        selected = enabled and self.current_event() is not None
        self.btn_prev_event.setEnabled(
            bool(self.events)
            or (
                self.continuous_detection_check.isChecked()
                and self.traces_manager is not None
                and self.current_trace_idx > 0
            )
        )
        self.btn_next_event.setEnabled(
            enabled
            or (
                self.continuous_detection_check.isChecked()
                and self.traces_manager is not None
                and self.current_trace_idx < len(self.tdms_files) - 1
            )
        )
        self.event_view_combo.setEnabled(selected)
        self.event_corrected_check.setEnabled(selected)
        can_send = bool(self.accepted_events()) and not self.sending_blocked
        self.send_format_combo.setEnabled(can_send)
        self.btn_send_to_tab1.setEnabled(can_send)
        self.btn_reject_event.setEnabled(selected)
        self.btn_accept_event.setEnabled(selected)
        self.btn_clear_events.setEnabled(bool(self.events or self.detected_trace_names))
        self.manual_filter_group.setEnabled(not self._plotting_is_running())
        self.btn_filter_all_events.setEnabled(bool(self.events))
        trace_has_events = self.traces_manager is not None and bool(self.tdms_files) and bool(
            self.events_in_trace(self.traces_manager[self.current_trace_idx])
        )
        self.btn_filter_current_trace.setEnabled(trace_has_events)
        self.update_sending_status()
        self._update_plotting_control_locks()

    def update_sending_status(self):
        count = len(self.accepted_events()) if not self.sending_blocked else 0
        self.sending_status_label.setText(
            f"Sending {count} of {len(self.events)} detected events."
        )

    def block_sending(self):
        """Keep the analysis protected while leaving trace viewing available."""
        self.sending_blocked = True
        self.btn_send_to_tab1.setEnabled(False)
        self.send_format_combo.setEnabled(False)
        self.btn_send_to_tab1.setToolTip(self.sending_blocked_message)
        self.send_format_combo.setToolTip(self.sending_blocked_message)
        self.update_sending_status()
        self.set_detection_status(self.sending_blocked_message, with_total=False)

    def set_status(self, message):
        """Report on the trace: files, navigation and previews."""
        self.status_label.setText(message)
        self.status_label.setToolTip(message)

    def set_detection_status(self, message, with_total=True):
        """Report actions beside the trace count; export totals stay in Sending."""
        self.detection_status_label.setText(message)
        self.detection_status_label.setToolTip(message)
        self.update_trace_event_count()
        self.update_sending_status()

    def update_trace_event_count(self):
        """Keep the current trace's count beside the detection status."""
        text = ""
        found = []
        if self.traces_manager is not None and 0 <= self.current_trace_idx < len(
            self.traces_manager.traces
        ):
            trace = self.traces_manager[self.current_trace_idx]
            found = self.events_in_trace(trace)
            if found or trace.get_name() in self.detected_trace_names:
                text = f"{len(found)} event(s)"
        if (
            self._uses_jb_timestamps()
            and found
            and hasattr(self, "current_ticks_index")
            and hasattr(self, "current_ticks")
            and hasattr(self, "first_timestamp")
            and len(self.current_ticks_index)
            and len(self.current_ticks)
        ):
            # Use event start to determine event timestamp
            for event in found:
                interpolated_tick_start = np.interp(
                    event.file_idx_start, self.current_ticks_index, self.current_ticks
                )
                interpolated_tick_end = np.interp(
                    event.file_idx_end, self.current_ticks_index, self.current_ticks
                )
                event.timestamp_start = interpolated_tick_start / 1000 - self.first_timestamp
                event.timestamp_end = interpolated_tick_end / 1000 - self.first_timestamp
        self.trace_event_count_label.setText(text)

    def _folder_monitor_active(self):
        return (self.update_folder_check.isChecked()
                and self.input_format_combo.currentText() == TDMS_FOLDER
                and self._selected_tdms_folder is not None
                and sys.platform == "win32")

    def _folder_update_safe(self):
        run = self._plotting_run
        return (not self._file_operations and not self._folder_scanning
                and (run is None or (run.live and run.state == "waiting")))

    def _update_folder_monitor_availability(self, *_):
        available = sys.platform == "win32" and self.input_format_combo.currentText() == TDMS_FOLDER
        self.update_folder_check.setEnabled(available)
        if not available:
            self.update_folder_check.setChecked(False)

    def _read_folder_intervals(self):
        interval = float(self.folder_refresh_input.text())
        age = float(self.folder_min_age_input.text())
        if not all(np.isfinite(value) and value > 0 for value in (interval, age)):
            raise ValueError("Folder intervals must be finite and positive.")
        if interval * 1000 > 2_147_483_647:
            raise ValueError("Folder refresh interval is too large.")
        return max(1, round(interval * 1000)), age

    def on_folder_monitor_changed(self, *_):
        self.folder_monitor_controls.setVisible(self.update_folder_check.isChecked())
        self._folder_timer.stop()
        if not self._folder_monitor_active():
            return
        try:
            interval, _ = self._read_folder_intervals()
        except ValueError as exc:
            self._warn_folder_once(str(exc))
            return
        self._folder_timer.start(interval)
        self.refresh_selected_folder()

    def _warn_folder_once(self, message):
        if message not in self._folder_warnings:
            self._folder_warnings.add(message)
            self.warning(message)

    def _event_uses_source(self, event, source, order=None):
        order = self._file_order() if order is None else order
        first = order.get(event.file)
        last = order.get(event.continues_into or event.file)
        position = order.get(source)
        return (event.file == source or (None not in (first, last, position)
                and first <= position <= last))

    def refresh_selected_folder(self, *_):
        """Poll only the explicitly selected folder, at a safe file boundary."""
        if not self._folder_monitor_active():
            return
        if not self._folder_update_safe():
            self._folder_refresh_deferred = True
            return
        self._folder_scanning = True
        try:
            _, age = self._read_folder_intervals()
            # Reuse the exact registered name even if Windows reports different
            # casing during discovery, so a physical file is never added twice.
            folder_key = os.path.normcase(self._selected_tdms_folder)
            for path in self.tdms_files:
                if os.path.normcase(os.path.dirname(os.path.abspath(path))) == folder_key:
                    self._folder_files.setdefault(path, FolderFile())
            changed, errors = scan_tdms_folder(
                self._selected_tdms_folder, self._folder_files, age
            )
            previous = set(self.tdms_files)
            selected = (self.tdms_files[self.current_trace_idx] if self.tdms_files else None)
            row = self.file_list.currentRow()
            list_selected = self.tdms_files[row] if 0 <= row < len(self.tdms_files) else None
            scroll = self.file_list.verticalScrollBar().value()
            if self.traces_manager is None:
                self.traces_manager = TracesManager()
            new = sorted(set(self._folder_files) - previous)
            for trace in traces_manager_from_filelist(new, lazy=True):
                trace.set_prefactor(self.prefactor)
                trace.set_time_increment(self._tdms_increment)
                self.traces_manager.add_trace(trace)
            self.traces_manager.traces.sort(key=lambda trace: trace.get_name())
            self.tdms_files = [trace.get_name() for trace in self.traces_manager]
            self.current_trace_idx = self.tdms_files.index(selected) if selected in self.tdms_files else 0
            self.traces_manager.current_file_idx = self.current_trace_idx if self.tdms_files else None
            if self._measurement_source is None and self.tdms_files:
                self._measurement_source = self.tdms_files[0]
            gates_changed = False
            order = self._file_order()
            for trace in self.traces_manager:
                path = trace.get_name()
                state = self._folder_files.get(path)
                if state is None:
                    continue
                reason = None if state.ready else state.reason
                if trace.read_block_reason != reason:
                    gates_changed = True
                if path in changed or reason is not None:
                    trace.unload()
                if path in changed:
                    trace.experiment_time_offset = None
                    if self.event_manager is not None:
                        self.event_manager.experiment_time_offsets.pop(path, None)
                    for event in self.events:
                        if self._event_uses_source(event, path, order):
                            event.source_stale = True
                    self.trace_detection_settings.pop(path, None)
                trace.read_block_reason = reason
            if new or gates_changed or changed:
                self.traces_manager.clear_context_cache()
                for trace in self.traces_manager:
                    trace.baseline = trace.baseline_removed = None
            self.detected_traces = {i for i, path in enumerate(self.tdms_files)
                                    if path in self.detected_trace_names}
            # Rebuild list entries without navigation or changing the plot ranges.
            self.file_list.blockSignals(True)
            try:
                self.file_list.clear()
                self.file_list.addItems([os.path.basename(path) for path in self.tdms_files])
                self.file_list.setCurrentRow(
                    self.tdms_files.index(list_selected) if list_selected in self.tdms_files else -1
                )
            finally:
                self.file_list.blockSignals(False)
            self.file_list.verticalScrollBar().setValue(scroll)
            self.update_input_file_details(self._selected_tdms_folder)
            self._set_trace_controls_enabled(bool(self.tdms_files))
            self._set_event_controls_enabled(bool(self.events))
            if selected in self._folder_files and (selected in changed or not self._folder_files[selected].ready):
                self._reset_trace_plot()
                self.set_status(self._folder_files[selected].reason if selected not in changed
                                else "Recording changed; cached preview cleared.")
            if changed:
                self.set_detection_status(
                    "Recording changed: affected events are stale and cannot be sent. Re-detect them."
                )
                self.plot_current_event()
            run = self._plotting_run
            if run is not None and run.live:
                run.live_sources.update(new)
                run.end = len(self.tdms_files)
                if run.last_source is not None:
                    run.last_index = self.tdms_files.index(run.last_source)
                if any(trace.include and trace.get_name() in run.live_sources
                       and trace.get_name() not in run.attempted_sources
                       for trace in self.traces_manager):
                    run.state = "running"
                    self._plotting_timer.start(0)
            for error in errors:
                self._warn_folder_once(error)
        except (OSError, ValueError) as exc:
            self._warn_folder_once(f"Could not update selected TDMS folder: {exc}")
        finally:
            self._folder_scanning = False

    def _refresh_file_list(self, folder=None):
        self.file_list.clear()
        self.file_list.addItems([os.path.basename(f) for f in self.tdms_files])
        for index, source in enumerate(self.tdms_files):
            self.file_list.item(index).setToolTip(source)
        self.update_input_file_details(folder)
        self.update_file_inclusion()
        self.set_status(f"{len(self.tdms_files)} file(s) selected.")

    def update_input_file_details(self, folder=None):
        self.input_file_count_label.setText(f"{self.file_list.count()} files in folder")
        if not self.tdms_files and folder is None:
            text = "No folder selected."
        else:
            if folder is None:
                name = self.tdms_files[0]
                path = getattr(self.abf_sources.get(name), "path", name)
                folder = os.path.dirname(os.path.abspath(path))
            text = f"Current folder: {folder}"
        self.current_folder_label.setText(text)
        self.current_folder_label.setToolTip(text)
        self.input_folder = os.fspath(folder) if folder is not None else None
        if self.parent is not None:
            self.parent.update_window_title()

    def on_input_file_clicked(self, item):
        """Load a selected recording, using the same continuous mode as q/e."""
        index = self.file_list.row(item)
        if self.traces_manager is not None and 0 <= index < len(self.tdms_files):
            if self.traces_manager[index].include:
                self.navigate_to_trace(index)
            else:
                self.show_trace(index)

    def _set_trace_controls_enabled(self, enabled):
        self.btn_prev_trace.setEnabled(enabled)
        self.btn_next_trace.setEnabled(enabled)
        self.trace_view_combo.setEnabled(enabled)
        self.show_events_check.setEnabled(enabled)
        self.show_baseline_check.setEnabled(
            enabled and self.trace_view_combo.currentText() != BASELINE_CORRECTED
        )
        self.btn_detect_this_trace.setEnabled(enabled)
        self.btn_detect_all_traces.setEnabled(enabled)
        self.btn_reject_trace.setEnabled(enabled)
        self.update_file_inclusion()
        self._update_plotting_control_locks()

    # -------------------------------
    # Trace access and navigation
    # -------------------------------
    def on_flip_traces_changed(self, checked):
        self.prefactor = -1 if checked else 1
        if self.traces_manager is not None:
            for trace in self.traces_manager:
                trace.set_prefactor(self.prefactor)
            self.traces_manager.clear_context_cache()
            if not self.on_detection_parameters_changed():
                self.refresh_trace_plot()

    def _show_time_increment(self, increment):
        blocked = self.time_increment_input.blockSignals(True)
        self.time_increment_input.setText(f"{increment:.3g}")
        self.time_increment_input.blockSignals(blocked)
        self.update_sample_readouts()

    def format_time_increment(self):
        increment = self.read_time_increment()
        if increment is not None:
            self._show_time_increment(increment)

    def on_time_increment_changed(self):
        # ABF keeps its acquisition rate; its display must not change TDMS timing.
        if (
            self.tdms_files
            and self.tdms_files[self.current_trace_idx] in self.abf_sources
        ):
            return
        try:
            increment = float(self.time_increment_input.text())
        except ValueError:
            return
        if np.isfinite(increment) and increment > 0:
            self.set_tdms_time_increment(increment, update_display=False)

    def set_tdms_time_increment(self, increment, sync_tab1=True, update_display=True):
        """Change the global TDMS clock, including the gaps between recordings."""
        multiplier = increment / self._tdms_increment
        self._tdms_increment = increment
        if self.traces_manager is not None:
            for trace in self.traces_manager:
                if trace.get_name() not in self.abf_sources:
                    trace.set_time_increment(increment)
        for event in self.events:
            if event.file not in self.abf_sources:
                factor = event.downsample_factor
                event.time_increment_raw = increment
                event.time_increment_ds = increment * factor
        if self.event_manager is not None:
            for source in self.event_manager.experiment_time_offsets:
                if source not in self.abf_sources:
                    self.event_manager.experiment_time_offsets[source] *= multiplier
        if update_display and not (
            self.tdms_files
            and self.tdms_files[self.current_trace_idx] in self.abf_sources
        ):
            self._show_time_increment(increment)
        plot1 = getattr(self.parent, "plot1", None)
        if sync_tab1 and plot1 is not None and plot1._tab0_export_factor is not None:
            plot1.set_sample_rate(
                1.0 / (increment * 1000.0 * plot1._tab0_export_factor), sync_tab0=False
            )

    def read_time_increment(self):
        """Parse the time increment field, warning and returning None if invalid."""
        text = self.time_increment_input.text()
        try:
            increment = float(text)
        except ValueError:
            self.warning(f"Time increment is not a number: {text!r}")
            return None
        if not np.isfinite(increment) or increment <= 0:
            self.warning(
                f"Time increment must be finite and positive, got {increment}."
            )
            return None
        return increment

    @_file_list_operation
    def rebuild_traces_manager(self):
        """Rebuild the (lazy) traces manager from the current file selection.

        TDMS samples and timing load together when first used.

        Adding files re-sorts the list, so the recorded trace positions no longer
        mean what they did and are dropped; the events themselves are keyed by
        file name and stay valid.
        """
        inclusion = (
            {trace.get_name(): trace.manual_include for trace in self.traces_manager}
            if self.traces_manager is not None
            else {}
        )
        cached_offsets = (
            {trace.get_name(): trace.experiment_time_offset
             for trace in self.traces_manager
             if trace.get_name() not in self.abf_sources
             and trace.experiment_time_offset is not None}
            if self.traces_manager is not None else {}
        )
        self.detected_traces = {
            index
            for index, name in enumerate(self.tdms_files)
            if name in self.detected_trace_names
        }
        if not self.tdms_files:
            self.traces_manager = None
            self.current_trace_idx = 0
            self._set_trace_controls_enabled(False)
            self.trace_plot.clear()
            return

        progress = QProgressDialog("Loading file overview...", "", 0, 0, self)
        progress.setWindowTitle("Loading files")
        progress.setCancelButton(None)
        progress.setModal(True)
        progress.setMinimumDuration(0)
        progress.show()

        def refresh_progress():
            QApplication.processEvents(
                QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
            )

        refresh_progress()
        try:
            self.traces_manager = traces_manager_from_filelist(
                [name for name in self.tdms_files if name not in self.abf_sources],
                lazy=True,
                progress_callback=refresh_progress,
            )
            for name in self.tdms_files:
                if name in self.abf_sources:
                    source = self.abf_sources[name]
                    trace = Trace(None, name, loader=source.load)
                    trace.abf_source = source
                    trace.set_time_increment(source.increment)
                    self.traces_manager.add_trace(trace)
                    refresh_progress()
            self.traces_manager.traces.sort(key=lambda trace: trace.get_name())
            apply_abf_timing(self.traces_manager.traces)
            for trace in self.traces_manager:
                trace.set_prefactor(self.prefactor)
                state = self._folder_files.get(trace.get_name())
                if state is not None and not state.ready:
                    trace.read_block_reason = state.reason
                if trace.get_name() in cached_offsets:
                    trace.experiment_time_offset = cached_offsets[trace.get_name()]
            if self._timing_reference_increment is None:
                tdms = next(
                    (trace.get_name() for trace in self.traces_manager
                     if trace.get_name() not in self.abf_sources
                     and trace.read_block_reason is None),
                    None,
                )
                if tdms is not None:
                    try:
                        channel = select_tdms_channel(TdmsFile.read_metadata(tdms))
                        reference = float(channel.properties["wf_increment"])
                        if np.isfinite(reference) and reference > 0:
                            self._timing_reference_increment = reference
                    except (KeyError, ValueError, OSError):
                        pass
            if self.event_manager is not None:
                self._update_event_manager_timing(self.event_manager)
            for trace in self.traces_manager:
                trace.include = inclusion.get(trace.get_name(), True)
                if trace.get_name() not in self.abf_sources:
                    trace.set_time_increment(self._tdms_increment)
            self.current_trace_idx = 0
            self._set_trace_controls_enabled(True)
            # Get the timestamp for the start of the measurement
            if self._uses_jb_timestamps():
                try:
                    self.ticks_manager = traces_manager_from_filelist(
                        [name for name in self.tick_files],
                        lazy=True,
                        progress_callback=refresh_progress,
                    )
                    self.ticks_manager.traces.sort(key=lambda trace: trace.get_name())
                    first_tick_file = self.ticks_manager[0]
                    tick_samples = first_tick_file.get_data()
                    self.first_timestamp = tick_samples[0] / 1000
                except Exception as exc:
                    self.warning(f"Could not build ticks manager.")
                    return
        finally:
            progress.close()
        if any(trace.include for trace in self.traces_manager):
            self.navigate_to_trace(0)
        else:
            self.show_trace(0)

    def current_trace(self):
        """The trace being viewed, with the current time increment applied."""
        if self.traces_manager is None or not len(self.tdms_files):
            return None
        trace = self.traces_manager[self.current_trace_idx]
        if trace.get_name() in self.abf_sources:
            source = self.abf_sources[trace.get_name()]
            increment = source.increment
        else:
            increment = self._tdms_increment
        self._show_time_increment(increment)
        trace.set_time_increment(increment)
        return trace

    @_file_list_operation
    def show_trace(self, index):
        """Switch to `index`, releasing every other trace, and plot it."""
        if self.traces_manager is None or not len(self.tdms_files):
            return
        index = max(0, min(index, len(self.tdms_files) - 1))
        self.current_trace_idx = index
        self.traces_manager.switch_trace(index)

        # Keep only the trace on screen in memory; re-reading a file costs
        # milliseconds, so this bounds usage no matter how many files are loaded.
        for position, trace in enumerate(self.traces_manager):
            if position != index:
                trace.unload()

        self.file_list.setCurrentRow(index)
        self.update_file_inclusion()
        if self.traces_manager[index].read_block_reason is not None:
            self._reset_trace_plot()
            self.event_plot.clear()
            self.set_status(self.traces_manager[index].read_block_reason)
            return
        if self.current_event() is None:
            self.current_event_idx = next(
                (
                    position
                    for position, event in enumerate(self.events)
                    if event.file == self.traces_manager[index].get_name()
                ),
                0,
            )
        self.refresh_trace_plot()
        self.plot_current_event()
        self._set_event_controls_enabled(bool(self.events))

    def _capture_plot_view(self, plot):
        if not self.reset_view_check.isChecked() and plot in self._plots_with_data:
            return plot.getViewBox().viewRange()
        return None

    def fit_plots_to_trace(self):
        """Fit both displayed plots without changing the automatic-fit preference."""
        curves = self.trace_plot.listDataItems()
        if curves:
            # Clip-to-view can hide the rest of the recording from autoRange.
            # The first curve retains the full timebase of the displayed trace.
            timebase = curves[0].xData
            x_range = (timebase[0], timebase[-1]) if len(timebase) else None
            self._restore_plot_view(self.trace_plot, None, x_range=x_range)
        if self.event_plot.listDataItems():
            self._restore_plot_view(self.event_plot, None)

    def _restore_plot_view(self, plot, previous, x_range=None):
        if previous is None:
            plot.enableAutoRange()
            if x_range is None:
                plot.autoRange()
            else:
                # Clipped curves can report only the previously visible span.
                # Restore the full timebase before measuring the y bounds.
                plot.setXRange(*x_range)
                plot.getViewBox().updateAutoRange()
            if plot is self.trace_plot:
                bottom, top = plot.getViewBox().viewRange()[1]
                plot.setYRange(bottom, top + 0.05 * (top - bottom), padding=0)
        else:
            plot.setRange(
                xRange=previous[0], yRange=previous[1], padding=0, disableAutoRange=True
            )
        self._plots_with_data.add(plot)

    @pyqtSlot()
    @_file_list_operation
    def refresh_trace_plot(self):
        """Redraw the trace plot. The only way the plot is ever drawn.

        What appears is determined by the view combo, Show baseline and Show
        events, so the controls cannot disagree with the plot. Detection is
        unaffected by the choice: it always works from the downsampled, baseline
        corrected signal.
        """
        view = self.trace_view_combo.currentText()
        with_baseline = self.show_baseline_check.isChecked()
        needs_baseline = with_baseline or view != RAW

        previous_view = self._capture_plot_view(self.trace_plot)
        trace = self.current_trace()
        self.update_trace_event_count()
        self._reset_trace_plot()
        if trace is None:
            return
        if trace.read_block_reason is not None:
            self.set_status(trace.read_block_reason)
            return
        if needs_baseline:
            trace = self.ensure_prepared(trace)
            if trace is None:
                return

        try:
            samples, timebase = self.trace_view_data(trace, view)
        except Exception as exc:
            self.warning(f"Could not read {os.path.basename(trace.get_name())}: {exc}")
            return

        if self._uses_jb_timestamps():
            try:
                tick_file = self.ticks_manager[self.current_trace_idx]
                tick_samples = tick_file.get_data()
                self.current_ticks = tick_samples
                self.current_ticks_index = [
                    tick_idx * len(samples) / len(tick_samples)
                    for tick_idx in range(0,len(tick_samples))
                ]
            except Exception as exc:
                self.warning(
                    f"Could not read {os.path.basename(tick_file.get_name())}: {exc}"
                )
                return

        self.trace_plot.plot(timebase, samples, pen="k", name=view)

        if with_baseline and view != BASELINE_CORRECTED:
            # Estimated in downsampled space, so drawn on its own timebase; both
            # are in seconds, so it overlays the raw trace correctly too.
            self.trace_plot.plot(
                trace.get_timebase(downsampled=True),
                trace.baseline,
                pen=pg.mkPen("#0080ff", width=2.5),
                name="Baseline",
            )

        if view == BASELINE_CORRECTED:
            # The threshold is compared against this signal and no other.
            self.add_threshold_line()

        found = self.events_in_trace(trace) if self.events else []
        if found and self.show_events_check.isChecked():
            self.draw_event_overlays(found)

        self.set_status(self._trace_description(trace))
        self._restore_plot_view(
            self.trace_plot, previous_view,
            x_range=(timebase[0], timebase[-1]) if len(timebase) else None,
        )

    def _reset_trace_plot(self):
        """Clear the trace plot and its legend entries together."""
        legend = self.trace_plot.plotItem.legend
        if legend is not None:
            legend.clear()
        self.trace_plot.clear()
        # Cleared along with everything else; rebuilt by refresh_trace_plot.
        self.current_event_region = None
        self.current_event_arrow = None
        self.threshold_line = None

    def _trace_description(self, trace):
        return (
            f"Trace {self.current_trace_idx + 1}/{len(self.tdms_files)}: "
            f"{os.path.basename(trace.get_name())}"
        )

    # -------------------------------
    # Baseline estimation
    # -------------------------------
    @_file_list_operation
    def prepare_current_trace(self):
        """Preprocess the current trace, then estimate and remove its baseline.

        Returns the prepared Trace, or None if a parameter was invalid. The work
        is redone on every call so a preview always reflects the fields as they
        stand, and it leaves the trace in the state event detection expects.
        """
        trace = self.current_trace()
        if trace is None:
            return None

        if trace.read_block_reason is not None:
            self.set_status(trace.read_block_reason)
            return None

        try:
            extractor = EventExtractor(
                self.traces_manager,
                self.build_rules(),
                self.build_baseline_estimator(),
                denoiser=self.build_denoiser(),
                filter_after_downsampling=self.filter_after_downsampling_check.isChecked(),
                slice_points=self.slice_points_check.isChecked(),
            )
        except ValueError as exc:
            self.warning(f"Invalid parameter: {exc}")
            return None

        try:
            extractor.prepare_trace(trace)
        except Exception as exc:
            self.warning(f"Could not estimate the baseline: {exc}")
            return None
        return trace

    # -------------------------------
    # Event detection
    # -------------------------------
    def build_extractor(self):
        """EventExtractor over the current traces, or None if a field is invalid."""
        if self.traces_manager is None:
            self.warning("Select at least one input file first.")
            return None
        try:
            return EventExtractor(
                self.traces_manager,
                self.build_rules(),
                self.build_baseline_estimator(),
                denoiser=self.build_denoiser(),
                filter_after_downsampling=self.filter_after_downsampling_check.isChecked(),
                slice_points=self.slice_points_check.isChecked(),
            )
        except ValueError as exc:
            self.warning(f"Invalid parameter: {exc}")
            return None

    def detection_settings(self, extractor):
        """Record rules and estimator settings for each detected source."""
        estimator = extractor.baseline_estimator
        return {
            **dict(extractor.rules),
            "filter after downsampling": extractor.filter_after_downsampling,
            "slice points": extractor.slice_points,
            "trace prefactor": self.prefactor,
            "estimator": estimator.name,
            **{f"estimator {k}": v for k, v in estimator.get_settings().items()},
        }

    @staticmethod
    def settings_with_filters(settings, limits):
        """Keep the filter ranges actually applied with the detection settings."""
        settings = deepcopy(settings)
        settings.pop("filters", None)
        if limits:
            settings["filters"] = {
                name: {"min": lower, "max": upper}
                for name, (lower, upper) in limits.items()
            }
        return settings

    def detection_parameters_for_events(self, events):
        """Keep one global snapshot rather than growing per-source HDF metadata."""
        sources = dict.fromkeys(event.file for event in events)
        parameters = {
            source: deepcopy(
                self.trace_detection_settings.get(source, self.event_rules or {})
            )
            for source in sources
        }
        first = next(iter(parameters.values()), {})
        if all(settings == first for settings in parameters.values()):
            return first
        return self.settings_with_filters(
            self.event_rules or next(reversed(parameters.values())), self.event_filters
        )

    def _update_event_manager_timing(self, manager):
        """Scale cached source offsets without loading any additional files."""
        if self.traces_manager is not None:
            for trace in self.traces_manager:
                if trace.experiment_time_offset is not None:
                    manager.experiment_time_offsets[trace.get_name()] = (
                        trace.experiment_time_offset
                        * (
                            self._tdms_increment
                            / (self._timing_reference_increment or 1e-6)
                            if trace.get_name() not in self.abf_sources
                            else 1.0
                        )
                    )

    def set_events(
        self,
        event_manager,
        detected_traces=(),
        rules=None,
        filter_limits=None,
        analysis_mode="manual",
    ):
        """Adopt a freshly detected set of events and refresh the event view.

        `detected_traces` includes empty traces, so continuous navigation does
        not process them twice. Record detection settings for each source.
        Optional filter limits are used by automatic detection only.
        """
        self.event_manager = event_manager
        self._update_event_manager_timing(event_manager)
        self.analysis_mode = analysis_mode
        self.event_filters = filter_limits or {}
        if filter_limits is not None:
            event_manager.apply_filters(filter_limits)
            if rules is not None:
                rules = self.settings_with_filters(rules, filter_limits)
        self.events = list(event_manager.events.values())
        self.join_events_between_traces()
        self.detected_traces = set(detected_traces)
        self.event_rules = dict(rules) if rules is not None else None
        self.detected_trace_names = {event.file for event in self.events}
        if self.traces_manager is not None:
            self.detected_trace_names.update(
                self.traces_manager[index].get_name() for index in self.detected_traces
            )
        self.trace_detection_settings = (
            {name: dict(rules) for name in self.detected_trace_names}
            if rules is not None
            else {}
        )
        self.rejected_trace_names.clear()
        self.current_event_idx = 0
        self._set_event_controls_enabled(bool(self.events))
        self.update_trace_event_count()
        self.plot_current_event()

    def join_events_between_traces(self):
        """Join events left open where one file ends and the next begins.

        Run over everything detected so far rather than the latest trace alone,
        because the two halves of a split event arrive from separate runs, in
        whatever order the traces were visited.
        """
        if not self.join_traces_check.isChecked() or self.traces_manager is None:
            return 0
        stale = [event for event in self.events if getattr(event, "source_stale", False)]
        current = [event for event in self.events if not getattr(event, "source_stale", False)]
        self.events, joins = join_open_events(current, self.traces_manager)
        self.events.extend(stale)
        return joins

    def _file_order(self):
        """File names in the order they were loaded, for spanning lookups."""
        if self.traces_manager is None:
            return {}
        return {trace.get_name(): index
                for index, trace in enumerate(self.traces_manager)}

    def _drop_events_joined_through(self, source_name):
        """Discard joined events that run through a file being re-detected.

        The half that came from `source_name` lives inside such an event, so
        replacing that file's results would otherwise leave it stale. The files
        it covered are marked undetected again so they are detected afresh.
        """
        order = self._file_order()
        position = order.get(source_name)
        if position is None:
            return
        kept, stale = [], set()
        for event in self.events:
            first = order.get(event.file)
            last = order.get(event.continues_into) if event.continues_into else first
            if first is not None and last is not None and first <= position <= last:
                stale.update(name for name, index in order.items()
                             if first <= index <= last)
            else:
                kept.append(event)
        self.events = kept
        for name in stale - {source_name}:
            self.detected_trace_names.discard(name)
            index = order.get(name)
            if index is not None:
                self.detected_traces.discard(index)

    def events_in_trace(self, trace):
        """The detected events that came from `trace`."""
        return [event for event in self.events if event.file == trace.get_name()]

    def ensure_prepared(self, trace):
        """Return `trace` with downsampled and baseline corrected data available.

        Recomputes if the trace has not been processed yet, or was released after
        a run across all traces.
        """
        if trace.downsampled is not None and trace.baseline_removed is not None:
            return trace
        return self.prepare_current_trace()

    def trace_view_data(self, trace, view):
        """Samples and matching timebase for the selected trace representation."""
        if view == RAW:
            return trace.get_data(), trace.get_timebase()
        if view == DENOISED:
            return trace.get_denoised_raw(), trace.get_timebase()
        timebase = trace.get_timebase(downsampled=True)
        if view == DOWNSAMPLED:
            return trace.get_downsampled(), timebase
        if view == DENOISED_DOWNSAMPLED:
            return trace.get_denoised_downsampled(trace.downsample_factor), timebase
        return trace.get_baseline_removed_data(), timebase

    def draw_event_overlays(self, found):
        """Shade the detected events and mark the one on display."""
        if not self.show_events_check.isChecked():
            return
        for event in found:
            color = REJECTED_EVENT_COLOR if event.reject else ACCEPTED_EVENT_COLOR
            region = pg.LinearRegionItem(
                self._event_span(event),
                movable=False,
                brush=pg.mkBrush(*color, 40),
                pen=pg.mkPen(*color),
            )
            region.setZValue(-10)
            self.trace_plot.addItem(region)

        # Sits above the other events so the one on display stands out.
        self.current_event_region = pg.LinearRegionItem(
            (0, 0),
            movable=False,
            brush=pg.mkBrush(*ACCEPTED_EVENT_COLOR, 90),
            pen=pg.mkPen(*ACCEPTED_EVENT_COLOR),
        )
        self.current_event_region.setZValue(-5)
        self.trace_plot.addItem(self.current_event_region)

        # angle=-90 points the arrow down, with its body above the tip.
        self.current_event_arrow = pg.ArrowItem(
            angle=-90,
            headLen=32 * 0.7,
            headWidth=22 * 0.7,
            tailLen=16 * 0.7,
            tailWidth=5 * 0.7,
            brush=pg.mkBrush(*CURRENT_EVENT_COLOR),
            pen=pg.mkPen(*CURRENT_EVENT_COLOR),
        )
        self.current_event_arrow.setZValue(10)
        self.trace_plot.addItem(self.current_event_arrow, ignoreBounds=True)

        self.update_current_event_highlight()

    def _event_span(self, event):
        """The event's start/end times, retaining exact raw limits when available.

        An event joined across a file boundary carries on past the end of the
        trace it started in, so the span is clipped to that trace: the plot can
        only show the part of it that is on screen.
        """
        if event.raw_coords is not None:
            start, end = event.raw_file_coords()
            span = start * event.time_increment_raw, end * event.time_increment_raw
        else:
            span = (
                event.file_idx_start * event.time_increment_ds,
                event.file_idx_end * event.time_increment_ds,
            )
        if event.continues_into is None:
            return span
        trace = self.current_trace()
        if trace is None or trace.get_name() != event.file:
            return span
        if trace.read_block_reason is not None:
            return span
        limit = (len(trace.get_data()) - 1) * event.time_increment_raw
        return span[0], min(span[1], limit)

    def current_event_span(self):
        """Span of the displayed event, or None if it is not on the plotted trace."""
        if not self.events or self.traces_manager is None:
            return None
        event = self.events[self.current_event_idx]
        if event.file != self.traces_manager[self.current_trace_idx].get_name():
            return None
        return self._event_span(event)

    def update_current_event_highlight(self):
        """Mark where the event on display sits within the trace plot.

        Both markers hide when the displayed event came from a different trace
        than the one currently plotted.
        """
        markers = [self.current_event_region, self.current_event_arrow]
        if not any(markers):
            return

        span = self.current_event_span() if self.show_events_check.isChecked() else None
        if span is None:
            for marker in markers:
                if marker is not None:
                    marker.setVisible(False)
            return

        if self.current_event_region is not None:
            color = (
                REJECTED_EVENT_COLOR
                if self.events[self.current_event_idx].reject
                else ACCEPTED_EVENT_COLOR
            )
            self.current_event_region.setBrush(pg.mkBrush(*color, 90))
            for line in self.current_event_region.lines:
                line.setPen(pg.mkPen(*color))
            self.current_event_region.setRegion(span)
            self.current_event_region.setVisible(True)
        if self.current_event_arrow is not None:
            self.current_event_arrow.setStyle(
                brush=pg.mkBrush(*CURRENT_EVENT_COLOR),
                pen=pg.mkPen(*CURRENT_EVENT_COLOR),
            )
            self.current_event_arrow.setVisible(True)
            self.position_current_event_arrow(span)

    def position_current_event_arrow(self, span=None):
        """Hang the arrow from the top of the axes, above the event's midpoint."""
        arrow = self.current_event_arrow
        if arrow is None or not arrow.isVisible():
            return
        if span is None:
            span = self.current_event_span()
            if span is None:
                return

        view_box = self.trace_plot.getViewBox()
        top = view_box.viewRange()[1][1]
        pixel_height = view_box.viewPixelSize()[1]
        # Align the top of the arrow's tail with the top edge of the plot.
        marker_height = arrow.opts["headLen"] + arrow.opts["tailLen"]
        arrow.setPos((span[0] + span[1]) / 2, top - marker_height * pixel_height)

    def on_trace_range_changed(self, *args):
        """Keep the arrow pinned to the top of the axes when the view moves."""
        self.position_current_event_arrow()

    def event_at(self, x):
        """The displayed trace's event whose highlight covers `x`, if any.

        Spans are widened by a few pixels so that brief events stay clickable
        when the whole trace is in view, and the nearest match wins where
        neighbouring events overlap.
        """
        if (
            not self.show_events_check.isChecked()
            or not self.events
            or self.traces_manager is None
        ):
            return None

        tolerance = 4 * self.trace_plot.getViewBox().viewPixelSize()[0]
        hits = []
        for event in self.events_in_trace(self.traces_manager[self.current_trace_idx]):
            start, end = self._event_span(event)
            if start - tolerance <= x <= end + tolerance:
                hits.append((abs(x - (start + end) / 2), event))
        if not hits:
            return None
        return min(hits, key=lambda hit: hit[0])[1]

    def on_trace_plot_clicked(self, mouse_event):
        """Show the event whose highlight was clicked in the trace plot."""
        if (
            self._plotting_is_running()
            or mouse_event.button() != Qt.MouseButton.LeftButton
        ):
            return

        position = self.trace_plot.getViewBox().mapSceneToView(mouse_event.scenePos())
        event = self.event_at(position.x())
        if event is None:
            return

        self.show_event(self.events.index(event))

    def event_view_data(self, event):
        """Samples and time increment for the chosen representation.

        The correction offered here is the offset correction that gets exported,
        not the estimator correction that detection thresholds against.
        """
        corrected = self.event_corrected_check.isChecked()
        view = self.event_view_combo.currentText()
        if view in (DENOISED, DENOISED_DOWNSAMPLED):
            self.prepare_event_denoising(event)
            downsampled = view == DENOISED_DOWNSAMPLED
            return (
                event.denoised_samples(downsampled, corrected),
                event.time_increment_ds if downsampled else event.time_increment_raw,
            )
        if self.event_view_combo.currentText() == RAW:
            samples = event.raw_offset_corrected() if corrected else event.raw
            return samples, event.time_increment_raw
        samples = event.ds_offset_corrected() if corrected else event.ds
        return samples, event.time_increment_ds

    def prepare_event_denoising(self, event, denoiser=None):
        """Use the current filter on the full source, then copy this event's window."""
        denoiser = self.build_denoiser() if denoiser is None else denoiser
        index = self.trace_index_for(event)
        if index is None or denoiser is None:
            raise ValueError(
                "Select a denoising method and an available source trace first."
            )
        options = dict(
            filter_after_downsampling=self.filter_after_downsampling_check.isChecked(),
            slice_points=self.slice_points_check.isChecked(),
        )
        key = ((denoiser, event.time_increment_raw, *options.values()), event.downsample_factor)
        if event.denoising_key == key:
            return
        trace = self.traces_manager[index]
        trace.set_time_increment(event.time_increment_raw)
        trace.denoise(denoiser, **options)
        trace.denoise_event(event)

    def event_position(self):
        """Position of the displayed event within the set, e.g. "3 / 70"."""
        selected = self.current_event_idx + 1 if self.current_event() is not None else 0
        return f"{selected} / {len(self.events)}"

    @_file_list_operation
    def plot_current_event(self):
        """Draw the selected event in the chosen representation."""
        previous_view = self._capture_plot_view(self.event_plot)
        self.event_plot.clear()
        self.update_current_event_highlight()
        self.event_plot.setBackground("w")
        event = self.current_event()
        if event is not None and getattr(event, "source_stale", False):
            self.event_plot.setTitle("Stale event: recording changed; re-detect this file")
            return
        if event is None:
            self.event_plot.setTitle(
                f"Extracted event - {self.event_position()}", color="#000000"
            )
            for label in self.metric_labels.values():
                label.setText("--")
            return

        metrics = event.filter_values()
        for key, label in self.metric_labels.items():
            value = metrics[key]
            label.setText(f"{value:.6g}" if np.isfinite(value) else "--")
            label.setToolTip(f"{value:.12g}" if np.isfinite(value) else "Unavailable")
        mode = self.event_view_combo.currentText().lower()
        if self.event_corrected_check.isChecked():
            mode += ", baseline corrected"
        if event.reject:
            self.event_plot.setBackground((255, 240, 240))
        caption = "Rejected event" if event.reject else "Extracted event"
        start, end = (
            event.raw_file_coords()
            if event.ds is not None
            else (event.file_idx_start, event.file_idx_end)
        )
        self.event_plot.setTitle(
            f"{caption} - {self.event_position()} - samples {start}-{end}",
            color="#b02020" if event.reject else "#000000",
        )
        try:
            data, increment = self.event_view_data(event)
        except Exception as exc:
            self.warning(f"Could not preview the event: {exc}")
            return
        if data is None:
            self.event_plot.setTitle(
                f"{caption} - {self.event_position()} - no {mode} data"
            )
            return

        step = increment or 1.0
        self.event_plot.plot(np.arange(len(data)) * step, data, pen="k")

        # Where the extractor put the event's limits, the rest being padding.
        downsampled = self.event_view_combo.currentText() in (
            DOWNSAMPLED,
            DENOISED_DOWNSAMPLED,
        )
        for index in event.limit_indices(downsampled=downsampled):
            self.event_plot.addItem(
                pg.InfiniteLine(
                    pos=index * step,
                    angle=90,
                    pen=pg.mkPen("r", style=Qt.PenStyle.DashLine),
                ),
                ignoreBounds=True,
            )

        self._restore_plot_view(self.event_plot, previous_view)

    def read_threshold(self):
        """The detection threshold, or None while the field is not a number."""
        try:
            return -abs(float(self.threshold_input.text()))
        except ValueError:
            return None

    def add_threshold_line(self):
        """Mark the detection threshold on the trace plot.

        Only meaningful against the baseline corrected trace, since that is the
        signal the threshold is compared with.
        """
        threshold = self.read_threshold()
        if threshold is None:
            return
        # The label takes a format string so it follows setValue() on its own.
        self.threshold_line = pg.InfiniteLine(
            pos=threshold,
            angle=0,
            pen=pg.mkPen("r", style=Qt.PenStyle.DashLine),
            label="threshold = {value:g}",
        )
        self.trace_plot.addItem(self.threshold_line, ignoreBounds=True)

    def on_threshold_changed(self):
        """Move the threshold line as the field is edited.

        Only the line moves: re-estimating the baseline on every keystroke would
        be far too slow, and the threshold does not affect it anyway.
        """
        threshold = self.read_threshold()
        if threshold is None or self.threshold_line is None:
            return  # mid-edit, or no line on display
        self.threshold_line.setValue(threshold)

    # -------------------------------
    # Handlers
    # -------------------------------
    def _uses_jb_timestamps(self):
        return (
            self.has_tick_files
            and self.input_format_combo.currentText() == TDMS_FOLDER_TS
        )

    @pyqtSlot()
    @_file_list_operation
    def on_select_input_clicked(self):
        if self._plotting_run is not None:
            return
        if self.tdms_files:
            dialog = QMessageBox(self)
            dialog.setWindowTitle("Files already loaded")
            dialog.setIcon(QMessageBox.Icon.Question)
            dialog.setText(
                "Load traces adds the selected files to the existing input list. "
                "It does not remove the files already loaded.\n\n"
                "Choose Continue to keep them, or Clear & continue to remove "
                "the existing files and detected events before loading new data."
            )
            continue_button = dialog.addButton(
                "Continue", QMessageBox.ButtonRole.AcceptRole
            )
            clear_button = dialog.addButton(
                "Clear && continue", QMessageBox.ButtonRole.ActionRole
            )
            cancel_button = dialog.addButton(
                "Cancel", QMessageBox.ButtonRole.RejectRole
            )
            dialog.setDefaultButton(cancel_button)
            dialog.setEscapeButton(cancel_button)
            dialog.exec()
            if dialog.clickedButton() == clear_button:
                self.on_clear_files_clicked()
            elif dialog.clickedButton() != continue_button:
                return
        source = self.input_format_combo.currentText()
        self.has_tick_files = source == TDMS_FOLDER_TS
        if source == TDMS_FILES:
            self.on_select_files_clicked()
        elif source == TDMS_FOLDER:
            self.on_select_folder_clicked()
        elif source == TDMS_FOLDER_TS:
            self.on_select_folder_clicked(jbtimestamp=True)
        elif source == ABF_FILES and abf_available():
            self.on_select_abf_clicked()

    @_file_list_operation
    def on_select_abf_clicked(self):
        """Select a current channel and turn each ABF into one or more traces.

        A single-sweep recording becomes one trace under its own file name, as
        a TDMS file does, so it sits in the file list beside them and can take
        part in joining events between traces. Only a recording of several
        sweeps is split, those not being continuous with one another.
        """
        if not abf_available():
            return
        filenames, _ = QFileDialog.getOpenFileNames(
            self, "Select ABF files", "", "ABF files (*.abf)"
        )
        added = {}
        for path in filenames:
            try:
                abf = open_abf(path)
                channels = abf_current_channels(abf)
                if not channels:
                    raise ValueError(
                        "No channel labelled with current units was found."
                    )
                channel = channels[0]
                if len(channels) > 1:
                    labels = [
                        f"{c + 1}: {abf.adcNames[c]} ({abf.adcUnits[c]})"
                        for c in channels
                    ]
                    selected, ok = QInputDialog.getItem(
                        self,
                        "ABF current channel",
                        os.path.basename(path),
                        labels,
                        0,
                        False,
                    )
                    if not ok:
                        continue
                    channel = channels[labels.index(selected)]
                added.update(trace_sources(path, abf, channel))
            except Exception as exc:
                self.warning(f"Could not read {os.path.basename(path)}: {exc}")
        if added:
            if self._measurement_source is None:
                self._measurement_source = next(iter(added.values())).path
            self.abf_sources.update(added)
            self.tdms_files = sorted(set(self.tdms_files) | set(added))
            self._refresh_file_list(
                os.path.dirname(os.path.abspath(next(iter(added.values())).path))
            )
            self.rebuild_traces_manager()

    @_file_list_operation
    def on_select_files_clicked(self):
        """Add individually chosen TDMS files to the input list."""
        filenames, _ = QFileDialog.getOpenFileNames(
            self, "Select TDMS files", "", "TDMS files (*.tdms)"
        )
        if not filenames:
            return
        if self._measurement_source is None:
            self._measurement_source = filenames[0]
        self.tdms_files = sorted(set(self.tdms_files) | set(filenames))
        self._refresh_file_list(os.path.dirname(os.path.abspath(filenames[0])))
        self.rebuild_traces_manager()

    @_file_list_operation
    def on_select_folder_clicked(self, jbtimestamp=False):
        """Add every TDMS file in a chosen folder to the input list."""
        self.has_tick_files = jbtimestamp
        folder = QFileDialog.getExistingDirectory(self, "Select TDMS folder")
        if not folder:
            return
        if not jbtimestamp:
            self._selected_tdms_folder = os.path.abspath(folder)
            if self.update_folder_check.isChecked():
                self.on_folder_monitor_changed()
                return
        found = [
            os.path.join(folder, name)
            for name in sorted(os.listdir(folder))
            if name.lower().endswith(".tdms")
        ]
        if not found:
            self.warning(f"No TDMS files found in {folder}")
            return
        self.tdms_files = sorted(set(self.tdms_files) | set(found))
        if self._uses_jb_timestamps():
            self.tick_files = self.tdms_files[int(len(self.tdms_files)/2):]
            self.tdms_files = self.tdms_files[:int(len(self.tdms_files)/2)]
            print("Created tick files list of length "+str(len(self.tick_files)))
        if self._measurement_source is None and self.tdms_files:
            self._measurement_source = self.tdms_files[0]
        self._refresh_file_list(folder)
        self.rebuild_traces_manager()

    def on_clear_files_clicked(self):
        """Drop the current input selection and any extraction results."""
        if self._plotting_run is not None:
            return
        self._folder_timer.stop()
        self._selected_tdms_folder = None
        self._folder_files.clear()
        self._folder_warnings.clear()
        self._folder_refresh_deferred = False
        self.tdms_files = []
        self._measurement_source = None
        self.abf_sources.clear()
        self._timing_reference_increment = None
        if getattr(self.parent, "plot1", None) is not None:
            self.parent.plot1._tab0_export_factor = None
        self.event_manager = None
        self.events = []
        self.detected_traces = set()
        self.detected_trace_names.clear()
        self.trace_detection_settings.clear()
        self.rejected_trace_names.clear()
        self.event_rules = None
        self.analysis_mode = "manual"
        self.current_event_idx = 0
        self.plot_current_event()
        self.set_detection_status("No files selected.", with_total=False)
        self._set_event_controls_enabled(False)
        self._refresh_file_list()
        self.rebuild_traces_manager()
        self.set_status("No files selected.")

    def on_clear_events_clicked(self):
        """Clear the analysis while keeping all input recordings and controls."""
        if self._plotting_run is not None:
            return
        self.event_manager = None
        self.events = []
        self.detected_traces.clear()
        self.detected_trace_names.clear()
        self.trace_detection_settings.clear()
        self.rejected_trace_names.clear()
        self.event_rules = None
        self.analysis_mode = "manual"
        self.current_event_idx = 0
        self.refresh_trace_plot()
        self.plot_current_event()
        self._set_event_controls_enabled(False)
        self.set_detection_status("All detected events cleared.", with_total=False)

    @pyqtSlot()
    @_file_list_operation
    def on_get_increment_clicked(self):
        """Read the acquisition time increment from the current input file."""
        if not self.tdms_files:
            self.warning("Select at least one input file first.")
            return

        path = self.tdms_files[self.current_trace_idx]
        if self.traces_manager is not None and self.traces_manager[self.current_trace_idx].read_block_reason:
            self.set_status(self.traces_manager[self.current_trace_idx].read_block_reason)
            return
        if path in self.abf_sources:
            self._show_time_increment(self.abf_sources[path].increment)
            self.set_status(f"Time increment read from {os.path.basename(path)}.")
            return
        try:
            tdms_file = TdmsFile.read_metadata(path)
            channels = [
                channel for group in tdms_file.groups() for channel in group.channels()
            ]
            if not channels:
                self.warning(f"No channels found in {os.path.basename(path)}")
                return
            # Use actual channel lengths, matching sample and timestamp selection.
            channel = select_tdms_channel(tdms_file)
            increment = channel.properties.get("wf_increment")
        except Exception as exc:
            self.warning(f"Could not read {os.path.basename(path)}: {exc}")
            return

        if increment is None:
            self.warning(
                f"No wf_increment property in {os.path.basename(path)}. "
                "Enter the time increment manually."
            )
            return

        if self._timing_reference_increment is None:
            self._timing_reference_increment = float(increment)
        self.set_tdms_time_increment(float(increment))
        self.set_status(f"Time increment read from {os.path.basename(path)}.")

    def on_prev_trace_clicked(self):
        """Step to the previous trace, stopping at the first."""
        if self.current_trace_idx == 0:
            self.set_status("Already at the first trace.")
            return
        self.navigate_to_trace(self.current_trace_idx - 1, direction=-1)

    def on_next_trace_clicked(self):
        """Step to the next trace, stopping at the last."""
        if self.current_trace_idx >= len(self.tdms_files) - 1:
            self.set_status("Already at the last trace.")
            return
        self.navigate_to_trace(self.current_trace_idx + 1)

    def on_continuous_detection_toggled(self, enabled):
        self._detection_parameter_values = tuple(
            read() for read in self._detection_parameter_readers
        )
        self._set_event_controls_enabled(bool(self.events))
        if (
            enabled
            and self.traces_manager is not None
            and self.current_event() is None
            and self.traces_manager[self.current_trace_idx].include
        ):
            self.navigate_to_trace(self.current_trace_idx)

    @_file_list_operation
    def navigate_to_trace(
        self, index, land_on_last=False, direction=None, skip_empty=False
    ):
        """Visit one trace; only event navigation requests skipping empty traces."""
        if self.traces_manager is None or not 0 <= index < len(self.tdms_files):
            return False
        if direction is None:
            direction = -1 if index < self.current_trace_idx or land_on_last else 1
        while (
            0 <= index < len(self.tdms_files) and not self.traces_manager[index].include
        ):
            index += direction
        if not 0 <= index < len(self.tdms_files):
            self.set_status("No more included files in this direction.")
            return False
        if not self.continuous_detection_check.isChecked():
            self.show_trace(index)
            return True
        if not skip_empty:
            return self.detect_trace(index, land_on_last=land_on_last)
        while 0 <= index < len(self.tdms_files):
            if not self.traces_manager[index].include:
                index += direction
                continue
            if not self.detect_trace(index, land_on_last=land_on_last):
                return False
            source = self.traces_manager[index].get_name()
            positions = [
                position
                for position, event in enumerate(self.events)
                if event.file == source
                and (
                    not self.skip_rejected_events_check.isChecked() or not event.reject
                )
            ]
            if positions:
                self.show_event(positions[-1] if land_on_last else positions[0])
                return True
            index += direction
        self.set_detection_status("No more events in this direction.")
        return True

    def on_detect_this_trace_clicked(self):
        """Replace only the current trace's events, preserving all other reviews."""
        self.detect_trace(
            self.current_trace_idx, replace_existing=True, analysis_mode="manual"
        )

    @_file_list_operation
    def detect_trace(
        self,
        trace_index,
        replace_existing=False,
        land_on_last=False,
        analysis_mode=None,
    ):
        """Detect into a temporary manager and merge only after a successful run."""
        if self.traces_manager is None or not 0 <= trace_index < len(self.tdms_files):
            return False
        trace = self.traces_manager[trace_index]
        if not trace.include:
            self.set_detection_status("This file is excluded from analysis.")
            return False
        source_name = trace.get_name()
        if not replace_existing and source_name in self.detected_trace_names:
            self.show_trace(trace_index)
            positions = [
                index
                for index, event in enumerate(self.events)
                if event.file == source_name
            ]
            if positions:
                self.show_event(positions[-1] if land_on_last else positions[0])
            return True
        mode = analysis_mode or self.analysis_mode
        apply_filters = (
            self.filter_new_events_check.isChecked()
            if mode == "manual"
            else self.apply_filtering_check.isChecked()
        )
        try:
            limits = self.read_event_filters() if apply_filters else {}
        except ValueError as exc:
            self.warning(f"Invalid event filter: {exc}")
            return False
        extractor = self.build_extractor()
        increment = self.read_time_increment()
        if extractor is None or increment is None:
            return False
        source = self.abf_sources.get(source_name)
        trace.set_time_increment(source.increment if source else self._tdms_increment)
        manager = EventManager()

        try:
            extractor.reset_report()
            extractor.process_trace(trace, manager)
            settings = self.settings_with_filters(
                self.detection_settings(extractor), limits
            )
            manager.apply_filters(limits)
        except Exception as exc:
            self.warning(f"Event detection failed: {exc}")
            return False

        added = list(manager.events.values())
        self.analysis_mode = mode
        self.event_filters = limits
        if replace_existing:
            self.events = [event for event in self.events if event.file != source_name]
            self._drop_events_joined_through(source_name)
            self.rejected_trace_names.discard(source_name)
        elif source_name in self.rejected_trace_names:
            for event in added:
                event.rejection_reasons.add("trace")
        self.events.extend(added)
        self.join_events_between_traces()
        self.detected_traces.add(trace_index)
        self.detected_trace_names.add(source_name)
        self.trace_detection_settings[source_name] = settings
        self.event_rules = settings
        self.reorder_events()
        self.current_event_idx = 0
        if added:
            selected = added[-1] if land_on_last else added[0]
            self.show_event(self.events.index(selected))
        self.show_trace(trace_index)
        self._set_event_controls_enabled(bool(self.events))
        self.set_detection_status(
            "Detection complete." if added else "No events found in this trace."
        )
        self._detection_parameter_values = tuple(
            read() for read in self._detection_parameter_readers
        )
        return True

    @pyqtSlot()
    @_file_list_operation
    def on_detect_all_traces_clicked(self):
        """Run automatic detection from the first or next file, with optional limits."""
        if self._plotting_run is not None:
            return
        if self.traces_manager is None or (not self.tdms_files and not self._folder_monitor_active()):
            self.warning("Select at least one input file first.")
            return
        try:
            file_text = self.stop_after_input.text().strip()
            file_limit = None if file_text.lower() in ("", "none") else int(file_text)
            if file_limit is not None and file_limit < 0:
                raise ValueError("File limit must be a non-negative integer.")
        except ValueError as exc:
            self.warning(f"Invalid automatic detection limit: {exc}")
            return
        try:
            limits = (
                self.read_event_filters()
                if self.apply_filtering_check.isChecked()
                else {}
            )
        except ValueError as exc:
            self.warning(f"Invalid event filter: {exc}")
            return
        append = self.automatic_append_check.isChecked()
        live = (self.automatic_plotting_check.isChecked() and file_limit is None
                and self._folder_monitor_active())
        start = self.current_trace_idx + 1 if append and self.tdms_files else 0
        targets = [
            index
            for index in range(start, len(self.tdms_files))
            if self.traces_manager[index].include
        ]
        if file_limit is not None:
            targets = targets[: file_limit + 1]
        if not targets and not live:
            self.set_detection_status("No included files to detect.")
            return
        extractor = self.build_extractor()
        if extractor is None:
            return
        increment = self.read_time_increment()
        if increment is None:
            return
        end = len(self.tdms_files) if live else targets[-1] + 1
        if self.events and not append:
            message = (
                "Continuing will delete/override the existing analysis, including "
                "manual event assignments, and start again from the first file."
            )
            reply = QMessageBox.question(
                self,
                "Replace existing analysis?",
                message + "\n\nDo you want to continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        if self.automatic_plotting_check.isChecked():
            self._start_plotting_run(
                extractor, increment, limits, start, end, not append, live=live
            )
            return

        total = end - start
        progress = QProgressDialog("Detecting events...", "Cancel", 0, total, self)
        progress.setWindowTitle("Event detection")
        progress.setModal(True)
        progress.show()

        extractor.reset_report()
        event_manager = EventManager()
        cancelled = False
        failures = []
        completed = []
        attempted = 0
        for index in range(start, end):
            QApplication.processEvents()
            if progress.wasCanceled():
                cancelled = True
                break
            trace = self.traces_manager[index]
            if not trace.include:
                progress.setValue(index - start + 1)
                continue
            progress.setLabelText(
                f"Detecting file {index - start} of {total - 1}: "
                f"{os.path.basename(trace.get_name())}"
            )
            try:
                source = self.abf_sources.get(trace.get_name())
                trace.set_time_increment(
                    source.increment if source else self._tdms_increment
                )
                trace_events = EventManager()
                extractor.process_trace(trace, trace_events)
                trace_events.apply_filters(limits)
                event_manager.experiment_time_offsets.update(
                    trace_events.experiment_time_offsets
                )
                if self._uses_jb_timestamps():
                    tick_file = None
                    try:
                        tick_file = self.ticks_manager[index]
                        current_ticks = tick_file.get_data()
                        samples = trace.get_data()
                        if not len(current_ticks):
                            raise ValueError("The tick file contains no samples.")
                        current_ticks_index = [
                            tick_idx * len(samples) / len(current_ticks)
                            for tick_idx in range(len(current_ticks))
                        ]
                    except Exception as exc:
                        tick_name = (
                            tick_file.get_name()
                            if tick_file is not None
                            else trace.get_name()
                        )
                        raise ValueError(
                            f"Could not read {os.path.basename(tick_name)}: {exc}"
                        ) from exc
                for event in trace_events.events.values():
                    event.name = f"Event {len(event_manager) + 1}"
                    event_manager.add_event(event)
                    if self._uses_jb_timestamps():
                        # Use event start to determine event timestamp
                        event_start_idx,event_end_idx = event.raw_file_coords()
                        interpolated_tick_start = np.interp(
                            event_start_idx, current_ticks_index, current_ticks
                        )
                        interpolated_tick_end = np.interp(
                            event_end_idx, current_ticks_index, current_ticks
                        )
                        event.timestamp_start = interpolated_tick_start / 1000 - self.first_timestamp
                        event.timestamp_end = interpolated_tick_end / 1000 - self.first_timestamp
                completed.append(index)
            except Exception as exc:
                failures.append(f"{os.path.basename(trace.get_name())}: {exc}")
            finally:
                # Release each trace as we go; the events keep their own copies.
                trace.unload()
            attempted += 1
            progress.setValue(index - start + 1)
            QApplication.processEvents()  # Keep UI responsive
            if progress.wasCanceled():
                cancelled = True
                break
        progress.close()

        added = list(event_manager.events.values())
        if attempted:
            settings = self.settings_with_filters(
                self.detection_settings(extractor), limits
            )
            # Successful empty traces replace old events too; failed traces stay retryable.
            if append:
                completed_names = {
                    self.traces_manager[index].get_name() for index in completed
                }
                self.events = [
                    event for event in self.events if event.file not in completed_names
                ] + added
                self.detected_traces.update(completed)
                self.detected_trace_names.update(completed_names)
                self.rejected_trace_names.difference_update(completed_names)
                self.trace_detection_settings.update(
                    {name: dict(settings) for name in completed_names}
                )
                self.event_rules = settings
                self.analysis_mode = "automatic"
                self.reorder_events()
            else:
                self.set_events(
                    event_manager,
                    detected_traces=completed,
                    rules=settings,
                    analysis_mode="automatic",
                )
            self.event_filters = limits
            if added:
                self.show_event(self.events.index(added[0]))
            else:
                self.show_trace(start)
                self.plot_current_event()
            self._set_event_controls_enabled(bool(self.events))
            self.refresh_trace_plot()

        summary = f"{len(added)} event(s) detected across {len(completed)} trace(s)"
        if cancelled:
            summary = "Cancelled: " + summary
        if failures:
            summary += f"; {len(failures)} trace(s) failed"
            self.warning("Some traces could not be processed:\n" + "\n".join(failures))
        self.set_detection_status(summary + ".")

    def _plotting_is_running(self):
        return self._plotting_run is not None and self._plotting_run.state in ("running", "waiting")

    def _update_plotting_control_locks(self):
        if self._plotting_run is None:
            return
        for widget, _ in self._plotting_session_locks:
            widget.setEnabled(False)
        if self._plotting_is_running():
            for widget, _ in self._plotting_running_locks:
                widget.setEnabled(False)

    def _start_plotting_run(
        self, extractor, increment, limits, start, end, replace_all, *, live=False
    ):
        extractor.reset_report()
        self._plotting_run = PlottingRun(
            extractor,
            increment,
            limits,
            self.settings_with_filters(self.detection_settings(extractor), limits),
            start,
            start,
            end,
            replace_all,
            live=live,
            live_sources=set(self.tdms_files[start:end]) if live else set(),
        )
        session_widgets = [
            self.input_format_combo,
            self.btn_select_input,
            self.btn_clear_files,
            self.time_increment_input,
            self.btn_get_increment,
            self.automatic_append_check,
            self.stop_after_input,
            self.automatic_plotting_check,
            self.btn_detect_all_traces,
            self.btn_clear_events,
            self.btn_send_to_tab1,
            self.send_format_combo,
        ]
        running_widgets = [
            self.detection_parameters_group,
            self.extended_settings_dialog,
            self.flip_traces_check,
            self.preprocessing_group,
            self.baseline_group,
            self.event_filter_group,
            self.apply_filtering_check,
            self.file_list,
            self.btn_toggle_file_inclusion,
            self.btn_prev_trace,
            self.btn_next_trace,
            self.trace_view_combo,
            self.show_baseline_check,
            self.btn_detect_this_trace,
            self.continuous_detection_check,
            self.btn_prev_event,
            self.btn_next_event,
            self.event_view_combo,
            self.event_corrected_check,
            self.btn_reject_event,
            self.btn_accept_event,
            self.btn_reject_trace,
            self.manual_filter_group,
        ]
        self._plotting_session_locks = [
            (widget, widget.isEnabled()) for widget in session_widgets
        ]
        self._plotting_running_locks = [
            (widget, widget.isEnabled()) for widget in running_widgets
        ]
        self._update_plotting_control_locks()
        self.trace_plot.setDownsampling(auto=False)
        self.plotting_progress_panel.show()
        self.plotting_progress_bar.setRange(0, end - start)
        self.plotting_progress_bar.setValue(0)
        self.btn_pause_automatic.setEnabled(True)
        self.btn_stop_automatic.setEnabled(True)
        self.btn_resume_automatic.setEnabled(False)
        self.automatic_resume_combo.setEnabled(False)
        self.plotting_progress_label.setText("Starting automatic detection…")
        self._plotting_timer.start(0)

    @_file_list_operation
    def _advance_plotting_run(self):
        """Process one file or display one event, then return to the Qt event loop."""
        run = self._plotting_run
        if run is None or run.state == "paused":
            return
        if run.stop_requested:
            self._finish_plotting_run("Stopped")
            return
        if run.pause_requested:
            if run.next_index >= run.end and not run.live:
                self._finish_plotting_run("Detection complete")
            else:
                self._pause_plotting_run()
            return
        if run.previews:
            event = run.previews.pop(0)
            self.show_event(self.events.index(event))
            self._plotting_timer.start(80)
            return
        if run.live:
            ready = [i for i, trace in enumerate(self.traces_manager)
                     if trace.include and trace.get_name() in run.live_sources
                     and trace.get_name() not in run.attempted_sources]
            if not ready:
                run.state = "waiting"
                self.plotting_progress_label.setText(
                    f"Waiting for ready TDMS files; {run.completed} file(s) processed. "
                    "Monitoring continues until Stop."
                )
                self.plotting_progress_bar.setRange(0, 0)
                self._folder_refresh_deferred = True
                return
            run.next_index = ready[0]
            run.state = "running"
            self.plotting_progress_bar.setRange(0, len(run.live_sources))
        if run.next_index >= run.end:
            self._finish_plotting_run("Detection complete")
            return
        index = run.next_index
        trace = self.traces_manager[index]
        source_name = trace.get_name()
        if not trace.include or (
            run.skip_processed and source_name in self.detected_trace_names
        ):
            run.next_index += 1
            if run.live:
                run.attempted_sources.add(source_name)
            self.plotting_progress_bar.setValue(run.next_index - run.start)
            self._plotting_timer.start(0)
            return
        self.plotting_progress_label.setText(
            (f"Detecting {os.path.basename(source_name)}; {run.completed} file(s) processed."
             if run.live else
             f"Detecting file {index - run.start} of {run.end - run.start - 1}: "
             f"{os.path.basename(source_name)}")
        )
        self.plotting_progress_panel.repaint()
        try:
            source = self.abf_sources.get(source_name)
            trace.set_time_increment(
                source.increment if source else self._tdms_increment
            )
            staged = EventManager()
            run.extractor.process_trace(trace, staged)
            staged.apply_filters(run.limits)
        except Exception as exc:
            run.failures.append(f"{os.path.basename(source_name)}: {exc}")
            trace.unload()
        else:
            if run.replace_all:
                self.set_events(
                    EventManager(), rules=run.settings, analysis_mode="automatic"
                )
                run.replace_all = False
            added = list(staged.events.values())
            self.events = [
                event for event in self.events if event.file != source_name
            ] + added
            self.join_events_between_traces()
            self.detected_traces.add(index)
            self.detected_trace_names.add(source_name)
            self.rejected_trace_names.discard(source_name)
            self.trace_detection_settings[source_name] = dict(run.settings)
            self.event_rules = dict(run.settings)
            self.event_filters = dict(run.limits)
            self.analysis_mode = "automatic"
            self.reorder_events()
            run.completed += 1
            run.event_count += len(added)
            if added:
                self.current_event_idx = self.events.index(added[0])
            self.show_trace(index)
            run.previews = added[1:]
        run.attempted += 1
        run.last_index = index
        run.last_source = source_name
        run.attempted_sources.add(source_name)
        run.next_index = index + 1
        self.plotting_progress_bar.setValue(
            len(run.attempted_sources) if run.live else run.next_index - run.start
        )
        self._plotting_timer.start(80)

    def on_pause_automatic_clicked(self):
        if not self._plotting_is_running():
            return
        self._plotting_run.pause_requested = True
        self.plotting_progress_label.setText("Pausing after current file…")
        self.btn_pause_automatic.setEnabled(False)
        self._plotting_timer.start(0)

    def _pause_plotting_run(self):
        run = self._plotting_run
        run.state = "paused"
        run.pause_requested = False
        run.previews.clear()
        self._plotting_timer.stop()
        for widget, enabled in self._plotting_running_locks:
            widget.setEnabled(enabled)
        self._set_trace_controls_enabled(True)
        self._set_event_controls_enabled(bool(self.events))
        self.btn_pause_automatic.setEnabled(False)
        self.btn_resume_automatic.setEnabled(True)
        self.automatic_resume_combo.setEnabled(True)
        name = (
            self.tdms_files[run.last_index]
            if run.last_index is not None
            else self.tdms_files[run.next_index] if run.next_index < len(self.tdms_files)
            else self._selected_tdms_folder or "folder"
        )
        self.plotting_progress_label.setText(
            f"Paused — {os.path.basename(name)}; {run.completed} file(s) processed. "
            "Review events or change parameters, then Resume."
        )
        self.set_detection_status(
            "Automatic detection paused. Review events or change parameters."
        )

    def on_resume_automatic_clicked(self):
        run = self._plotting_run
        if run is None or run.state != "paused":
            return
        try:
            limits = (
                self.read_event_filters()
                if self.apply_filtering_check.isChecked()
                else {}
            )
        except ValueError as exc:
            self.warning(f"Invalid event filter: {exc}")
            return
        extractor = self.build_extractor()
        if extractor is None:
            return
        settings = self.settings_with_filters(
            self.detection_settings(extractor), limits
        )
        skip_processed = bool(self.automatic_resume_combo.currentData())
        targets = {
            self.traces_manager[i].get_name()
            for i in range(run.next_index, run.end)
            if self.traces_manager[i].include
        }
        if not skip_processed and any(event.file in targets for event in self.events):
            reply = QMessageBox.question(
                self,
                "Override previous assignments?",
                "Continuing from the next file will replace its existing events and "
                "assignments, and those in later files reached by this run. "
                "Completed files and your edits there will be kept.\n\nDo you want to continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        extractor.reset_report()
        run.extractor = extractor
        run.limits = limits
        run.settings = settings
        run.skip_processed = skip_processed
        # A resume choice preserves reviewed/skipped files even if paused before
        # the first file of an initially fresh run was committed.
        run.replace_all = False
        run.state = "running"
        self._update_plotting_control_locks()
        self.btn_pause_automatic.setEnabled(True)
        self.btn_resume_automatic.setEnabled(False)
        self.automatic_resume_combo.setEnabled(False)
        self.plotting_progress_label.setText("Resuming automatic detection…")
        self._plotting_timer.start(0)

    def on_stop_automatic_clicked(self):
        run = self._plotting_run
        if run is None:
            return
        if run.state == "paused":
            self._finish_plotting_run("Stopped")
        else:
            run.stop_requested = True
            self.plotting_progress_label.setText("Stopping after current file…")
            self.btn_pause_automatic.setEnabled(False)
            self.btn_stop_automatic.setEnabled(False)
            self._plotting_timer.start(0)

    def _finish_plotting_run(self, reason):
        run = self._plotting_run
        self._plotting_timer.stop()
        self._plotting_run = None
        for widget, enabled in (
            self._plotting_session_locks + self._plotting_running_locks
        ):
            widget.setEnabled(enabled)
        self._set_trace_controls_enabled(self.traces_manager is not None)
        self._set_event_controls_enabled(bool(self.events))
        self.trace_plot.setDownsampling(auto=True, mode="peak")
        for widget in (
            self.btn_pause_automatic,
            self.btn_resume_automatic,
            self.automatic_resume_combo,
            self.btn_stop_automatic,
        ):
            widget.setEnabled(False)
        summary = f"{reason}: {run.event_count} event(s) detected across {run.completed} trace(s)."
        if run.failures:
            summary += f" {len(run.failures)} trace(s) failed."
        self.plotting_progress_label.setText(summary)
        self.plotting_progress_label.setToolTip(summary)
        self.set_detection_status(summary)
        if run.failures:
            self.warning(
                "Some traces could not be processed:\n" + "\n".join(run.failures)
            )
        if self._folder_refresh_deferred:
            self._folder_refresh_deferred = False
            QTimer.singleShot(0, self.refresh_selected_folder)

    def trace_index_for(self, event):
        """Position in the traces manager of the trace `event` came from."""
        if self.traces_manager is None:
            return None
        for index, trace in enumerate(self.traces_manager):
            if trace.get_name() == event.file:
                return index
        return None

    def show_event(self, index):
        """Display event `index`, moving the trace plot to its trace if needed.

        The index is set before any trace switch so that the redrawn trace plot
        highlights the right event straight away.
        """
        self.current_event_idx = index
        event = self.events[index]
        if self.traces_manager is not None:
            trace_index = self.trace_index_for(event)
            if trace_index is not None and trace_index != self.current_trace_idx:
                self.show_trace(trace_index)
        self.plot_current_event()
        self._set_event_controls_enabled(bool(self.events))

    def on_prev_event_clicked(self):
        self.navigate_event(-1)

    def on_next_event_clicked(self):
        self.navigate_event(1)

    def navigate_event(self, direction):
        """Browse existing events; detect neighbouring traces only in continuous mode."""
        if self.skip_rejected_events_check.isChecked():
            self.navigate_accepted_event(direction)
            return
        event = self.current_event()
        included = self.included_sources()
        target = self.current_event_idx + direction
        while (
            0 <= target < len(self.events) and self.events[target].file not in included
        ):
            target += direction
        if event is not None and 0 <= target < len(self.events):
            if self.events[target].file == event.file:
                self.show_event(target)
                return
        if self.continuous_detection_check.isChecked():
            trace_index = self.current_trace_idx + direction
            if 0 <= trace_index < len(self.tdms_files):
                self.navigate_to_trace(
                    trace_index, land_on_last=direction < 0, skip_empty=True
                )
                return
        else:
            if event is not None and 0 <= target < len(self.events):
                self.show_event(target)
                return
            if self.traces_manager is not None:
                positions = [
                    index
                    for index, held in enumerate(self.events)
                    if held.file in included
                    if self.trace_index_for(held) is not None
                    if (self.trace_index_for(held) - self.current_trace_idx) * direction
                    > 0
                ]
                if positions:
                    self.show_event(positions[0] if direction > 0 else positions[-1])
                    return
        edge = "last" if direction > 0 else "first"
        self.set_detection_status(f"Already at the {edge} event.")

    def navigate_accepted_event(self, direction=1, within_trace=False):
        """Find an accepted event in either direction, respecting continuous detection."""
        original = self.current_event()
        included = self.included_sources()
        original_trace = self.current_trace_idx
        start = (
            self.current_event_idx + direction
            if original is not None
            else 0 if direction > 0 else len(self.events) - 1
        )
        end = len(self.events) if direction > 0 else -1
        trace = self.current_trace()
        source = trace.get_name() if trace is not None else None
        for index in range(start, end, direction):
            event = self.events[index]
            if event.file == source and event.file in included and not event.reject:
                self.show_event(index)
                return
        if not within_trace:
            if self.continuous_detection_check.isChecked():
                trace_end = len(self.tdms_files) if direction > 0 else -1
                for trace_index in range(
                    original_trace + direction, trace_end, direction
                ):
                    if not self.traces_manager[trace_index].include:
                        continue
                    if not self.navigate_to_trace(
                        trace_index, land_on_last=direction < 0, skip_empty=False
                    ):
                        return
                    source = self.current_trace().get_name()
                    positions = (
                        range(len(self.events))
                        if direction > 0
                        else range(len(self.events) - 1, -1, -1)
                    )
                    for index in positions:
                        event = self.events[index]
                        if event.file == source and not event.reject:
                            self.show_event(index)
                            return
                # Retain newly detected results, but keep the user's displayed
                # event when every remaining event was rejected.
                if original is not None:
                    self.show_event(self.events.index(original))
                else:
                    self.show_trace(original_trace)
            else:
                for index in range(start, end, direction):
                    event = self.events[index]
                    trace_index = self.trace_index_for(event)
                    if (
                        trace_index is not None
                        and (trace_index - original_trace) * direction > 0
                        and not event.reject
                        and event.file in included
                    ):
                        self.show_event(index)
                        return
        position = "later" if direction > 0 else "earlier"
        self.set_detection_status(
            f"No {position} accepted event in this trace."
            if within_trace
            else f"No {position} accepted event."
        )

    def reorder_events(self):
        """Sort the event set by trace then position, renumbering to match.

        A trace detected by browsing backwards contributes events that belong
        before the ones already held, so detection order is not the order they
        should be browsed in. Names are reassigned so that an event's label
        agrees with where it sits in the gallery.
        """
        order = {name: index for index, name in enumerate(self.tdms_files)}
        ordered = sorted(
            self.events,
            key=lambda event: (order.get(event.file, 0), event.file_idx_start),
        )
        manager = EventManager()
        if self.event_manager is not None:
            manager.experiment_time_offsets.update(
                self.event_manager.experiment_time_offsets
            )
        self._update_event_manager_timing(manager)
        for event in ordered:
            event.name = f"Event {len(manager) + 1}"
            manager.add_event(event)
        self.event_manager = manager
        self.events = ordered

    def advance_after_review(self):
        """Advance r/a within a trace, crossing traces only in continuous mode."""
        if self.skip_rejected_events_check.isChecked():
            self.navigate_accepted_event(
                within_trace=not self.continuous_detection_check.isChecked()
            )
            return
        if self.continuous_detection_check.isChecked():
            self.on_next_event_clicked()
            return
        event = self.current_event()
        next_index = self.current_event_idx + 1
        if (
            event is not None
            and next_index < len(self.events)
            and self.events[next_index].file == event.file
        ):
            self.show_event(next_index)
        else:
            self.set_detection_status("End of trace. Use next trace to continue.")

    def on_reject_event_clicked(self):
        """Flag the displayed event as manually rejected and advance."""
        event = self.current_event()
        if event is None or self.event_manager is None:
            return
        self.event_manager.set_rejected(event.name, True)
        self.refresh_trace_plot()
        self.plot_current_event()
        self._set_event_controls_enabled(True)
        self.set_detection_status(f"Rejected {event.name}.")
        self.advance_after_review()

    def on_accept_event_clicked(self):
        """Accept the displayed event and advance; rejected events stay browsable."""
        event = self.current_event()
        if event is None or self.event_manager is None:
            return
        self.event_manager.set_rejected(event.name, False, reason=None)
        self.refresh_trace_plot()
        self.plot_current_event()
        self._set_event_controls_enabled(True)
        self.set_detection_status(f"Accepted {event.name}.")
        self.advance_after_review()

    def on_reject_trace_clicked(self):
        """Reject every retained event in this trace, then move to the next trace."""
        if self.traces_manager is None:
            return
        trace = self.traces_manager[self.current_trace_idx]
        source_name = trace.get_name()
        self.rejected_trace_names.add(source_name)
        found = self.events_in_trace(trace)
        if self.event_manager is not None:
            for event in found:
                self.event_manager.set_rejected(event.name, True, reason="trace")
        self.refresh_trace_plot()
        self.plot_current_event()
        self._set_event_controls_enabled(bool(self.events))
        self.set_detection_status(f"Rejected whole trace: {len(found)} event(s).")
        self.on_next_trace_clicked()

    def on_event_view_changed(self):
        """Redraw the current event in the newly selected representation."""
        self.plot_current_event()

    def on_trace_view_changed(self):
        """Redraw the trace plot to match the view controls."""
        # The baseline has already been subtracted from the corrected trace, so
        # there is nothing meaningful to overlay on it.
        corrected = self.trace_view_combo.currentText() == BASELINE_CORRECTED
        self.show_baseline_check.setEnabled(
            self.btn_next_trace.isEnabled() and not corrected
        )
        self.show_baseline_check.setToolTip(
            "Already subtracted from the baseline corrected trace"
            if corrected
            else "Overlay the estimated baseline on the trace"
        )
        self.refresh_trace_plot()

    # -------------------------------
    # Hand-off to Tab 1
    # -------------------------------
    def _confirm_replace_tab1_data(self, plot1):
        """Ask before discarding anything Tab 1 already holds. True to proceed."""
        holds = []
        if plot1.data_loaded:
            holds.append(f"{plot1.numfiles} loaded trace(s)")
        hdf_path = self.parent.hdf_filepath
        if hdf_path:
            holds.append(f"the open analysis file {os.path.basename(hdf_path)}")
        if not holds:
            return True

        reply = QMessageBox.question(
            self,
            "Replace data in Tab 1?",
            "Tab 1 currently has " + " and ".join(holds) + ".\n\n"
            "Sending these events will replace the loaded traces, and a new "
            "analysis file will be created when you pre-process them. "
            "Nothing already saved to disk is deleted.\n\nContinue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def measurement_start_date(self):
        """One date/time string from the first selected physical source file."""
        path = self._measurement_source
        if path is None and self.tdms_files:
            first = self.tdms_files[0]
            path = self.abf_sources[first].path if first in self.abf_sources else first
        try:
            stat = os.stat(path)
            times = [stat.st_mtime, getattr(stat, "st_birthtime", stat.st_mtime)]
            timestamp = min(value for value in times if value is not None and np.isfinite(value))
            return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="seconds")
        except (OSError, TypeError, ValueError, OverflowError):
            return None

    @pyqtSlot()
    @_file_list_operation
    def on_send_to_tab1_clicked(self):
        """Hand the extracted events to Tab 1 as if it had loaded them itself.

        Events go across either at raw resolution or downsampled, per the "Send as"
        choice, offset corrected so the padding before each event sits at zero:
        Tab 1 expects zero-baselined traces with negative dips. The sample rate
        and the padding are handed over in the matching sample space so that
        Tab 1's durations, charges and event bounds all come out right.
        """
        if self.sending_blocked:
            self.warning(self.sending_blocked_message)
            return
        plot1 = getattr(self.parent, "plot1", None)
        if plot1 is None:
            self.warning("Tab 1 is not available.")
            return
        accepted = self.accepted_events()
        if not accepted:
            self.warning("No accepted events to send. Detect or restore events first.")
            return
        representation = self.send_format_combo.currentText()
        downsampled = representation in (DOWNSAMPLED, DENOISED_DOWNSAMPLED)
        denoised = representation in (DENOISED, DENOISED_DOWNSAMPLED)
        intervals = [
            event.time_increment_ds if downsampled else event.time_increment_raw
            for event in accepted
        ]
        increment = intervals[0]
        if increment is None:
            increment = self.read_time_increment()
        if increment is None:
            return
        if any(
            value is not None and not np.isclose(value, increment, rtol=1e-9, atol=0)
            for value in intervals
        ):
            self.warning(
                "Events have different sample intervals. Send recordings with the same sample rate separately."
            )
            return

        try:
            if denoised:
                denoiser = self.build_denoiser()
                by_source = {}
                for event in accepted:
                    by_source.setdefault(event.file, []).append(event)
                # Process one complete recording at a time, retaining only event copies.
                for source, source_events in by_source.items():
                    source_trace = self.traces_manager[self.tdms_files.index(source)]
                    try:
                        for event in source_events:
                            self.prepare_event_denoising(event, denoiser)
                    finally:
                        if source != self.tdms_files[self.current_trace_idx]:
                            source_trace.unload()
                traces = [
                    event.denoised_samples(downsampled, corrected=True)
                    for event in accepted
                ]
                padding = (
                    accepted[0].lead_padding_ds
                    if downsampled
                    else accepted[0].lead_padding_raw
                )
            elif downsampled:
                traces = [event.ds_offset_corrected() for event in accepted]
                padding = accepted[0].lead_padding_ds
            else:
                traces = [event.raw_offset_corrected() for event in accepted]
                padding = accepted[0].lead_padding_raw
        except Exception as exc:
            self.warning(f"Could not prepare the events: {exc}")
            return

        if not self._confirm_replace_tab1_data(plot1):
            return
        if self.parent.hdf_session and not self.parent.publish_hdf_session(finish=True):
            return

        sources = []
        for event in accepted:
            start, end = event.raw_file_coords()
            sources.append(f"{os.path.basename(event.file)}:{start}-{end}")

        plot1.raw_traces_mem = traces
        plot1.detection_parameters = self.detection_parameters_for_events(accepted)
        plot1.tab0_event_bounds = [
            event.limit_indices(downsampled=downsampled) for event in accepted
        ]
        plot1.simple_threshold = -abs(
            float((self.event_rules or {}).get("boundary threshold", 0.005))
        )
        plot1.rawfilelengths = [len(trace) for trace in traces]
        plot1.numfiles = len(traces)
        plot1.file_names = list(self.tdms_files)
        plot1.trace_sources = sources
        plot1.datapath = os.path.dirname(self.tdms_files[0])
        self.parent.datapath = plot1.datapath
        plot1.sample_rate_khz = round(1.0 / (increment * 1000.0), 6)
        plot1.update_sample_rate_label()
        # Tab 1 trims this many samples off each end to find the event bounds, so
        # it has to be the padding in the space the traces were sent in.
        plot1.numpoints_start_end = padding

        # A fresh dataset: detach any previously open analysis file so that
        # pre-processing creates a new one, and let Tab 1 load again.
        self.parent.hdf_filepath = None
        self.parent.update_window_title()
        plot1.btn_load_data.setEnabled(True)
        self.parent.load_button.setEnabled(True)

        # Snapshot the exported order: later review in Tab 0 must not realign Tab 1.
        self._update_event_manager_timing(self.event_manager)
        times = [self.event_manager.experiment_time_bounds(event) for event in accepted]
        if self._uses_jb_timestamps():
            # JB tick times already describe the event start in seconds.
            # Wrap them so the shared handover can read the first bound.
            times = [
                (
                    (event.timestamp_start,event.timestamp_end,)
                    if getattr(event, "timestamp_start", None) is not None
                    else (None,)
                )
                for event in accepted
            ]

        plot1.on_traces_loaded(
            measurement_start_date=self.measurement_start_date(),
            tab0_event_timestamps=[
                (
                    bounds[0]
                    * (
                        event.downsample_factor
                        if downsampled and event.file not in self.abf_sources
                        else 1
                    )
                    if bounds is not None
                    else None
                )
                for event, bounds in zip(accepted, times)
            ],
            tab0_sample_factor=(
                (accepted[0].downsample_factor if downsampled else 1)
                if all(event.file not in self.abf_sources for event in accepted)
                else None
            ),
        )
        plot1.btn_sample_rate.setEnabled(
            all(event.file not in self.abf_sources for event in accepted)
        )
        self.set_detection_status(
            f"Sent {len(traces)} event(s) to Tab 1 "
            f"({self.send_format_combo.currentText().lower()}, offset corrected).",
            with_total=False,
        )
        self.parent.tab_widget.setCurrentIndex(1)

    # -------------------------------
    # Tab lifecycle
    # -------------------------------
    def on_exit(self):
        """Called when the user switches away from this tab."""
        # The settings windows are separate top-level windows, so they would
        # otherwise stay in front of whichever tab the user moved to.
        for dialog in self._settings_dialogs:
            dialog.hide()

    def re_init(self):
        """Called when the user switches back to this tab."""
        if self.sending_blocked:
            self.set_detection_status(self.sending_blocked_message, with_total=False)

    def keyPressEvent(self, event):
        """Keyboard equivalents for the navigation and rejection buttons.

        The bindings are listed in the All key controls dialog. Every handler below
        already does nothing when there is nothing to act on, so a shortcut
        pressed at the wrong moment is harmless.

        Ignored while a parameter field has focus, so that typing a value is
        never mistaken for navigation.
        """
        if self._plotting_is_running():
            event.accept()
            return
        if isinstance(QApplication.focusWidget(), QLineEdit):
            super().keyPressEvent(event)
            return

        key = event.key()
        if key == Qt.Key.Key_Q:
            self.on_prev_trace_clicked()
        elif key == Qt.Key.Key_E:
            self.on_next_trace_clicked()
        elif key == Qt.Key.Key_Left:
            self.on_prev_event_clicked()
        elif key == Qt.Key.Key_Right:
            self.on_next_event_clicked()
        elif key == Qt.Key.Key_R:
            self.on_reject_event_clicked()
        elif key == Qt.Key.Key_A:
            self.on_accept_event_clicked()
        elif key == Qt.Key.Key_F:
            self.on_reject_trace_clicked()
        elif key == Qt.Key.Key_V:
            self.fit_plots_to_trace()
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    def warning(self, msg):
        """Display warning message."""
        print("Warning:", msg)
        QMessageBox.warning(None, "Warning", msg)
