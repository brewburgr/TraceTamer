"""Tab 0: extract events from raw TDMS traces before they are loaded in Tab 1."""

import os
import sys

from nptdms import TdmsFile
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
import pyqtgraph as pg

# The extractor_utils modules import each other by bare module name
# (``from utils import ...``), so the directory itself has to be importable
# rather than being treated as a package.
_EXTRACTOR_UTILS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "extractor_utils"
)
if _EXTRACTOR_UTILS_DIR not in sys.path:
    sys.path.insert(0, _EXTRACTOR_UTILS_DIR)

from baseline import MorphologicalEstimator, RankEstimator
from events import EventRules

# Seed the parameter fields from the extractor's own defaults so the GUI and
# the extraction API cannot drift apart.
_DEFAULT_RULES = EventRules([], [])
_DEFAULT_MORPHOLOGICAL = MorphologicalEstimator().get_settings()
_DEFAULT_RANK = RankEstimator().get_settings()

MORPHOLOGICAL = "Morphological"
RANK = "Rank"

# Event gallery view modes, mapping onto the Event data attributes.
RAW = "Raw"
DOWNSAMPLED = "Downsampled"
BASELINE_CORRECTED = "Baseline corrected"

# Parameter entry width. Fixed so that the value a field holds can never widen
# the layout and push controls off-screen.
_FIELD_MAX_WIDTH = 110


class EventExtractorPyQtGraph(QWidget):
    """Tab 0: select raw TDMS files, tune detection parameters, extract events.

    This tab runs ahead of Tab 1: it turns continuous nanopore traces into
    individual events, which Tab 1 then imports and preprocesses into the HDF5
    analysis file.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

        # Input state
        self.tdms_files = []
        self.traces_manager = None
        self.current_trace_idx = 0

        # Extraction results
        self.event_manager = None
        self.events = []
        self.current_event_idx = 0

        self.setup_ui()
        self.connect_events()

    # -------------------------------
    # UI construction
    # -------------------------------
    def setup_ui(self):
        """Build the tab layout: inputs and parameters on top, plots below."""
        main_layout = QVBoxLayout(self)

        controls_layout = QHBoxLayout()
        controls_layout.addWidget(self._build_input_group(), stretch=2)
        controls_layout.addWidget(self._build_detection_group(), stretch=1)
        controls_layout.addWidget(self._build_baseline_group(), stretch=1)
        main_layout.addLayout(controls_layout)

        main_layout.addWidget(self._build_run_group())

        plots_layout = QHBoxLayout()
        self.trace_plot = pg.PlotWidget(title="Trace and estimated baseline")
        self._style_plot(self.trace_plot, left="Current (nA)", bottom="Time (s)")
        plots_layout.addWidget(self.trace_plot, stretch=2)

        self.event_plot = pg.PlotWidget(title="Extracted event")
        self._style_plot(self.event_plot, left="Current (nA)", bottom="Time (s)")
        plots_layout.addWidget(self.event_plot, stretch=1)
        main_layout.addLayout(plots_layout)

        main_layout.addWidget(self._build_output_group())

    def _build_input_group(self):
        """TDMS file selection and the acquisition time increment."""
        group = QGroupBox("Input files")
        layout = QVBoxLayout(group)

        button_row = QHBoxLayout()
        self.btn_select_files = QPushButton("Select TDMS files...")
        button_row.addWidget(self.btn_select_files)
        self.btn_select_folder = QPushButton("Select TDMS folder...")
        button_row.addWidget(self.btn_select_folder)
        self.btn_clear_files = QPushButton("Clear")
        button_row.addWidget(self.btn_clear_files)
        layout.addLayout(button_row)

        self.file_list = QListWidget()
        layout.addWidget(self.file_list)

        increment_field = QHBoxLayout()
        self.time_increment_input = self._make_field("1e-6")
        increment_field.addWidget(self.time_increment_input)
        self.btn_get_increment = QPushButton("Get from file")
        increment_field.addWidget(self.btn_get_increment)

        increment_row = QFormLayout()
        increment_row.addRow("Time increment (s):", increment_field)
        layout.addLayout(increment_row)

        return group

    def _build_detection_group(self):
        """Fields mapping one-to-one onto EventRules keys."""
        group = QGroupBox("Detection parameters")
        layout = QFormLayout(group)

        self.decimate_input = self._make_field(_DEFAULT_RULES["decimate factor"])
        layout.addRow("Decimate factor:", self.decimate_input)

        self.threshold_input = self._make_field(_DEFAULT_RULES["threshold"])
        layout.addRow("Threshold:", self.threshold_input)

        self.dip_tolerance_input = self._make_field(_DEFAULT_RULES["dip tolerance"])
        layout.addRow("Dip tolerance:", self.dip_tolerance_input)

        self.event_padding_input = self._make_field(_DEFAULT_RULES["event padding"])
        layout.addRow("Event padding:", self.event_padding_input)

        self.refine_smoothing_input = self._make_field(
            _DEFAULT_RULES["refine end smoothing"]
        )
        layout.addRow("Refine end smoothing:", self.refine_smoothing_input)

        return group

    def _build_baseline_group(self):
        """Baseline estimator choice, with per-estimator parameters stacked."""
        group = QGroupBox("Baseline estimation")
        layout = QVBoxLayout(group)

        self.estimator_combo = QComboBox()
        self.estimator_combo.addItems([MORPHOLOGICAL, RANK])
        layout.addWidget(self.estimator_combo)

        self.estimator_stack = QStackedWidget()

        morphological_page = QWidget()
        morphological_form = QFormLayout(morphological_page)
        self.morph_kernel_input = self._make_field(
            _DEFAULT_MORPHOLOGICAL["kernel_size"]
        )
        morphological_form.addRow("Kernel size:", self.morph_kernel_input)
        self.morph_smoothing_input = self._make_field(
            _DEFAULT_MORPHOLOGICAL["smoothing"]
        )
        morphological_form.addRow("Smoothing:", self.morph_smoothing_input)
        self.estimator_stack.addWidget(morphological_page)

        rank_page = QWidget()
        rank_form = QFormLayout(rank_page)
        self.rank_kernel_input = self._make_field(_DEFAULT_RANK["kernel_size"])
        rank_form.addRow("Kernel size:", self.rank_kernel_input)
        self.rank_percentile_input = self._make_field(_DEFAULT_RANK["rank"])
        rank_form.addRow("Percentile:", self.rank_percentile_input)
        self.estimator_stack.addWidget(rank_page)

        layout.addWidget(self.estimator_stack)
        return group

    def _build_run_group(self):
        """Trace navigation, per-trace previews, and the detection actions."""
        group = QGroupBox("Extraction")
        layout = QHBoxLayout(group)

        self.btn_prev_trace = QPushButton("< Previous trace")
        layout.addWidget(self.btn_prev_trace)
        self.btn_next_trace = QPushButton("Next trace >")
        layout.addWidget(self.btn_next_trace)

        layout.addWidget(self._vertical_separator())

        self.btn_preview_baseline = QPushButton("Preview baseline")
        layout.addWidget(self.btn_preview_baseline)
        self.btn_preview_corrected = QPushButton("Preview baseline corrected trace")
        layout.addWidget(self.btn_preview_corrected)
        self.btn_detect_this_trace = QPushButton("Detect events in this trace")
        layout.addWidget(self.btn_detect_this_trace)

        layout.addWidget(self._vertical_separator())

        self.btn_detect_all_traces = QPushButton("Detect events in all traces")
        layout.addWidget(self.btn_detect_all_traces)

        self.status_label = self._make_status_label("No files selected.")
        layout.addWidget(self.status_label, stretch=1)

        return group

    def _build_output_group(self):
        """Event gallery navigation and the hand-off to Tab 1."""
        group = QGroupBox("Extracted events")
        layout = QHBoxLayout(group)

        self.btn_prev_event = QPushButton("< Previous event")
        layout.addWidget(self.btn_prev_event)
        self.btn_next_event = QPushButton("Next event >")
        layout.addWidget(self.btn_next_event)

        self.event_view_combo = QComboBox()
        self.event_view_combo.addItems([RAW, DOWNSAMPLED, BASELINE_CORRECTED])
        layout.addWidget(self.event_view_combo)

        self.event_index_label = self._make_status_label("No events extracted.")
        layout.addWidget(self.event_index_label, stretch=1)

        self.btn_send_to_tab1 = QPushButton("Save to HDF / Send to Tab 1")
        layout.addWidget(self.btn_send_to_tab1)

        self._set_event_controls_enabled(False)
        return group

    def _vertical_separator(self):
        """A sunken vertical rule used to group the controls bar."""
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        return line

    def _make_field(self, value):
        """Parameter entry of fixed width, so its value cannot resize the layout."""
        field = QLineEdit(str(value))
        field.setMaximumWidth(_FIELD_MAX_WIDTH)
        return field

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
        self.btn_select_files.clicked.connect(self.on_select_files_clicked)
        self.btn_select_folder.clicked.connect(self.on_select_folder_clicked)
        self.btn_clear_files.clicked.connect(self.on_clear_files_clicked)
        self.btn_get_increment.clicked.connect(self.on_get_increment_clicked)
        self.estimator_combo.currentIndexChanged.connect(
            self.estimator_stack.setCurrentIndex
        )
        self.btn_prev_trace.clicked.connect(self.on_prev_trace_clicked)
        self.btn_next_trace.clicked.connect(self.on_next_trace_clicked)
        self.btn_preview_baseline.clicked.connect(self.on_preview_baseline_clicked)
        self.btn_preview_corrected.clicked.connect(self.on_preview_corrected_clicked)
        self.btn_detect_this_trace.clicked.connect(self.on_detect_this_trace_clicked)
        self.btn_detect_all_traces.clicked.connect(self.on_detect_all_traces_clicked)
        self.btn_prev_event.clicked.connect(self.on_prev_event_clicked)
        self.btn_next_event.clicked.connect(self.on_next_event_clicked)
        self.event_view_combo.currentIndexChanged.connect(self.on_event_view_changed)
        self.btn_send_to_tab1.clicked.connect(self.on_send_to_tab1_clicked)

    # -------------------------------
    # Parameter helpers
    # -------------------------------
    def build_rules(self):
        """Read the detection fields into an EventRules instance."""
        keys = [
            "decimate factor",
            "threshold",
            "dip tolerance",
            "event padding",
            "refine end smoothing",
        ]
        vals = [
            int(self.decimate_input.text()),
            float(self.threshold_input.text()),
            float(self.dip_tolerance_input.text()),
            int(self.event_padding_input.text()),
            float(self.refine_smoothing_input.text()),
        ]
        return EventRules(keys, vals)

    def build_baseline_estimator(self):
        """Construct the baseline estimator selected in the combo box."""
        if self.estimator_combo.currentText() == MORPHOLOGICAL:
            return MorphologicalEstimator(
                kernel_size=int(self.morph_kernel_input.text()),
                smoothing=float(self.morph_smoothing_input.text()),
            )
        return RankEstimator(
            kernel_size=int(self.rank_kernel_input.text()),
            percentile=float(self.rank_percentile_input.text()),
        )

    def _set_event_controls_enabled(self, enabled):
        self.btn_prev_event.setEnabled(enabled)
        self.btn_next_event.setEnabled(enabled)
        self.event_view_combo.setEnabled(enabled)
        self.btn_send_to_tab1.setEnabled(enabled)

    def set_status(self, message):
        """Update the status line, keeping the full text available on hover."""
        self.status_label.setText(message)
        self.status_label.setToolTip(message)

    def _refresh_file_list(self):
        self.file_list.clear()
        self.file_list.addItems([os.path.basename(f) for f in self.tdms_files])
        self.set_status(f"{len(self.tdms_files)} file(s) selected.")

    # -------------------------------
    # Handlers
    # -------------------------------
    def on_select_files_clicked(self):
        """Add individually chosen TDMS files to the input list."""
        filenames, _ = QFileDialog.getOpenFileNames(
            self, "Select TDMS files", "", "TDMS files (*.tdms)"
        )
        if not filenames:
            return
        self.tdms_files = sorted(set(self.tdms_files) | set(filenames))
        self._refresh_file_list()

    def on_select_folder_clicked(self):
        """Add every TDMS file in a chosen folder to the input list."""
        folder = QFileDialog.getExistingDirectory(self, "Select TDMS folder")
        if not folder:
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
        self._refresh_file_list()

    def on_clear_files_clicked(self):
        """Drop the current input selection and any extraction results."""
        self.tdms_files = []
        self.traces_manager = None
        self.current_trace_idx = 0
        self.event_manager = None
        self.events = []
        self.current_event_idx = 0
        self.trace_plot.clear()
        self.event_plot.clear()
        self.event_index_label.setText("No events extracted.")
        self._set_event_controls_enabled(False)
        self._refresh_file_list()
        self.set_status("No files selected.")

    def on_get_increment_clicked(self):
        """Read the acquisition time increment from the current TDMS file."""
        if not self.tdms_files:
            self.warning("Select at least one TDMS file first.")
            return

        path = self.tdms_files[self.current_trace_idx]
        try:
            tdms_file = TdmsFile.read_metadata(path)
            channels = [
                channel
                for group in tdms_file.groups()
                for channel in group.channels()
            ]
            if not channels:
                self.warning(f"No channels found in {os.path.basename(path)}")
                return
            # Mirror get_data()'s choice of the channel with the most samples.
            channel = max(channels, key=lambda c: c.properties.get("wf_samples", 0))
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

        self.time_increment_input.setText(repr(float(increment)))
        self.set_status(f"Time increment read from {os.path.basename(path)}.")

    def on_prev_trace_clicked(self):
        self.warning("Trace navigation is not implemented yet.")

    def on_next_trace_clicked(self):
        self.warning("Trace navigation is not implemented yet.")

    def on_preview_baseline_clicked(self):
        self.warning("Baseline preview is not implemented yet.")

    def on_preview_corrected_clicked(self):
        self.warning("Baseline corrected preview is not implemented yet.")

    def on_detect_this_trace_clicked(self):
        self.warning("Single-trace event detection is not implemented yet.")

    def on_detect_all_traces_clicked(self):
        self.warning("Event detection across all traces is not implemented yet.")

    def on_prev_event_clicked(self):
        self.warning("Event navigation is not implemented yet.")

    def on_next_event_clicked(self):
        self.warning("Event navigation is not implemented yet.")

    def on_event_view_changed(self):
        self.warning("Switching the event view is not implemented yet.")

    def on_send_to_tab1_clicked(self):
        self.warning("Saving to HDF / sending to Tab 1 is not implemented yet.")

    # -------------------------------
    # Tab lifecycle
    # -------------------------------
    def on_exit(self):
        """Called when the user switches away from this tab."""
        pass

    def re_init(self):
        """Called when the user switches back to this tab."""
        pass

    def warning(self, msg):
        """Display warning message."""
        print("Warning:", msg)
        QMessageBox.warning(None, "Warning", msg)
