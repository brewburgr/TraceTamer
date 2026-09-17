"""Tab 0: extract events from raw TDMS traces before they are loaded in Tab 1."""

import os
import sys

import numpy as np
from nptdms import TdmsFile
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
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
    QProgressDialog,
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
from event_detection import EventExtractor
from events import EventManager, EventRules
from traces import traces_manager_from_filelist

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
        self.current_event_region = None
        self.current_event_arrow = None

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
        # Full traces run to millions of samples; draw only what is on screen.
        self.trace_plot.setDownsampling(auto=True, mode="peak")
        self.trace_plot.setClipToView(True)
        self.trace_plot.addLegend(offset=(-10, 10))
        # The event marker hangs from the top of the axes, so it has to follow
        # the view as the user zooms or pans.
        self.trace_plot.getViewBox().sigRangeChanged.connect(
            self.on_trace_range_changed
        )
        self.trace_plot.scene().sigMouseClicked.connect(self.on_trace_plot_clicked)
        plots_layout.addWidget(self.trace_plot, stretch=2)

        self.event_plot = pg.PlotWidget(title="Extracted event")
        self._style_plot(self.event_plot, left="Current (nA)", bottom="Time (s)")
        plots_layout.addWidget(self.event_plot, stretch=1)
        main_layout.addLayout(plots_layout)

        main_layout.addWidget(self._build_output_group())

        self._set_trace_controls_enabled(False)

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
        """Trace navigation, the full-trace view, and the per-trace previews."""
        group = QGroupBox("Trace")
        layout = QHBoxLayout(group)

        self.btn_prev_trace = QPushButton("< Previous trace")
        layout.addWidget(self.btn_prev_trace)
        self.btn_next_trace = QPushButton("Next trace >")
        layout.addWidget(self.btn_next_trace)

        self.trace_view_combo = QComboBox()
        self.trace_view_combo.addItems([BASELINE_CORRECTED, DOWNSAMPLED])
        layout.addWidget(self.trace_view_combo)

        layout.addWidget(self._vertical_separator())

        self.btn_preview_baseline = QPushButton("Preview baseline")
        layout.addWidget(self.btn_preview_baseline)
        self.btn_preview_corrected = QPushButton("Preview baseline corrected trace")
        layout.addWidget(self.btn_preview_corrected)

        self.status_label = self._make_status_label("No files selected.")
        layout.addWidget(self.status_label, stretch=1)

        return group

    def _build_output_group(self):
        """Event detection, gallery navigation, and the hand-off to Tab 1.

        The detection actions sit next to the event plot they populate.
        """
        group = QGroupBox("Events")
        layout = QHBoxLayout(group)

        self.btn_detect_this_trace = QPushButton("Detect events in this trace")
        layout.addWidget(self.btn_detect_this_trace)
        self.btn_detect_all_traces = QPushButton("Detect events in all traces")
        layout.addWidget(self.btn_detect_all_traces)

        layout.addWidget(self._vertical_separator())

        self.btn_prev_event = QPushButton("< Previous event")
        layout.addWidget(self.btn_prev_event)
        self.btn_next_event = QPushButton("Next event >")
        layout.addWidget(self.btn_next_event)

        self.event_view_combo = QComboBox()
        self.event_view_combo.addItems([RAW, DOWNSAMPLED, BASELINE_CORRECTED])
        layout.addWidget(self.event_view_combo)

        self.event_index_label = self._make_status_label("No events extracted.")
        layout.addWidget(self.event_index_label, stretch=1)

        self.btn_send_to_tab1 = QPushButton("Send events to Tab 1")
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
        self.trace_view_combo.currentIndexChanged.connect(self.on_trace_view_changed)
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

    def _set_trace_controls_enabled(self, enabled):
        self.btn_prev_trace.setEnabled(enabled)
        self.btn_next_trace.setEnabled(enabled)
        self.trace_view_combo.setEnabled(enabled)
        self.btn_preview_baseline.setEnabled(enabled)
        self.btn_preview_corrected.setEnabled(enabled)
        self.btn_detect_this_trace.setEnabled(enabled)
        self.btn_detect_all_traces.setEnabled(enabled)

    # -------------------------------
    # Trace access and navigation
    # -------------------------------
    def read_time_increment(self):
        """Parse the time increment field, warning and returning None if invalid."""
        text = self.time_increment_input.text()
        try:
            increment = float(text)
        except ValueError:
            self.warning(f"Time increment is not a number: {text!r}")
            return None
        if increment <= 0:
            self.warning(f"Time increment must be positive, got {increment}.")
            return None
        return increment

    def rebuild_traces_manager(self):
        """Rebuild the (lazy) traces manager from the current file selection.

        Nothing is read from disk here: each trace loads itself when first used.
        """
        if not self.tdms_files:
            self.traces_manager = None
            self.current_trace_idx = 0
            self._set_trace_controls_enabled(False)
            self.trace_plot.clear()
            return

        self.traces_manager = traces_manager_from_filelist(self.tdms_files, lazy=True)
        self.current_trace_idx = 0
        self._set_trace_controls_enabled(True)
        self.show_trace(0)

    def current_trace(self):
        """The trace being viewed, with the current time increment applied."""
        if self.traces_manager is None or not len(self.tdms_files):
            return None
        trace = self.traces_manager[self.current_trace_idx]
        increment = self.read_time_increment()
        if increment is None:
            return None
        trace.set_time_increment(increment)
        return trace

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
        self.refresh_trace_plot()

    def refresh_trace_plot(self):
        """Redraw the left plot.

        Once events exist, show the chosen representation with them highlighted so
        detection can be checked trace by trace; before that, show the raw trace.
        """
        if not self.events:
            self.plot_current_trace()
            return

        trace = self.current_trace()
        if trace is None:
            return
        self.plot_trace_with_events(trace)
        self.set_status(
            f"{self._trace_description(trace)}: "
            f"{len(self.events_in_trace(trace))} event(s) detected."
        )

    def _reset_trace_plot(self):
        """Clear the trace plot and its legend entries together."""
        legend = self.trace_plot.plotItem.legend
        if legend is not None:
            legend.clear()
        self.trace_plot.clear()
        # Cleared along with everything else; rebuilt by plot_trace_with_events.
        self.current_event_region = None
        self.current_event_arrow = None

    def _trace_description(self, trace):
        return (
            f"Trace {self.current_trace_idx + 1}/{len(self.tdms_files)}: "
            f"{os.path.basename(trace.get_name())}"
        )

    def plot_current_trace(self):
        """Draw the current trace against its timebase."""
        trace = self.current_trace()
        self._reset_trace_plot()
        if trace is None:
            return

        try:
            data = trace.get_data()
        except Exception as exc:
            self.warning(f"Could not read {os.path.basename(trace.get_name())}: {exc}")
            return

        self.trace_plot.plot(trace.get_timebase(), data, pen="b", name="Raw")
        self.set_status(f"{self._trace_description(trace)} ({len(data)} samples)")

    # -------------------------------
    # Baseline preview
    # -------------------------------
    def prepare_current_trace(self):
        """Downsample the current trace and estimate and remove its baseline.

        Returns the prepared Trace, or None if a parameter was invalid. The work
        is redone on every call so a preview always reflects the fields as they
        stand, and it leaves the trace in the state event detection expects.
        """
        trace = self.current_trace()
        if trace is None:
            return None

        try:
            rules = self.build_rules()
            estimator = self.build_baseline_estimator()
        except ValueError as exc:
            self.warning(f"Invalid parameter: {exc}")
            return None

        try:
            downsampled = trace.downsample(rules["decimate factor"])
            trace.set_baseline(estimator.estimate_baseline(downsampled))
            trace.remove_baseline()
        except Exception as exc:
            self.warning(f"Could not estimate the baseline: {exc}")
            return None
        return trace

    def on_preview_baseline_clicked(self):
        """Overlay the estimated baseline on the downsampled trace."""
        trace = self.prepare_current_trace()
        if trace is None:
            return

        timebase = trace.get_timebase(downsampled=True)
        self._reset_trace_plot()
        self.trace_plot.plot(
            timebase, trace.get_downsampled(), pen="b", name="Downsampled"
        )
        self.trace_plot.plot(timebase, trace.baseline, pen="r", name="Baseline")
        self.set_status(
            f"{self._trace_description(trace)}: baseline from "
            f"{self.estimator_combo.currentText().lower()} estimator, "
            f"decimated by {trace.downsample_factor}."
        )

    # -------------------------------
    # Event detection
    # -------------------------------
    def build_extractor(self):
        """EventExtractor over the current traces, or None if a field is invalid."""
        if self.traces_manager is None:
            self.warning("Select at least one TDMS file first.")
            return None
        try:
            return EventExtractor(
                self.traces_manager, self.build_rules(), self.build_baseline_estimator()
            )
        except ValueError as exc:
            self.warning(f"Invalid parameter: {exc}")
            return None

    def set_events(self, event_manager):
        """Adopt a freshly detected set of events and refresh the event view."""
        self.event_manager = event_manager
        self.events = list(event_manager.events.values())
        self.current_event_idx = 0
        self._set_event_controls_enabled(bool(self.events))
        self.plot_current_event()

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

    def trace_view_data(self, trace):
        """Samples for the full-trace representation chosen in the combo."""
        if self.trace_view_combo.currentText() == DOWNSAMPLED:
            return trace.get_downsampled()
        return trace.get_baseline_removed_data()

    def plot_trace_with_events(self, trace):
        """Show the chosen full-trace representation with detected events shaded."""
        trace = self.ensure_prepared(trace)
        if trace is None:
            return

        self._reset_trace_plot()
        self.trace_plot.plot(
            trace.get_timebase(downsampled=True),
            self.trace_view_data(trace),
            pen="b",
            name=self.trace_view_combo.currentText(),
        )
        for event in self.events_in_trace(trace):
            region = pg.LinearRegionItem(
                self._event_span(event),
                movable=False,
                brush=pg.mkBrush(255, 0, 0, 40),
            )
            region.setZValue(-10)
            self.trace_plot.addItem(region)

        # Sits above the other events so the one on display stands out.
        self.current_event_region = pg.LinearRegionItem(
            (0, 0),
            movable=False,
            brush=pg.mkBrush(0, 170, 0, 90),
            pen=pg.mkPen(0, 130, 0),
        )
        self.current_event_region.setZValue(-5)
        self.trace_plot.addItem(self.current_event_region)

        # angle=-90 points the arrow down, with its body above the tip.
        self.current_event_arrow = pg.ArrowItem(
            angle=-90,
            headLen=20,
            brush=pg.mkBrush(0, 170, 0),
            pen=pg.mkPen(0, 130, 0),
        )
        self.current_event_arrow.setZValue(10)
        self.trace_plot.addItem(self.current_event_arrow, ignoreBounds=True)

        self.update_current_event_highlight()

    def _event_span(self, event):
        """The event's (start, end) position on the downsampled timebase."""
        return (
            event.file_idx_start * event.time_increment_ds,
            event.file_idx_end * event.time_increment_ds,
        )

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

        span = self.current_event_span()
        if span is None:
            for marker in markers:
                if marker is not None:
                    marker.setVisible(False)
            return

        if self.current_event_region is not None:
            self.current_event_region.setRegion(span)
            self.current_event_region.setVisible(True)
        if self.current_event_arrow is not None:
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
        # Drop the tip clear of the top edge so the arrow body stays on screen.
        arrow.setPos((span[0] + span[1]) / 2, top - 30 * pixel_height)

    def on_trace_range_changed(self, *args):
        """Keep the arrow pinned to the top of the axes when the view moves."""
        self.position_current_event_arrow()

    def event_at(self, x):
        """The displayed trace's event whose highlight covers `x`, if any.

        Spans are widened by a few pixels so that brief events stay clickable
        when the whole trace is in view, and the nearest match wins where
        neighbouring events overlap.
        """
        if not self.events or self.traces_manager is None:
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
        if mouse_event.button() != Qt.MouseButton.LeftButton:
            return

        position = self.trace_plot.getViewBox().mapSceneToView(mouse_event.scenePos())
        event = self.event_at(position.x())
        if event is None:
            return

        self.show_event(self.events.index(event))

    def event_view_data(self, event):
        """Samples and time increment for the representation chosen in the combo."""
        mode = self.event_view_combo.currentText()
        if mode == RAW:
            return event.raw, event.time_increment_raw
        if mode == DOWNSAMPLED:
            return event.ds, event.time_increment_ds
        return event.bsln_removed, event.time_increment_ds

    def plot_current_event(self):
        """Draw the selected event in the chosen representation."""
        self.event_plot.clear()
        self.update_current_event_highlight()
        if not self.events:
            self.event_index_label.setText("No events extracted.")
            return

        event = self.events[self.current_event_idx]
        mode = self.event_view_combo.currentText()
        self.event_plot.setTitle(f"Extracted event - {mode.lower()}")
        data, increment = self.event_view_data(event)
        if data is None:
            self.event_index_label.setText(f"{event.name}: no {mode.lower()} data.")
            return

        self.event_plot.plot(np.arange(len(data)) * (increment or 1.0), data, pen="b")
        self.event_index_label.setText(
            f"{event.name} ({self.current_event_idx + 1}/{len(self.events)}) - "
            f"{os.path.basename(event.file)} samples "
            f"{event.file_idx_start}-{event.file_idx_end}"
        )

    def on_preview_corrected_clicked(self):
        """Show the baseline corrected trace with the detection threshold."""
        trace = self.prepare_current_trace()
        if trace is None:
            return

        self._reset_trace_plot()
        self.trace_plot.plot(
            trace.get_timebase(downsampled=True),
            trace.get_baseline_removed_data(),
            pen="b",
            name="Baseline corrected",
        )

        threshold = float(self.threshold_input.text())
        self.trace_plot.addItem(
            pg.InfiniteLine(
                pos=threshold,
                angle=0,
                pen=pg.mkPen("r", style=Qt.PenStyle.DashLine),
                label=f"threshold = {threshold:g}",
            )
        )
        self.set_status(
            f"{self._trace_description(trace)}: baseline corrected, "
            f"threshold {threshold:g}."
        )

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
        self.rebuild_traces_manager()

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
        self.rebuild_traces_manager()

    def on_clear_files_clicked(self):
        """Drop the current input selection and any extraction results."""
        self.tdms_files = []
        self.event_manager = None
        self.events = []
        self.current_event_idx = 0
        self.event_plot.clear()
        self.event_index_label.setText("No events extracted.")
        self._set_event_controls_enabled(False)
        self._refresh_file_list()
        self.rebuild_traces_manager()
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
        """Step to the previous trace, stopping at the first."""
        if self.current_trace_idx == 0:
            self.set_status("Already at the first trace.")
            return
        self.show_trace(self.current_trace_idx - 1)

    def on_next_trace_clicked(self):
        """Step to the next trace, stopping at the last."""
        if self.current_trace_idx >= len(self.tdms_files) - 1:
            self.set_status("Already at the last trace.")
            return
        self.show_trace(self.current_trace_idx + 1)

    def on_detect_this_trace_clicked(self):
        """Detect events in the current trace, replacing any previous results."""
        trace = self.current_trace()
        if trace is None:
            return
        extractor = self.build_extractor()
        if extractor is None:
            return

        try:
            event_manager = extractor.process_trace(trace)
        except Exception as exc:
            self.warning(f"Event detection failed: {exc}")
            return

        self.set_events(event_manager)
        self.plot_trace_with_events(trace)
        self.set_status(
            f"{self._trace_description(trace)}: {len(event_manager)} event(s) detected."
        )

    def on_detect_all_traces_clicked(self):
        """Detect events across every selected trace, accumulating the results."""
        extractor = self.build_extractor()
        if extractor is None:
            return
        increment = self.read_time_increment()
        if increment is None:
            return

        total = len(self.tdms_files)
        progress = QProgressDialog("Detecting events...", "Cancel", 0, total, self)
        progress.setWindowTitle("Event detection")
        progress.setModal(True)
        progress.show()

        event_manager = EventManager()
        cancelled = False
        failures = []
        for index, trace in enumerate(self.traces_manager):
            progress.setLabelText(
                f"Detecting events in {index + 1}/{total}: "
                f"{os.path.basename(trace.get_name())}"
            )
            try:
                trace.set_time_increment(increment)
                extractor.process_trace(trace, event_manager)
            except Exception as exc:
                failures.append(f"{os.path.basename(trace.get_name())}: {exc}")
            finally:
                # Release each trace as we go; the events keep their own copies.
                trace.unload()

            progress.setValue(index + 1)
            QApplication.processEvents()  # Keep UI responsive
            if progress.wasCanceled():
                cancelled = True
                break
        progress.close()

        self.set_events(event_manager)
        trace = self.current_trace()
        if trace is not None:
            self.plot_trace_with_events(trace)

        summary = f"{len(event_manager)} event(s) detected across {total} trace(s)"
        if cancelled:
            summary = f"Cancelled: {len(event_manager)} event(s) from the first {index + 1} trace(s)"
        if failures:
            summary += f"; {len(failures)} trace(s) failed"
            self.warning("Some traces could not be processed:\n" + "\n".join(failures))
        self.set_status(summary + ".")

    def trace_index_for(self, event):
        """Position in the traces manager of the trace `event` came from."""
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

    def on_prev_event_clicked(self):
        """Step to the previous event, stopping at the first."""
        if not self.events:
            return
        if self.current_event_idx == 0:
            self.set_status("Already at the first event.")
            return
        self.show_event(self.current_event_idx - 1)

    def on_next_event_clicked(self):
        """Step to the next event, stopping at the last."""
        if not self.events:
            return
        if self.current_event_idx >= len(self.events) - 1:
            self.set_status("Already at the last event.")
            return
        self.show_event(self.current_event_idx + 1)

    def on_event_view_changed(self):
        """Redraw the current event in the newly selected representation."""
        self.plot_current_event()

    def on_trace_view_changed(self):
        """Redraw the full trace in the newly selected representation."""
        trace = self.current_trace()
        if trace is None:
            return
        self.plot_trace_with_events(trace)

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

    def on_send_to_tab1_clicked(self):
        """Hand the extracted events to Tab 1 as if it had loaded them itself.

        Events go across at raw resolution with the estimated baseline removed:
        Tab 1 expects zero-baselined traces with negative dips, and its duration
        and charge columns assume one sample per microsecond.
        """
        plot1 = getattr(self.parent, "plot1", None)
        if plot1 is None:
            self.warning("Tab 1 is not available.")
            return
        if not self.events:
            self.warning("No events to send. Detect events first.")
            return
        increment = self.read_time_increment()
        if increment is None:
            return

        try:
            traces = [event.raw_baseline_corrected() for event in self.events]
        except ValueError as exc:
            self.warning(f"Could not baseline correct the events: {exc}")
            return

        if not self._confirm_replace_tab1_data(plot1):
            return

        sources = []
        for event in self.events:
            start, end = event.raw_file_coords()
            sources.append(f"{os.path.basename(event.file)}:{start}-{end}")

        plot1.raw_traces_mem = traces
        plot1.rawfilelengths = [len(trace) for trace in traces]
        plot1.numfiles = len(traces)
        plot1.file_names = list(self.tdms_files)
        plot1.trace_sources = sources
        plot1.datapath = os.path.dirname(self.tdms_files[0])
        self.parent.datapath = plot1.datapath
        plot1.sample_rate_khz = round(1.0 / (increment * 1000.0), 6)
        try:
            rules = self.build_rules()
            plot1.numpoints_start_end = (
                rules["event padding"] * rules["decimate factor"]
            )
        except ValueError:
            pass  # Tab 1 keeps its own default for the length-based bounds.

        # A fresh dataset: detach any previously open analysis file so that
        # pre-processing creates a new one, and let Tab 1 load again.
        self.parent.hdf_filepath = None
        self.parent.update_window_title()
        plot1.btn_load_data.setEnabled(True)
        self.parent.load_button.setEnabled(True)

        plot1.on_traces_loaded()
        self.set_status(f"Sent {len(traces)} event(s) to Tab 1.")
        self.parent.tab_widget.setCurrentIndex(1)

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
