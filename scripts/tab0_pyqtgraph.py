"""Tab 0: extract events from raw TDMS traces before they are loaded in Tab 1."""

import os
import sys
from collections import deque

import numpy as np
from nptdms import TdmsFile
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFontMetrics
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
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
    QStyle,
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
_MORPHOLOGICAL_HELP = MorphologicalEstimator().get_descriptions()
_RANK_HELP = RankEstimator().get_descriptions()

MORPHOLOGICAL = "Morphological"
RANK = "Rank"

# Event gallery view modes, mapping onto the Event data attributes.
RAW = "Raw"
DOWNSAMPLED = "Downsampled"
BASELINE_CORRECTED = "Baseline corrected"

# Parameter entry widths. Fixed so that the value a field holds can never widen
# the layout and push controls off-screen. Parameters are short numbers; the time
# increment is the exception, holding a value like 9.9999999999997e-07.
_FIELD_MAX_WIDTH = 60
_WIDE_FIELD_WIDTH = 110

# Gap used between panels, at the window edge, and inside the bottom panels, so
# the spacing is uniform and the panels stay short enough to leave the plots room.
_LAYOUT_GAP = 6

# How many rejected events can be restored.
_UNDO_DEPTH = 3

# Keyboard shortcuts, as (keys, what they do), shown in the shortcuts panel.
# `keyPressEvent` is what actually implements them; these are only the labels.
_SHORTCUTS = [
    ("q / e", "Previous / next trace"),
    ("\u2190 / \u2192", "Previous / next event"),
    ("r", "Reject event"),
    ("z", "Undo rejection"),
]

# Help for the controls that are neither event rules nor estimator settings, and
# so have nowhere in extractor_utils to be documented.
_TIME_INCREMENT_HELP = (
    "Seconds per raw sample, which every physical quantity downstream is "
    "derived from. The reciprocal of the sample rate."
)
_ESTIMATOR_HELP = (
    "The method used to estimate the baseline for each trace. "
    "See the documentation for each estimator for details."
)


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
        self.detected_traces = set()
        self.event_rules = None
        self.rejected_events = deque(maxlen=_UNDO_DEPTH)
        self.current_event_idx = 0
        self.current_event_region = None
        self.current_event_arrow = None
        self.threshold_line = None

        self.setup_ui()
        self.connect_events()

    # -------------------------------
    # UI construction
    # -------------------------------
    def setup_ui(self):
        """Build the tab layout: inputs and parameters on top, plots below."""
        main_layout = QVBoxLayout(self)
        # Outer margin matched to the spacing between panels, so the edges of the
        # window are no more generous than the gaps within it.
        main_layout.setContentsMargins(_LAYOUT_GAP, _LAYOUT_GAP, _LAYOUT_GAP, _LAYOUT_GAP)
        main_layout.setSpacing(_LAYOUT_GAP)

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

        # Needed for the tab to receive the navigation key presses itself.
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # Buttons and the file list would otherwise keep focus once clicked and
        # swallow the navigation keys: Qt steers focus with the arrows, and a
        # list consumes letters for type-ahead. Neither needs keyboard focus.
        for widget in self.findChildren(QPushButton) + [self.file_list]:
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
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
        self.time_increment_input = self._make_field("1e-6", _WIDE_FIELD_WIDTH)
        increment_field.addWidget(self.time_increment_input)
        self.btn_get_increment = QPushButton("Get from file")
        increment_field.addWidget(self.btn_get_increment)
        increment_field.addWidget(
            self._help_icon("Time increment", _TIME_INCREMENT_HELP)
        )

        increment_row = QFormLayout()
        increment_row.addRow("Time increment (s):", increment_field)
        layout.addLayout(increment_row)

        return group

    def _build_detection_group(self):
        """Fields mapping one-to-one onto EventRules keys."""
        group = QGroupBox("Detection parameters")
        layout = QFormLayout(group)

        self.decimate_input = self._make_field(_DEFAULT_RULES["decimate factor"])
        layout.addRow(
            "Decimate factor:",
            self._with_help(
                self.decimate_input, self._rule_help("decimate factor", "Decimate factor")
            ),
        )

        self.threshold_input = self._make_field(_DEFAULT_RULES["threshold"])
        layout.addRow(
            "Threshold:",
            self._with_help(self.threshold_input, self._rule_help("threshold", "Threshold")),
        )

        self.dip_tolerance_input = self._make_field(_DEFAULT_RULES["dip tolerance"])
        layout.addRow(
            "Dip tolerance:",
            self._with_help(
                self.dip_tolerance_input, self._rule_help("dip tolerance", "Dip tolerance")
            ),
        )

        self.event_padding_input = self._make_field(_DEFAULT_RULES["event padding"])
        layout.addRow(
            "Event padding (raw samples):",
            self._with_help(
                self.event_padding_input, self._rule_help("event padding", "Event padding")
            ),
        )

        self.edge_sigma_input = self._make_field(_DEFAULT_RULES["edge noise sigma"])
        layout.addRow(
            "Edge noise sigma:",
            self._with_help(
                self.edge_sigma_input, self._rule_help("edge noise sigma", "Edge noise sigma")
            ),
        )

        return group

    def _build_baseline_group(self):
        """Baseline estimator choice, with per-estimator parameters stacked."""
        group = QGroupBox("Baseline estimation")
        layout = QVBoxLayout(group)

        # Combo order sets the default estimator and must match the order the
        # pages are added to the stack, since the index drives both.
        estimator_row = QHBoxLayout()
        self.estimator_combo = QComboBox()
        self.estimator_combo.addItems([RANK, MORPHOLOGICAL])
        estimator_row.addWidget(self.estimator_combo)
        estimator_row.addWidget(
            self._help_icon("Baseline estimator", _ESTIMATOR_HELP)
        )
        layout.addLayout(estimator_row)

        self.estimator_stack = QStackedWidget()

        rank_page = QWidget()
        rank_form = QFormLayout(rank_page)
        self.rank_kernel_input = self._make_field(_DEFAULT_RANK["kernel_size"])
        rank_form.addRow(
            "Kernel size:",
            self._with_help(
                self.rank_kernel_input,
                self._help_icon("Kernel size", _RANK_HELP["kernel_size"]),
            ),
        )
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
        self.morph_kernel_input = self._make_field(
            _DEFAULT_MORPHOLOGICAL["kernel_size"]
        )
        morphological_form.addRow(
            "Kernel size:",
            self._with_help(
                self.morph_kernel_input,
                self._help_icon("Kernel size", _MORPHOLOGICAL_HELP["kernel_size"]),
            ),
        )
        self.morph_smoothing_input = self._make_field(
            _DEFAULT_MORPHOLOGICAL["smoothing"]
        )
        morphological_form.addRow(
            "Smoothing:",
            self._with_help(
                self.morph_smoothing_input,
                self._help_icon("Smoothing", _MORPHOLOGICAL_HELP["smoothing"]),
            ),
        )
        self.estimator_stack.addWidget(morphological_page)

        layout.addWidget(self.estimator_stack)
        return group

    def _build_run_group(self):
        """Trace navigation and the choice of what the trace plot shows."""
        group = QGroupBox("Trace")
        layout = QHBoxLayout(group)

        self.btn_prev_trace = QPushButton("< Prev")
        self.btn_prev_trace.setToolTip("Previous trace (q)")
        layout.addWidget(self.btn_prev_trace)
        self.btn_next_trace = QPushButton("Next >")
        self.btn_next_trace.setToolTip("Next trace (e)")
        layout.addWidget(self.btn_next_trace)

        # This combo and the checkbox beside it are the only things that decide
        # what the trace plot contains, so what it shows always matches them.
        self.trace_view_combo = QComboBox()
        self.trace_view_combo.addItems([RAW, DOWNSAMPLED, BASELINE_CORRECTED])
        self.trace_view_combo.setToolTip("Which version of the trace to plot")
        layout.addWidget(self.trace_view_combo)

        self.show_baseline_check = QCheckBox("Show baseline")
        layout.addWidget(self.show_baseline_check)

        self.status_label = self._make_status_label("No files selected.")
        layout.addWidget(self.status_label, stretch=1)

        return group

    def _build_output_group(self):
        """The two bottom panels: detection and hand-off, then event exploration.

        Each sits under the plot it belongs with, so the controls that act on the
        whole trace are beneath the trace and those that act on one event are
        beneath the gallery.
        """
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(_LAYOUT_GAP)
        # 3:2 between detection and exploration keeps the 2:1 proportion of the
        # plots above; the shortcuts panel's 1 takes the slack detection leaves
        # rather than eating into either of them.
        layout.addWidget(self._build_shortcuts_panel(), stretch=1)
        layout.addWidget(self._build_detection_panel(), stretch=3)
        layout.addWidget(self._build_exploration_panel(), stretch=2)
        self._set_event_controls_enabled(False)
        return container

    def _build_shortcuts_panel(self):
        """The keyboard shortcuts, filling the slack the detection panel leaves.

        Display only: the keys themselves are handled in `keyPressEvent`, so a
        binding added there belongs in `_SHORTCUTS` too.

        An Ignored horizontal policy keeps its contents out of the layout's
        minimum, so the panel gives its space back as the window narrows rather
        than widening the tab.
        """
        group = QGroupBox("Shortcuts")
        group.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        grid = QGridLayout(group)
        self._tighten(grid)
        grid.setHorizontalSpacing(_LAYOUT_GAP)
        for row, (keys, action) in enumerate(_SHORTCUTS):
            key_label = QLabel(f"<b>{keys}</b>")
            grid.addWidget(key_label, row, 0)
            # Status labels so a description clips instead of pushing the panel
            # wider, and carries its full text as a tooltip if it does clip.
            grid.addWidget(self._make_status_label(action), row, 1)
        # Takes any height the panel has spare, keeping the rows together at the
        # top rather than spread out.
        grid.setRowStretch(len(_SHORTCUTS), 1)
        grid.setColumnStretch(1, 1)
        return group

    def _build_detection_panel(self):
        """Detecting events across traces, filtering them, and handing them on."""
        group = QGroupBox("Detection and hand-off")
        rows = QVBoxLayout(group)
        self._tighten(rows)

        detect_row = QHBoxLayout()
        # Labels are kept short so a row does not set a minimum width that the
        # whole window then has to honour; the tooltips carry the full meaning.
        self.btn_detect_this_trace = QPushButton("Detect in trace")
        self.btn_detect_this_trace.setToolTip("Detect events in the current trace")
        detect_row.addWidget(self.btn_detect_this_trace)
        self.btn_detect_all_traces = QPushButton("Detect in all")
        self.btn_detect_all_traces.setToolTip("Detect events in all loaded traces")
        detect_row.addWidget(self.btn_detect_all_traces)
        # Detection and hand-off report beside the buttons that cause it. The
        # label yields space rather than claiming it, so it takes up the rest of
        # the row without widening the panel.
        self.detection_status_label = self._make_status_label("No files selected.")
        detect_row.addWidget(self.detection_status_label, stretch=1)
        rows.addLayout(detect_row)

        rows.addLayout(self._build_rejection_row())

        send_row = QHBoxLayout()
        self.btn_send_to_tab1 = QPushButton("Send to Tab 1")
        self.btn_send_to_tab1.setToolTip(
            "Hand the extracted events to Tab 1 for loading and pre-processing"
        )
        send_row.addWidget(self.btn_send_to_tab1)
        send_row.addWidget(QLabel("Send as:"))
        self.send_format_combo = QComboBox()
        self.send_format_combo.addItems([RAW, DOWNSAMPLED])
        self.send_format_combo.setToolTip(
            "Resolution the events are handed to Tab 1 in"
        )
        send_row.addWidget(self.send_format_combo)
        send_row.addStretch(1)
        rows.addLayout(send_row)
        return group

    def _build_exploration_panel(self):
        """Browsing the detected events one at a time."""
        group = QGroupBox("Event exploration")
        rows = QVBoxLayout(group)
        self._tighten(rows)

        # Position first so that it survives when a long file name is clipped.
        self.event_index_label = self._make_status_label("No events extracted.")
        rows.addWidget(self.event_index_label)

        browse_row = QHBoxLayout()
        self.btn_prev_event = QPushButton("< Prev")
        self.btn_prev_event.setToolTip("Previous event (left arrow)")
        browse_row.addWidget(self.btn_prev_event)
        self.btn_next_event = QPushButton("Next >")
        self.btn_next_event.setToolTip("Next event (right arrow)")
        browse_row.addWidget(self.btn_next_event)

        self.event_view_combo = QComboBox()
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
        browse_row.addStretch(1)
        rows.addLayout(browse_row)

        reject_row = QHBoxLayout()
        self.btn_reject_event = QPushButton("Reject event")
        self.btn_reject_event.setToolTip(
            "Remove the event on display from the set (r). Re-detecting the "
            "trace brings it back."
        )
        reject_row.addWidget(self.btn_reject_event)
        self.btn_undo_reject = QPushButton("Undo")
        self.btn_undo_reject.setToolTip(
            f"Restore the most recently rejected event (z). The last "
            f"{_UNDO_DEPTH} rejections can be undone."
        )
        reject_row.addWidget(self.btn_undo_reject)
        reject_row.addStretch(1)
        rows.addLayout(reject_row)
        return group

    def _build_rejection_row(self):
        """The automatic rejection rules applied while detecting."""
        layout = QHBoxLayout()

        self.reject_kickouts_check = QCheckBox("Reject kickouts")
        layout.addWidget(self.reject_kickouts_check)
        layout.addWidget(self._rule_help("reject kickouts", "Reject kickouts"))

        layout.addWidget(QLabel("range >"))
        self.kickout_range_input = self._make_field(_DEFAULT_RULES["kickout range"])
        layout.addWidget(self.kickout_range_input)
        layout.addWidget(QLabel("nA"))
        layout.addWidget(self._rule_help("kickout range", "Kickout range"))

        layout.addWidget(self._vertical_separator())

        self.skip_noisy_check = QCheckBox("Skip noisy traces")
        layout.addWidget(self.skip_noisy_check)
        layout.addWidget(self._rule_help("skip noisy traces", "Skip noisy traces"))

        layout.addWidget(QLabel("noise >"))
        self.noise_limit_input = self._make_field(_DEFAULT_RULES["noise limit"])
        layout.addWidget(self.noise_limit_input)
        layout.addWidget(QLabel("nA"))
        layout.addWidget(self._rule_help("noise limit", "Noise limit"))

        layout.addStretch(1)
        return layout

    def _tighten(self, layout):
        """Trim a panel's internal padding to the standard gap."""
        layout.setContentsMargins(_LAYOUT_GAP, _LAYOUT_GAP, _LAYOUT_GAP, _LAYOUT_GAP)
        layout.setSpacing(_LAYOUT_GAP // 2)

    def _vertical_separator(self):
        """A sunken vertical rule used to group the controls bar."""
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        return line

    def _make_field(self, value, width=_FIELD_MAX_WIDTH):
        """Parameter entry of fixed width.

        Fixed rather than merely capped, so that neither the value it holds nor
        the space its row happens to have can change how wide it is.
        """
        field = QLineEdit(str(value))
        field.setFixedWidth(width)
        return field

    def _help_icon(self, title, body):
        """An information icon whose tooltip explains one control.

        The tooltip is rich text so that Qt wraps it; as plain text a paragraph
        would be laid out as a single unreadable line.
        """
        icon = QLabel()
        pixmap = self.style().standardIcon(
            QStyle.StandardPixmap.SP_MessageBoxInformation
        ).pixmap(14, 14)
        if pixmap.isNull():
            icon.setText("ⓘ")  # circled latin small letter i
        else:
            icon.setPixmap(pixmap)
        icon.setToolTip(f"<b>{title}</b><br>{body}")
        return icon

    def _rule_help(self, key, title=None):
        """Help icon for an event rule, described in EventRules itself."""
        return self._help_icon(title or key.capitalize(), _DEFAULT_RULES.descriptions[key])

    def _with_help(self, widget, icon):
        """Lay a control out with its help icon immediately to the right."""
        row = QHBoxLayout()
        row.addWidget(widget)
        row.addWidget(icon)
        row.addStretch(1)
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
        self.btn_select_files.clicked.connect(self.on_select_files_clicked)
        self.btn_select_folder.clicked.connect(self.on_select_folder_clicked)
        self.btn_clear_files.clicked.connect(self.on_clear_files_clicked)
        self.btn_get_increment.clicked.connect(self.on_get_increment_clicked)
        self.threshold_input.textChanged.connect(self.on_threshold_changed)
        self.estimator_combo.currentIndexChanged.connect(
            self.estimator_stack.setCurrentIndex
        )
        self.btn_prev_trace.clicked.connect(self.on_prev_trace_clicked)
        self.btn_next_trace.clicked.connect(self.on_next_trace_clicked)
        self.trace_view_combo.currentIndexChanged.connect(self.on_trace_view_changed)
        self.show_baseline_check.toggled.connect(self.on_trace_view_changed)
        self.btn_detect_this_trace.clicked.connect(self.on_detect_this_trace_clicked)
        self.btn_detect_all_traces.clicked.connect(self.on_detect_all_traces_clicked)
        self.btn_prev_event.clicked.connect(self.on_prev_event_clicked)
        self.btn_next_event.clicked.connect(self.on_next_event_clicked)
        self.event_view_combo.currentIndexChanged.connect(self.on_event_view_changed)
        self.event_corrected_check.toggled.connect(self.on_event_view_changed)
        self.btn_reject_event.clicked.connect(self.on_reject_event_clicked)
        self.btn_undo_reject.clicked.connect(self.on_undo_reject_clicked)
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
            "edge noise sigma",
            "reject kickouts",
            "kickout range",
            "skip noisy traces",
            "noise limit",
        ]
        vals = [
            int(self.decimate_input.text()),
            float(self.threshold_input.text()),
            int(self.dip_tolerance_input.text()),
            int(self.event_padding_input.text()),
            float(self.edge_sigma_input.text()),
            self.reject_kickouts_check.isChecked(),
            float(self.kickout_range_input.text()),
            self.skip_noisy_check.isChecked(),
            float(self.noise_limit_input.text()),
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
        self.event_corrected_check.setEnabled(enabled)
        self.send_format_combo.setEnabled(enabled)
        self.btn_send_to_tab1.setEnabled(enabled)
        self.btn_reject_event.setEnabled(enabled)
        self._set_undo_enabled()

    def set_status(self, message):
        """Report on the trace: files, navigation and previews."""
        self.status_label.setText(message)
        self.status_label.setToolTip(message)

    def set_detection_status(self, message, with_total=True):
        """Report on detection, rejection and the hand-off, beside those controls.

        The running total of events the hand-off would carry is appended, since
        every message that changes the set needs to state it and a second label
        saying only that would repeat whatever this one already says.
        """
        if with_total and self.events:
            message = f"{message}  {len(self.events)} to send."
        self.detection_status_label.setText(message)
        self.detection_status_label.setToolTip(message)

    def _refresh_file_list(self):
        self.file_list.clear()
        self.file_list.addItems([os.path.basename(f) for f in self.tdms_files])
        self.set_status(f"{len(self.tdms_files)} file(s) selected.")

    def _set_trace_controls_enabled(self, enabled):
        self.btn_prev_trace.setEnabled(enabled)
        self.btn_next_trace.setEnabled(enabled)
        self.trace_view_combo.setEnabled(enabled)
        self.show_baseline_check.setEnabled(
            enabled and self.trace_view_combo.currentText() != BASELINE_CORRECTED
        )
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

        Adding files re-sorts the list, so the recorded trace positions no longer
        mean what they did and are dropped; the events themselves are keyed by
        file name and stay valid.
        """
        self.detected_traces = set()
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
        """Redraw the trace plot. The only way the plot is ever drawn.

        What appears is determined solely by the view combo and the show-baseline
        checkbox, so the controls cannot disagree with the plot. Detection is
        unaffected by the choice: it always works from the downsampled, baseline
        corrected signal.
        """
        view = self.trace_view_combo.currentText()
        with_baseline = self.show_baseline_check.isChecked()
        needs_baseline = with_baseline or view != RAW

        trace = self.current_trace()
        self._reset_trace_plot()
        if trace is None:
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

        self.trace_plot.plot(timebase, samples, pen="b", name=view)
        described = [view.lower()]

        if with_baseline and view != BASELINE_CORRECTED:
            # Estimated in downsampled space, so drawn on its own timebase; both
            # are in seconds, so it overlays the raw trace correctly too.
            self.trace_plot.plot(
                trace.get_timebase(downsampled=True),
                trace.baseline,
                pen="r",
                name="Baseline",
            )
            described.append("baseline shown")

        if view == BASELINE_CORRECTED:
            # The threshold is compared against this signal and no other.
            self.add_threshold_line()
            threshold = self.read_threshold()
            if threshold is not None:
                described.append(f"threshold {threshold:g}")

        found = self.events_in_trace(trace) if self.events else []
        if found:
            self.draw_event_overlays(found)
            described.append(f"{len(found)} event(s)")

        self.set_status(f"{self._trace_description(trace)} - {', '.join(described)}.")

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

    def detection_settings(self, extractor):
        """Everything that affects detection, for comparing one run against another.

        The baseline estimator is not part of the rules but changes detection just
        as much, so it is folded in here.
        """
        estimator = extractor.baseline_estimator
        return {
            **dict(extractor.rules),
            "estimator": estimator.name,
            **{f"estimator {k}": v for k, v in estimator.get_settings().items()},
        }

    def set_events(self, event_manager, detected_traces=(), rules=None):
        """Adopt a freshly detected set of events and refresh the event view.

        `detected_traces` records which traces the set covers, so that browsing
        past the last event knows which file to reach for next. `rules` records
        the settings the events were found with, so that the set is never
        extended under different ones.
        """
        self.event_manager = event_manager
        self.events = list(event_manager.events.values())
        self.detected_traces = set(detected_traces)
        self.event_rules = dict(rules) if rules is not None else None
        # Held events belong to the set being replaced, so they are not offered
        # for restoring into this one.
        self.rejected_events.clear()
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

    def trace_view_data(self, trace, view):
        """Samples and matching timebase for one of the three trace views."""
        if view == RAW:
            return trace.get_data(), trace.get_timebase()
        timebase = trace.get_timebase(downsampled=True)
        if view == DOWNSAMPLED:
            return trace.get_downsampled(), timebase
        return trace.get_baseline_removed_data(), timebase

    def draw_event_overlays(self, found):
        """Shade the detected events and mark the one on display."""
        for event in found:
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
        """Samples and time increment for the chosen representation.

        The correction offered here is the offset correction that gets exported,
        not the estimator correction that detection thresholds against.
        """
        corrected = self.event_corrected_check.isChecked()
        if self.event_view_combo.currentText() == RAW:
            samples = event.raw_offset_corrected() if corrected else event.raw
            return samples, event.time_increment_raw
        samples = event.ds_offset_corrected() if corrected else event.ds
        return samples, event.time_increment_ds

    def event_position(self):
        """Position of the displayed event within the set, e.g. "3 / 70"."""
        selected = self.current_event_idx + 1 if self.events else 0
        return f"{selected} / {len(self.events)}"

    def set_event_details(self, message):
        """Update the event provenance line, which clips when the bar is tight."""
        self.event_index_label.setText(message)
        self.event_index_label.setToolTip(message)

    def plot_current_event(self):
        """Draw the selected event in the chosen representation."""
        self.event_plot.clear()
        self.update_current_event_highlight()
        if not self.events:
            self.set_event_details("No events extracted.")
            return

        event = self.events[self.current_event_idx]
        mode = self.event_view_combo.currentText().lower()
        if self.event_corrected_check.isChecked():
            mode += ", baseline corrected"
        self.event_plot.setTitle(f"Extracted event - {mode}")
        data, increment = self.event_view_data(event)
        if data is None:
            self.set_event_details(f"{event.name}: no {mode.lower()} data.")
            return

        step = increment or 1.0
        self.event_plot.plot(np.arange(len(data)) * step, data, pen="b")

        # Where the extractor put the event's limits, the rest being padding.
        downsampled = self.event_view_combo.currentText() != RAW
        for index in event.limit_indices(downsampled=downsampled):
            self.event_plot.addItem(
                pg.InfiniteLine(
                    pos=index * step,
                    angle=90,
                    pen=pg.mkPen("r", style=Qt.PenStyle.DashLine),
                ),
                ignoreBounds=True,
            )

        self.set_event_details(
            f"{self.event_position()} - {event.name}, "
            f"{os.path.basename(event.file)} samples "
            f"{event.file_idx_start}-{event.file_idx_end}"
        )

    def read_threshold(self):
        """The detection threshold, or None while the field is not a number."""
        try:
            return float(self.threshold_input.text())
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
        self.detected_traces = set()
        self.current_event_idx = 0
        self.event_plot.clear()
        self.set_event_details("No events extracted.")
        self.set_detection_status("No files selected.", with_total=False)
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
            extractor.reset_report()
            event_manager = extractor.process_trace(trace)
        except Exception as exc:
            self.warning(f"Event detection failed: {exc}")
            return

        self.set_events(
            event_manager,
            detected_traces={self.current_trace_idx},
            rules=self.detection_settings(extractor),
        )
        self.refresh_trace_plot()
        if extractor.skipped_traces:
            self.set_detection_status(
                f"{self._trace_description(trace)}: skipped, baseline noise above "
                f"the limit."
            )
            return
        self.set_detection_status(
            f"{self._trace_description(trace)}: {len(event_manager)} event(s) detected"
            + self._rejection_summary(extractor)
            + "."
        )

    def _rejection_summary(self, extractor):
        """The trailing clause reporting whatever a run threw away."""
        parts = []
        if extractor.rejected_kickouts:
            parts.append(f"{extractor.rejected_kickouts} kickout(s) rejected")
        if extractor.skipped_traces:
            parts.append(f"{len(extractor.skipped_traces)} trace(s) skipped as noisy")
        return (", " + ", ".join(parts)) if parts else ""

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

        extractor.reset_report()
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

        # Everything visited counts as covered, including traces that yielded
        # nothing, so browsing forward does not reach back for them.
        self.set_events(
            event_manager,
            detected_traces=range(index + 1),
            rules=self.detection_settings(extractor),
        )
        trace = self.current_trace()
        if trace is not None:
            self.refresh_trace_plot()

        summary = f"{len(event_manager)} event(s) detected across {total} trace(s)"
        if cancelled:
            summary = f"Cancelled: {len(event_manager)} event(s) from the first {index + 1} trace(s)"
        summary += self._rejection_summary(extractor)
        if failures:
            summary += f"; {len(failures)} trace(s) failed"
            self.warning("Some traces could not be processed:\n" + "\n".join(failures))
        self.set_detection_status(summary + ".")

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
        """Step back, detecting the previous trace once past the first event."""
        if not self.events:
            return
        if self.current_event_idx == 0:
            if not self.extend_to_previous_trace():
                self.set_detection_status("Already at the first event.")
            return
        self.show_event(self.current_event_idx - 1)

    def on_next_event_clicked(self):
        """Step to the next event, detecting the next trace once past the last."""
        if not self.events:
            return
        if self.current_event_idx >= len(self.events) - 1:
            if not self.extend_to_next_trace():
                self.set_detection_status("Already at the last event.")
            return
        self.show_event(self.current_event_idx + 1)

    def next_undetected_trace(self):
        """Index of the first trace after the detected ones, or None if none remain.

        Counted from the trace the last event came from, so it does not matter
        whether the trace plot has since been moved by hand.
        """
        if not self.events or self.traces_manager is None:
            return None
        last = self.trace_index_for(self.events[-1])
        if last is None:
            return None
        # Traces already holding events are identified by name, so that adding
        # files (which reorders the list) can never cause one to be detected
        # twice; the index set additionally covers traces that yielded nothing.
        detected_names = {event.file for event in self.events}
        for index in range(last + 1, len(self.tdms_files)):
            trace = self.traces_manager[index]
            if index in self.detected_traces or trace.get_name() in detected_names:
                continue
            return index
        return None

    def previous_undetected_trace(self):
        """Index of the last trace before the detected ones, or None if none remain."""
        if not self.events or self.traces_manager is None:
            return None
        first = self.trace_index_for(self.events[0])
        if first is None:
            return None
        detected_names = {event.file for event in self.events}
        for index in range(first - 1, -1, -1):
            trace = self.traces_manager[index]
            if index in self.detected_traces or trace.get_name() in detected_names:
                continue
            return index
        return None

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
        for event in ordered:
            event.name = f"Event {len(manager) + 1}"
            manager.add_event(event)
        self.event_manager = manager
        self.events = ordered

    def extend_to_next_trace(self):
        """Detect the next trace and step into its first event."""
        return self.extend_with_trace(self.next_undetected_trace())

    def extend_to_previous_trace(self):
        """Detect the previous trace and step into its last event."""
        return self.extend_with_trace(
            self.previous_undetected_trace(), land_on_last=True
        )

    def extend_with_trace(self, trace_index, land_on_last=False):
        """Detect one more trace into the current set and step into its events.

        Lets the user browse off either end of a trace straight into the
        neighbouring one without returning to the detect button. Only one trace
        is processed per press, so a run of traces holding no events cannot
        freeze the window. Returns False when there is nothing left to detect.
        """
        if trace_index is None:
            return False

        extractor = self.build_extractor()
        increment = self.read_time_increment()
        if extractor is None or increment is None:
            return False

        # One event set must mean one set of settings: extending it under changed
        # ones would silently mix events found under different rules.
        settings = self.detection_settings(extractor)
        if self.event_rules is not None and settings != self.event_rules:
            changed = sorted(
                key for key, value in settings.items()
                if self.event_rules.get(key) != value
            )
            self.warning(
                "Detection settings have changed since these events were found "
                f"({', '.join(changed)}). Re-detect to apply them."
            )
            return True  # handled: do not fall through to the end-of-set message

        trace = self.traces_manager[trace_index]
        trace.set_time_increment(increment)
        known = len(self.event_manager.events)
        try:
            extractor.reset_report()
            extractor.process_trace(trace, self.event_manager)
        except Exception as exc:
            self.warning(f"Event detection failed: {exc}")
            return False

        self.detected_traces.add(trace_index)
        added = list(self.event_manager.events.values())[known:]
        self.events = list(self.event_manager.events.values())
        self.reorder_events()

        if added:
            positions = {id(event): index for index, event in enumerate(self.events)}
            landing = [positions[id(event)] for event in added]
            self.show_event(max(landing) if land_on_last else min(landing))
            self.set_detection_status(
                f"{self._trace_description(trace)}: {len(added)} event(s) detected"
                + self._rejection_summary(extractor)
                + "."
            )
        else:
            # Nothing here to move on to; show the trace so it is clear why.
            self.show_trace(trace_index)
            reason = (
                "skipped, baseline noise above the limit"
                if extractor.skipped_traces
                else "no events detected"
            )
            self.set_detection_status(
                f"{self._trace_description(trace)}: {reason}"
                + self._rejection_summary(extractor)
                + ". Press again for the next trace."
            )
        return True

    def _set_undo_enabled(self):
        """Offer undo only while there is something to restore, and say how much."""
        depth = len(self.rejected_events)
        self.btn_undo_reject.setEnabled(bool(depth))
        self.btn_undo_reject.setText(f"Undo ({depth})" if depth else "Undo")

    def on_reject_event_clicked(self):
        """Drop the event on display from the set, keeping it for undo."""
        if not self.events:
            return

        event = self.events[self.current_event_idx]
        self.event_manager.remove_event(event.name)
        self.rejected_events.append(event)
        self.events = list(self.event_manager.events.values())
        self.reorder_events()
        self._set_undo_enabled()

        if not self.events:
            self.current_event_idx = 0
            self._set_event_controls_enabled(False)
            self.event_plot.clear()
            self.set_event_details("No events left.")
            self.refresh_trace_plot()
            self.set_detection_status("Rejected the last remaining event.")
            return

        # Hold position so the next event takes its place, or step back if the
        # rejected one was at the end.
        self.current_event_idx = min(self.current_event_idx, len(self.events) - 1)
        self.refresh_trace_plot()
        self.plot_current_event()
        self.set_detection_status(f"Rejected {event.name}.")

    def on_undo_reject_clicked(self):
        """Restore the most recently rejected event and show it."""
        if not self.rejected_events:
            return
        if self.event_manager is None:
            return

        event = self.rejected_events.pop()
        # Appended to the list rather than added to the manager: names are
        # reassigned on every reorder, so this event's old name almost certainly
        # belongs to a different event now and adding it by name would evict that
        # one. reorder_events rebuilds the manager from the list.
        self.events = self.events + [event]
        self.reorder_events()
        self._set_undo_enabled()
        self._set_event_controls_enabled(True)

        restored = next(
            (index for index, held in enumerate(self.events) if held is event), 0
        )
        self.current_event_idx = restored
        self.refresh_trace_plot()
        self.plot_current_event()
        self.set_detection_status(f"Restored {self.events[restored].name}.")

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

    def on_send_to_tab1_clicked(self):
        """Hand the extracted events to Tab 1 as if it had loaded them itself.

        Events go across either at raw resolution or decimated, per the "Send as"
        choice, offset corrected so the padding before each event sits at zero:
        Tab 1 expects zero-baselined traces with negative dips. The sample rate
        and the padding are handed over in the matching sample space so that
        Tab 1's durations, charges and event bounds all come out right.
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

        downsampled = self.send_format_combo.currentText() == DOWNSAMPLED
        try:
            if downsampled:
                traces = [event.ds_offset_corrected() for event in self.events]
                factor = self.events[0].downsample_factor
                increment *= factor
                padding = self.events[0].lead_padding_ds
            else:
                traces = [event.raw_offset_corrected() for event in self.events]
                padding = self.events[0].lead_padding_raw
        except ValueError as exc:
            self.warning(f"Could not prepare the events: {exc}")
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
        # Tab 1 trims this many samples off each end to find the event bounds, so
        # it has to be the padding in the space the traces were sent in.
        plot1.numpoints_start_end = padding

        # A fresh dataset: detach any previously open analysis file so that
        # pre-processing creates a new one, and let Tab 1 load again.
        self.parent.hdf_filepath = None
        self.parent.update_window_title()
        plot1.btn_load_data.setEnabled(True)
        self.parent.load_button.setEnabled(True)

        plot1.on_traces_loaded()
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
        pass

    def re_init(self):
        """Called when the user switches back to this tab."""
        pass

    def keyPressEvent(self, event):
        """Keyboard equivalents for the navigation and rejection buttons.

        The bindings are listed for the user in the shortcuts panel, built by
        `_build_shortcuts_panel`; keep the two in step. Every handler below
        already does nothing when there is nothing to act on, so a shortcut
        pressed at the wrong moment is harmless.

        Ignored while a parameter field has focus, so that typing a value is
        never mistaken for navigation.
        """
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
        elif key == Qt.Key.Key_Z:
            self.on_undo_reject_clicked()
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    def warning(self, msg):
        """Display warning message."""
        print("Warning:", msg)
        QMessageBox.warning(None, "Warning", msg)
