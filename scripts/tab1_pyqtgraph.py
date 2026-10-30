import sys
import os
import re
import glob
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import butter, bessel, lfilter
from nptdms import TdmsFile
from collections import deque
from contextlib import nullcontext

import tables as tb
from PyQt6.QtWidgets import (
    QFileDialog,
    QMessageBox,
    QInputDialog,
    QComboBox,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
    QPushButton,
    QLabel,
    QGridLayout,
    QGroupBox,
    QDialog,
    QCheckBox,
    QLineEdit,
    QProgressDialog,
    QApplication,
    QStackedWidget,
    QDoubleSpinBox,
)
from PyQt6.QtCore import Qt, QEventLoop
import pyqtgraph as pg
import warnings

import denoise
import misc
from hdf_saving import (
    staged_hdf_save, encode_settings, decode_settings, global_detection_settings,
)
from traces import refine_edge_to_baseline, walk_edge_to_threshold

BOUNDARY_METHODS = [
    ("Length-based event limit detection", "Duration length"),
    ("Threshold-based event limit detection", "Threshold"),
    ("Local baseline / noise (Tab0)", "Local baseline noise"),
    ("Simple threshold", "Simple threshold"),
]

# These settings share one HDF attribute. Incoming Tab 0 bounds stay in memory.
THRESHOLD_PARAMETER_KEYS = (
    "threshold", "processing_method", "numpoints_start_end",
    "threshold_start_x", "threshold_start_y", "threshold_start_xmin",
    "threshold_stop_x", "threshold_stop_y", "simple_threshold",
    "noise_seed_threshold", "noise_window", "noise_sigma", "noise_settling",
)


def gaussian(x, *p):
    A, mu, sigma, offset = p
    return A * np.exp(-((x - mu) ** 2) / (2.0 * sigma**2)) + offset


class EventTimestampsDialog(QDialog):
    """Load event times before preprocessing, without writing an analysis file."""

    def __init__(self, parent, dialog_parent=None):
        super().__init__(dialog_parent or parent)
        self.event_view = parent
        self.setWindowTitle("Load/create event timestamps")
        layout = QVBoxLayout(self)
        note = QLabel(
            "The statistics rows must follow the same order as the loaded events.\n"
            "Full-trace timing assumes consecutive recordings of equal duration, "
            "with no gaps. Use it only when the full trace was recorded."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        duration_row = QHBoxLayout()
        duration_row.addWidget(QLabel("Full recording duration (s):"))
        self.recording_duration = QDoubleSpinBox()
        self.recording_duration.setDecimals(9)
        self.recording_duration.setRange(1e-9, 1e9)
        self.recording_duration.setValue(getattr(parent, "fulltracelength", 3.0))
        self.recording_duration.setToolTip("Applies to the two full-trace options; Jamie timestamps are already in seconds.")
        duration_row.addWidget(self.recording_duration)
        layout.addLayout(duration_row)
        self.auto_button = QPushButton("Auto-detect .dat in folder (full trace)")
        self.select_button = QPushButton("Select .dat file (full trace)")
        self.jamie_button = QPushButton("Load timestamps (Jamie)")
        for button, mode in (
            (self.auto_button, "auto"),
            (self.select_button, "select"),
            (self.jamie_button, "jamie"),
        ):
            button.clicked.connect(lambda checked=False, mode=mode: self.load(mode))
            layout.addWidget(button)

    def load(self, mode):
        parent = self.event_view
        if mode == "auto":
            path = parent.find_timestamp_statistics()
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "Open event statistics .dat file",
                getattr(parent, "datapath", ""), "dat files (*.dat)"
            )
        if path and parent.load_timestamp_statistics(
            path, direct=mode == "jamie", duration=self.recording_duration.value()
        ):
            self.accept()


class PreprocessingDialog(QDialog):
    """
    Dialog for preprocessing data with event limit detection options.
    Features:
    - Length-based event limit detection
    - Threshold-based event limit detection (similar to tab4)
    - Live preview of the first trace with event limit visualization
    - Navigation between traces
    - Apply preprocessing to all traces
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.current_trace_idx = 0

        # Check if preprocessing has already been done
        if self._check_preprocessing_already_done():
            # Show warning dialog and ask if user wants to proceed
            if not self._ask_reprocessing_confirmation():
                # User cancelled, close dialog
                self.reject()
                return

        # Load raw traces only after confirmation or first time
        if not hasattr(self.parent, "raw_traces_mem") or not self.parent.raw_traces_mem:
            dict_traces = self.parent.parent.load_raw_traces()
            # turn dict into list
            self.parent.raw_traces_mem = list(dict_traces.values())
        self.total_traces = (
            len(self.parent.raw_traces_mem)
            if hasattr(self.parent, "raw_traces_mem")
            else self.parent.numfiles
        )

        # Initialize parameters with defaults
        self.length_based_points = self.parent.numpoints_start_end
        self.threshold_start_x = getattr(
            self.parent, "threshold_start_x", int(self.parent.numpoints_start_end) + 10
        )
        if self.has_tab0_limits():
            self.threshold_start_x = int(self.parent.numpoints_start_end) + 10
        self.threshold_start_y = getattr(self.parent, "threshold_start_y", -0.005)
        self.threshold_start_xmin = getattr(self.parent, "threshold_start_xmin", None)
        self.threshold_stop_x = getattr(self.parent, "threshold_stop_x", 0)
        # if available use DNA level treshold
        if self.parent.xpeak_DNA is not None:
            self.threshold_stop_y = self.parent.xpeak_DNA * 0.85
        else:
            self.threshold_stop_y = -0.12
        self.threshold_stop_y = getattr(self.parent, "threshold_stop_y", self.threshold_stop_y)

        # Track which method was used last
        self.last_method_used = None
        self.algorithm_selected = False

        self.setWindowTitle("Refine event limits and create HDF5")
        self.setMinimumSize(800, 700)

        self.setup_ui()
        self.update_trace_display()

    def _check_preprocessing_already_done(self):
        """Check if preprocessing has already been done in the HDF5 file."""
        hf_path = self.parent.parent.hdf_filepath
        if not hf_path or not os.path.exists(hf_path):
            return False

        try:
            with tb.open_file(hf_path, mode="r") as f:
                if hasattr(f.root, "program_attributes"):
                    pa = f.root.program_attributes._v_attrs
                    return hasattr(pa, "processed") and pa.processed
        except Exception as e:
            print(f"Error checking preprocessing status: {e}")
        return False

    def _ask_reprocessing_confirmation(self):
        """Ask user if they want to re-process data that has already been preprocessed."""
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("Preprocessing Already Done")
        msg_box.setText(
            "This data has already been preprocessed.\n\n"
            "Re-processing may overwrite existing annotations and peak limits.\n"
            "It is recommended to start a new TraceTamer instance instead of re-processing.\n\n"
            "Do you still want to continue?"
        )
        msg_box.setIcon(QMessageBox.Icon.Warning)
        msg_box.setStandardButtons(
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        msg_box.setDefaultButton(QMessageBox.StandardButton.No)

        return msg_box.exec() == QMessageBox.StandardButton.Yes

    def warning(self, msg):
        """Display warning message."""
        print("Warning:", msg)
        QMessageBox.warning(self, "Warning", msg)

    def setup_ui(self):
        """Set up the user interface."""
        main_layout = QVBoxLayout(self)

        algorithm_row = QHBoxLayout()
        algorithm_row.addWidget(QLabel("Event limit detection:"))
        self.algorithm_combo = QComboBox()
        for label, method in BOUNDARY_METHODS:
            self.algorithm_combo.addItem(label, method)
        self.algorithm_combo.setCurrentIndex(1)
        algorithm_row.addWidget(self.algorithm_combo)
        main_layout.addLayout(algorithm_row)
        self.algorithm_stack = QStackedWidget()

        # First column - Length-based groupbox
        self.length_group = QGroupBox("Length-based event limit detection")
        length_layout = QVBoxLayout(self.length_group)

        # ADd text line
        length_explanation = QLabel(
            "RECOMMENDED FOR NOISY MEASUREMENTS. \n"
            "This method calculates start and stop points based on a fixed number of points from the start and end of the event."
        )
        length_layout.addWidget(length_explanation)

        length_row = QHBoxLayout()
        length_row.addWidget(QLabel("Number of points (start/end):"))
        self.length_points_input = QLineEdit(str(self.length_based_points))
        length_row.addWidget(self.length_points_input)
        length_layout.addLayout(length_row)

        length_explanation.setWordWrap(True)
        self.algorithm_stack.addWidget(self.length_group)

        # Second column - Threshold-based groupbox
        self.threshold_group = QGroupBox("Threshold-based event limit detection")
        threshold_main_layout = QVBoxLayout(self.threshold_group)

        # Explanation
        explanation_btn = QPushButton("Explanation")
        explanation_btn.clicked.connect(self.show_explanation)
        threshold_main_layout.addWidget(explanation_btn)

        # First row inside threshold group with colored groupboxes
        threshold_row1_layout = QHBoxLayout()

        # Start parameters groupbox (green border)
        start_group = QGroupBox("Start Parameters")
        start_group.setStyleSheet(
            "QGroupBox { border: 2px solid green; border-radius: 5px; margin-top: 1ex; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px 0 5px; }"
        )
        start_layout = QVBoxLayout(start_group)

        start_layout.addWidget(QLabel("Start from index X₀:"))
        self.threshold_start_x_input = QLineEdit(str(self.threshold_start_x))
        start_layout.addWidget(self.threshold_start_x_input)

        start_layout.addWidget(QLabel("Stop if value > Y₀:"))
        self.threshold_start_y_input = QLineEdit(str(self.threshold_start_y))
        start_layout.addWidget(self.threshold_start_y_input)

        start_layout.addWidget(QLabel("Minimum start value Xmin (override):"))
        self.threshold_start_xmin_input = QLineEdit(str(self.threshold_start_xmin))
        start_layout.addWidget(self.threshold_start_xmin_input)

        threshold_row1_layout.addWidget(start_group)

        # Stop parameters groupbox (red border)
        stop_group = QGroupBox("Stop Parameters")
        stop_group.setStyleSheet(
            "QGroupBox { border: 2px solid red; border-radius: 5px; margin-top: 1ex; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px 0 5px; }"
        )
        stop_layout = QVBoxLayout(stop_group)

        stop_layout.addWidget(QLabel("Start from index -X₁:"))
        self.threshold_stop_x_input = QLineEdit(str(self.threshold_stop_x))
        stop_layout.addWidget(self.threshold_stop_x_input)

        stop_layout.addWidget(QLabel("Stop if value < Y₁:"))
        self.threshold_stop_y_input = QLineEdit(str(self.threshold_stop_y))
        stop_layout.addWidget(self.threshold_stop_y_input)

        threshold_row1_layout.addWidget(stop_group)

        threshold_main_layout.addLayout(threshold_row1_layout)

        self.algorithm_stack.addWidget(self.threshold_group)
        noise_group = QGroupBox("Local baseline / noise")
        noise_layout = QGridLayout(noise_group)
        noise_note = QLabel("Walk outwards until consecutive samples settle within the local baseline noise band.")
        noise_note.setWordWrap(True)
        noise_layout.addWidget(noise_note, 0, 0, 1, 2)
        self.noise_fields = {}
        for row, (key, label, default) in enumerate([
            ("noise_seed_threshold", "Seed blockade depth (nA):", 0.1),
            ("noise_window", "Local baseline window (samples):", 250),
            ("noise_sigma", "Noise band (sigma):", 2.0),
            ("noise_settling", "Consecutive baseline samples:", 5),
        ], 1):
            noise_layout.addWidget(QLabel(label), row, 0)
            field = QLineEdit(str(getattr(self.parent, key, default)))
            self.noise_fields[key] = field
            noise_layout.addWidget(field, row, 1)
        self.algorithm_stack.addWidget(noise_group)
        simple_group = QGroupBox("Simple threshold")
        simple_layout = QVBoxLayout(simple_group)
        simple_note = QLabel("Walk backwards and forwards from the event until current crosses baseline minus the selected depth. No settling requirement.")
        simple_note.setWordWrap(True)
        simple_layout.addWidget(simple_note)
        simple_row = QHBoxLayout()
        simple_row.addWidget(QLabel("Depth below baseline (nA):"))
        self.simple_threshold_input = QLineEdit(str(abs(getattr(self.parent, "simple_threshold", -0.005))))
        simple_row.addWidget(self.simple_threshold_input)
        simple_layout.addLayout(simple_row)
        self.algorithm_stack.addWidget(simple_group)
        self.algorithm_stack.setCurrentIndex(1)
        self.algorithm_combo.currentIndexChanged.connect(self.on_algorithm_selected)
        self.algorithm_combo.activated.connect(self.on_algorithm_selected)
        main_layout.addWidget(self.algorithm_stack)
        self.trial_btn = QPushButton("Trial on current event && select algorithm")
        self.trial_btn.clicked.connect(self.trial_selected_algorithm)
        self.previous_limits_label = QLabel()
        main_layout.addWidget(self.previous_limits_label)

        # Trace visualization
        self.trace_plot = pg.PlotWidget(title="Event Preview")
        self.trace_plot.setBackground("w")
        self.trace_plot.getPlotItem().setLabel("left", "Current (nA)", color="k")
        self.trace_plot.getPlotItem().setLabel("bottom", "Data Points", color="k")
        self.trace_plot.getPlotItem().getAxis("left").setPen("k")
        self.trace_plot.getPlotItem().getAxis("bottom").setPen("k")
        self.trace_plot.getPlotItem().getAxis("left").setTextPen("k")
        self.trace_plot.getPlotItem().getAxis("bottom").setTextPen("k")
        self.trace_plot.getPlotItem().titleLabel.setAttr("color", "k")

        # Navigation controls
        nav_layout = QHBoxLayout()

        self.prev_trace_btn = QPushButton("Previous event (Q)")
        self.prev_trace_btn.clicked.connect(self.prev_trace)
        nav_layout.addWidget(self.prev_trace_btn)

        self.trace_info_label = QLabel(f"Event 1 of {self.total_traces}")
        nav_layout.addWidget(self.trace_info_label)

        self.next_trace_btn = QPushButton("Next event (E)")
        self.next_trace_btn.clicked.connect(self.next_trace)
        nav_layout.addWidget(self.next_trace_btn)

        main_layout.addLayout(nav_layout)
        main_layout.addWidget(self.trace_plot)
        main_layout.addWidget(self.trial_btn)

        process_layout = QHBoxLayout()
        self.timestamps_btn = QPushButton("Load/create event timestamps")
        self.timestamps_btn.clicked.connect(self.load_event_timestamps)
        process_layout.addWidget(self.timestamps_btn)
        self.timestamp_status = QLabel()
        self.update_timestamp_status()
        process_layout.addWidget(self.timestamp_status)
        self.apply_btn = QPushButton("Process events and Create HDF5")
        self.apply_btn.clicked.connect(self.apply_and_preprocess)
        self.apply_btn.setEnabled(self.has_tab0_limits())
        process_layout.addWidget(self.apply_btn)

        main_layout.addLayout(process_layout)

    def load_event_timestamps(self):
        self.parent.load_or_create_event_timestamps(self)
        self.update_timestamp_status()

    def update_timestamp_status(self):
        times = self.parent.timestamps
        self.timestamp_status.setText(
            "Timestamps optional" if times is None else f"{len(times)} timestamps ready"
        )

    def show_explanation(self):
        """Show explanation dialog for threshold-based method."""
        QMessageBox.information(
            self,
            "Threshold-based Explanation",
            "Start: From index X walk backward until value > Y.\n"
            "Optional: Enforce a minimum index (Xmin).\n"
            "Stop: From -X (from end) walk backward until value < Y.",
        )

    def update_trace_display(self):
        """Update the trace display with the current trace."""
        if self.current_trace_idx >= len(self.parent.raw_traces_mem):
            return

        self.trace_plot.clear()

        # Get current trace
        current_trace = self.parent.raw_traces_mem[self.current_trace_idx]
        x_data = np.arange(len(current_trace))

        # Plot the trace
        self.trace_plot.plot(x_data, current_trace, pen=pg.mkPen("b", width=1))

        # Update info label
        self.trace_info_label.setText(
            f"Event {self.current_trace_idx + 1} of {self.total_traces}"
        )
        bounds = self.previous_bounds()
        self.previous_limits_label.setText(
            f"Previous Tab 0 limits: start {bounds[0]}, stop {bounds[1]} (exclusive)." if bounds is not None else ""
        )
        if bounds is not None:
            for position, label, height in zip(
                bounds, ("Previous start", "Previous stop"), (0.9, 0.75)
            ):
                self.trace_plot.addItem(pg.InfiniteLine(
                    pos=position, angle=90,
                    pen=pg.mkPen("#888888", width=1, style=Qt.PenStyle.DashLine),
                    label=label, labelOpts={"color": "#666666", "position": height},
                ))

    def has_tab0_limits(self):
        bounds = getattr(self.parent, "tab0_event_bounds", None)
        return bounds is not None and len(bounds) == self.total_traces and self.total_traces > 0

    def previous_bounds(self):
        return self.parent.tab0_event_bounds[self.current_trace_idx] if self.has_tab0_limits() else None

    def on_algorithm_selected(self, index):
        self.algorithm_stack.setCurrentIndex(index)
        self.algorithm_selected = True
        self.last_method_used = self.algorithm_combo.currentData()
        self.apply_btn.setEnabled(True)

    def read_algorithm_settings(self):
        method = self.algorithm_combo.currentData()
        if method == "Duration length":
            settings = {"numpoints_start_end": int(self.length_points_input.text())}
        elif method == "Threshold":
            xmin = self.threshold_start_xmin_input.text().strip()
            settings = {
                "threshold_start_x": int(self.threshold_start_x_input.text()),
                "threshold_start_y": float(self.threshold_start_y_input.text()),
                "threshold_start_xmin": None if xmin.lower() in ("", "none") else int(xmin),
                "threshold_stop_x": int(self.threshold_stop_x_input.text()),
                "threshold_stop_y": float(self.threshold_stop_y_input.text()),
            }
        elif method == "Simple threshold":
            settings = {"simple_threshold": -abs(float(self.simple_threshold_input.text()))}
        else:
            settings = {key: (int(field.text()) if key in ("noise_window", "noise_settling")
                              else abs(float(field.text()))) for key, field in self.noise_fields.items()}
        for key, value in settings.items():
            if value is not None and (not np.isfinite(value)
                    or (key in ("numpoints_start_end", "threshold_start_x", "threshold_start_xmin", "threshold_stop_x") and value < 0)
                    or (key.startswith("noise_") and value <= 0)):
                raise ValueError(f"Invalid setting: {key}.")
        return method, settings

    def trial_selected_algorithm(self):
        try:
            method, settings = self.read_algorithm_settings()
            trace = self.parent.raw_traces_mem[self.current_trace_idx]
            start, stop = self.parent.calculate_event_bounds(
                trace, method, settings=settings, previous_bounds=self.previous_bounds()
            )
            if not self.parent._is_valid_event_bounds(start, stop, len(trace)):
                raise ValueError("This algorithm did not find valid event limits in the current event.")
            self.update_trace_display()
            self.add_start_stop_visualization(start, stop, method)
            if method == "Threshold":
                _, search_start = self.parent.calculate_threshold_start(trace, settings["threshold_start_x"], settings["threshold_start_y"], settings["threshold_start_xmin"])
                _, search_stop = self.parent.calculate_threshold_stop(trace, settings["threshold_stop_x"], settings["threshold_stop_y"])
                self.add_threshold_visualization(trace, start, stop, search_start, search_stop)
            self.preview_bounds = (start, stop)
            self.algorithm_selected = True
            self.last_method_used = method
            self.apply_btn.setEnabled(True)
        except (ValueError, IndexError) as exc:
            self.warning(str(exc))

    def add_start_stop_visualization(self, start_idx, stop_idx, method=""):
        """Add visualization for start and stop points."""
        # Get current trace to get y-values for the dots
        current_trace = self.parent.raw_traces_mem[self.current_trace_idx]

        # Add green dot for start
        start_y = (
            current_trace[start_idx]
            if start_idx < len(current_trace)
            else current_trace[-1]
        )
        start_scatter = pg.ScatterPlotItem(
            pos=[[start_idx, start_y]],
            size=10,
            brush=pg.mkBrush("g"),
            pen=pg.mkPen("g", width=2),
        )
        self.trace_plot.addItem(start_scatter)

        # Add green "Start" label on top of the dot
        start_text = pg.TextItem("Start", color="green", anchor=(0.5, 1))
        start_text.setPos(start_idx, start_y)
        self.trace_plot.addItem(start_text)

        # Add red dot for stop
        stop_y = (
            current_trace[stop_idx]
            if stop_idx < len(current_trace)
            else current_trace[-1]
        )
        stop_scatter = pg.ScatterPlotItem(
            pos=[[stop_idx, stop_y]],
            size=10,
            brush=pg.mkBrush("r"),
            pen=pg.mkPen("r", width=2),
        )
        self.trace_plot.addItem(stop_scatter)

        # Add red "Stop" label on top of the dot
        stop_text = pg.TextItem("Stop", color="red", anchor=(0.5, 1))
        stop_text.setPos(stop_idx, stop_y)
        self.trace_plot.addItem(stop_text)
        """
        start_line = pg.InfiniteLine(
            pos=start_idx,
            angle=90,
            pen=pg.mkPen("g", width=2, style=Qt.PenStyle.DashLine),
            label=f"Start ({method})",
            labelOpts={"position": 0.95, "color": "k", "fill": (255, 255, 255, 150)},
        )
        self.trace_plot.addItem(start_line)

        stop_line = pg.InfiniteLine(
            pos=stop_idx,
            angle=90,
            pen=pg.mkPen("r", width=2, style=Qt.PenStyle.DashLine),
            label=f"Stop ({method})",
            labelOpts={"position": 0.9, "color": "k", "fill": (255, 255, 255, 150)},
        )
        self.trace_plot.addItem(stop_line)
        """

    def add_threshold_visualization(
        self, trace, start_idx, stop_idx, search_start, search_stop
    ):
        """Add visualization for threshold-based calculation including search paths."""
        # Get parameters
        start_thresh_y = float(self.threshold_start_y_input.text())
        stop_thresh_y = float(self.threshold_stop_y_input.text())
        start_x = int(self.threshold_start_x_input.text())
        stop_x = int(self.threshold_stop_x_input.text())

        # Add crosses for X₀ and X₁ positions
        # X₀ cross (black, x symbol)
        if start_x < len(trace):
            x0_y = trace[start_x]
            x0_cross = pg.ScatterPlotItem(
                pos=[[start_x, x0_y]], size=5, symbol="x", pen=pg.mkPen("k", width=3)
            )
            self.trace_plot.addItem(x0_cross)

            # Add X₀ label slightly lower
            x0_text = pg.TextItem("X₀", color="black", anchor=(0.5, 0))
            x0_text.setPos(start_x, x0_y - 0.03)
            self.trace_plot.addItem(x0_text)

        # X₁ cross (black, x symbol) - this is at the starting position for stop calculation
        stop_start_idx = len(trace) - stop_x - 1  # Match the calculation algorithm
        if stop_start_idx >= 0 and stop_start_idx < len(trace):
            x1_y = trace[stop_start_idx]
            x1_cross = pg.ScatterPlotItem(
                pos=[[stop_start_idx, x1_y]],
                size=5,
                symbol="x",
                pen=pg.mkPen("k", width=3),
            )
            self.trace_plot.addItem(x1_cross)

            # Add X₁ label on top of the cross
            x1_text = pg.TextItem("-X₁", color="black", anchor=(0.5, 1))
            x1_text.setPos(stop_start_idx, x1_y + 0.02)
            self.trace_plot.addItem(x1_text)

        # Start threshold line (green, limited to 200 points inward from start)
        start_line_end = min(start_idx + 200, len(trace) - 1)
        start_thresh_x = np.arange(start_idx, start_line_end)
        start_thresh_line_y = np.full(len(start_thresh_x), start_thresh_y)
        self.trace_plot.plot(
            start_thresh_x,
            start_thresh_line_y,
            pen=pg.mkPen("g", width=2, style=Qt.PenStyle.DashLine),
            name="Start threshold",
        )

        # Add Y₀ threshold label at the right end of the line
        if len(start_thresh_x) > 0:
            y0_text = pg.TextItem("Y₀", color="green", anchor=(0, 0.5))
            y0_text.setPos(start_thresh_x[-1], start_thresh_y)
            self.trace_plot.addItem(y0_text)

        # Stop threshold line (red, starts from stop_idx and goes to the end)
        stop_thresh_x = np.arange(
            stop_idx, len(trace)
        )  # Start from actual stop position
        stop_thresh_line_y = np.full(len(stop_thresh_x), stop_thresh_y)
        self.trace_plot.plot(
            stop_thresh_x,
            stop_thresh_line_y,
            pen=pg.mkPen("r", width=2, style=Qt.PenStyle.DashLine),
            name="Stop threshold",
        )

        # Add Y₁ threshold label slightly to the right of the line end
        if len(stop_thresh_x) > 0:
            y1_text = pg.TextItem("Y₁", color="red", anchor=(0, 0.5))
            y1_text.setPos(
                stop_thresh_x[-1] + 20, stop_thresh_y
            )  # Move 20 points to the right
            self.trace_plot.addItem(y1_text)

            # Extend plot limits slightly to fit the Y₁ label
            current_range = self.trace_plot.getPlotItem().viewRange()
            x_range = current_range[0]
            extended_x_max = max(x_range[1], len(trace) + 50)
            self.trace_plot.setXRange(x_range[0], extended_x_max)

        # Color the walking paths
        if search_start is not None:
            start_path_x = np.arange(start_idx, search_start + 1)
            start_path_y = trace[start_idx : search_start + 1]
            self.trace_plot.plot(
                start_path_x,
                start_path_y,
                pen=pg.mkPen("g", width=3),
                name="Start walking path",
            )

        if search_stop is not None:
            stop_path_x = np.arange(stop_idx, search_stop + 1)
            stop_path_y = trace[stop_idx : search_stop + 1]
            self.trace_plot.plot(
                stop_path_x,
                stop_path_y,
                pen=pg.mkPen("r", width=3),
                name="Stop walking path",
            )

    def trial_length_based(self):
        """Trial length-based event limit detection on current trace."""
        self.algorithm_combo.setCurrentIndex(0)
        self.trial_selected_algorithm()

    def trial_threshold_based(self):
        """Trial threshold-based event limit detection on current trace."""
        self.algorithm_combo.setCurrentIndex(1)
        self.trial_selected_algorithm()

    def prev_trace(self):
        """Navigate to previous trace."""
        if self.current_trace_idx > 0:
            self.current_trace_idx -= 1
            self.update_trace_display()

    def next_trace(self):
        """Navigate to next trace."""
        if self.current_trace_idx < self.total_traces - 1:
            self.current_trace_idx += 1
            self.update_trace_display()

    def keyPressEvent(self, event):
        """Handle keyboard shortcuts."""
        if event.key() == Qt.Key.Key_Q:
            self.prev_trace()
        elif event.key() == Qt.Key.Key_E:
            self.next_trace()
        else:
            super().keyPressEvent(event)

    def apply_and_preprocess(self):
        """Apply event limit detection to all traces and run preprocessing."""
        if self.has_tab0_limits() and not self.algorithm_selected:
            reply = QMessageBox.question(
                self, "Use incoming Tab 0 limits?",
                "No refinement algorithm has been selected. The incoming Tab 0 event "
                "limits use a simple threshold and may not be the most accurate limits.\n\n"
                "Do you want to continue using these limits?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
            method, settings = "Tab0 limits", {}
        else:
            if not self.algorithm_selected:
                self.warning("Please trial or select an algorithm first before applying.")
                return
            try:
                method, settings = self.read_algorithm_settings()
            except ValueError as exc:
                self.warning(str(exc))
                return
        for key, value in settings.items():
            setattr(self.parent, key, value)
        self.parent.processing_method = method

        # Initialize metadata DataFrame
        self.parent.metadata_df = pd.DataFrame()

        # Keep one indicator open across limit detection and HDF5 creation.
        progress = QProgressDialog(
            "Pre-processing events...", "Cancel", 0, self.total_traces + 1, self
        )
        progress.setWindowTitle("Pre-processing Progress")
        progress.setModal(True)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumDuration(0)
        progress.show()
        QApplication.processEvents()
        try:
            if not self.parent.filter_cut_normalize_stretch(progress_dialog=progress):
                return
            self.parent.get_event_metadata()
            if not self.parent.write_data_to_hdf(progress_dialog=progress):
                return
        finally:
            progress.close()

        # Close dialog
        self.accept()

    def warning(self, msg):
        """Show warning message."""
        QMessageBox.warning(self, "Warning", msg)


class LoadAndHistPyQtGraph(QWidget):
    """
    PyQtGraph version of Tab 1 with interactive plots replacing matplotlib widgets.
    Features:
    - Interactive histograms using PyQtGraph
    - Click functionality for setting DNA level and event duration threshold
    - All original functionality maintained
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

        # In-memory data
        self.raw_traces_mem = []
        self.rawfilelengths = []
        self.numfiles = 0
        self.file_names = []
        self.trace_sources = None
        self.tab0_event_bounds = None
        self.tab0_event_timestamps = None
        self.timestamps = None
        self.detection_parameters = None
        self.data_loaded = False
        self.cat12_flag = False

        # Parameters
        self.threshold = 1000
        self.sample_rate_khz = 1000.0
        self._timestamp_rate_scale = 1.0
        self._tab0_export_factor = None
        self.nbins = 100
        self.numpoints_start_end = 250
        self.xpeak_DNA = None
        self.xpeak_I0 = 0

        # Processed data arrays
        self.filtered_mem = None
        self.stretch_mem = None

        # UI components
        self.setup_ui()
        self.connect_events()

        # Try to load existing data if available
        if self.parent.hdf_filepath and os.path.exists(self.parent.hdf_filepath):
            self.import_hdf_data()

        warnings.filterwarnings("ignore")

    def setup_ui(self):
        """Set up the user interface with PyQtGraph plots and Qt buttons."""
        main_layout = QVBoxLayout(self)

        # Controls section - Top row with main controls
        controls_group = QGroupBox("Main Controls")
        controls_layout = QHBoxLayout(controls_group)

        # Main controls in one row
        self.btn_load_data = QPushButton("Load events")
        self.btn_load_data.clicked.connect(self.open_load_events_dialog)
        controls_layout.addWidget(self.btn_load_data)

        self.btn_threshold = QPushButton(
            f"Event duration limit: {self.threshold}\n(click to change)"
        )
        self.btn_threshold.clicked.connect(self.open_threshold_dialog)
        controls_layout.addWidget(self.btn_threshold)

        self.btn_dna_level = QPushButton(
            f"DNA Level (I0): {self.xpeak_DNA}\n(click to change)"
        )
        self.btn_dna_level.clicked.connect(self.open_DNA_dialog)
        controls_layout.addWidget(self.btn_dna_level)

        self.btn_process = QPushButton("Refine event limits and create HDF5")
        self.btn_process.clicked.connect(self.on_process_data_clicked)
        controls_layout.addWidget(self.btn_process)

        main_layout.addWidget(controls_group)

        # Plots section
        plots_layout = QHBoxLayout()

        # Event duration histogram
        self.duration_plot = pg.PlotWidget(title="Event duration Histogram")
        self.duration_plot.setBackground("w")
        self.duration_plot.getPlotItem().setLabel("left", "Count", color="k")
        self.duration_plot.getPlotItem().setLabel(
            "bottom", "Event length (samples)", color="k"
        )
        self.duration_plot.getPlotItem().getAxis("left").setPen("k")
        self.duration_plot.getPlotItem().getAxis("bottom").setPen("k")
        self.duration_plot.getPlotItem().getAxis("left").setTextPen("k")
        self.duration_plot.getPlotItem().getAxis("bottom").setTextPen("k")
        self.duration_plot.getPlotItem().titleLabel.setAttr("color", "k")
        self.duration_plot.scene().sigMouseClicked.connect(
            self.on_duration_plot_clicked
        )
        plots_layout.addWidget(self.duration_plot)

        # All points histogram
        self.allpoints_plot = pg.PlotWidget(title="All Points Histogram")
        self.allpoints_plot.setBackground("w")
        self.allpoints_plot.getPlotItem().setLabel("left", "Count", color="k")
        self.allpoints_plot.getPlotItem().setLabel("bottom", "Current (nA)", color="k")
        self.allpoints_plot.getPlotItem().getAxis("left").setPen("k")
        self.allpoints_plot.getPlotItem().getAxis("bottom").setPen("k")
        self.allpoints_plot.getPlotItem().getAxis("left").setTextPen("k")
        self.allpoints_plot.getPlotItem().getAxis("bottom").setTextPen("k")
        self.allpoints_plot.getPlotItem().titleLabel.setAttr("color", "k")
        # self.allpoints_plot.getPlotItem().setLogMode(y=True)
        self.allpoints_plot.scene().sigMouseClicked.connect(
            self.on_allpoints_plot_clicked
        )
        plots_layout.addWidget(self.allpoints_plot)

        main_layout.addWidget(QWidget())  # Spacer
        main_layout.addLayout(plots_layout)

        # Additional controls section - Bottom row below graphs
        additional_controls_group = QGroupBox("Additional Tools")
        additional_controls_layout = QHBoxLayout(additional_controls_group)

        self.btn_denoise = QPushButton("Denoising")
        self.btn_denoise.clicked.connect(self.run_denoising)
        additional_controls_layout.addWidget(self.btn_denoise)
        self.btn_sample_rate = QPushButton()
        self.update_sample_rate_label()
        self.btn_sample_rate.clicked.connect(self.open_samplerate_dialog)
        additional_controls_layout.addWidget(self.btn_sample_rate)

        main_layout.addWidget(additional_controls_group)

        # Initialize empty plots
        self.init_plots()

    def init_plots(self):
        """Initialize empty plots with titles."""
        self.duration_plot.clear()
        self.allpoints_plot.clear()

        # Add default labels with black text
        self.duration_plot.getPlotItem().setTitle(
            "Event duration (including padding) Histogram ", color="k"
        )
        self.allpoints_plot.getPlotItem().setTitle("All Points Histogram", color="k")

    def connect_events(self):
        """Connect additional events if needed."""
        pass

    def on_load_data_clicked(self, tdms=True):
        loaded = (
            self.on_load_data_tdms_clicked()
            if tdms
            else self.on_load_data_hdf_clicked()
        )
        if not loaded:
            return

        self._finalize_loaded_data()

    def open_load_events_dialog(self):
        """Choose an event source before opening its file or folder picker."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Load events")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Choose the event source:"))
        choices = [
            ("TDMS events (select files)", self.on_load_data_tdms_files_clicked),
            ("TDMS events (folder)", self.on_load_data_clicked),
            ("NumPy events (NPZ/NPY)", self.on_load_data_numpy_clicked),
            ("Custom HDF5 events (current_data)",
             lambda: self.on_load_data_clicked(tdms=False)),
        ]
        selected = []
        for label, loader in choices:
            button = QPushButton(label)
            button.clicked.connect(
                lambda checked=False, load=loader: (selected.append(load), dialog.accept())
            )
            layout.addWidget(button)
        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(dialog.reject)
        layout.addWidget(cancel_button)
        if dialog.exec() == QDialog.DialogCode.Accepted and selected:
            selected[0]()

    def on_load_data_tdms_files_clicked(self):
        """Load only the individually selected TDMS event files."""
        filenames, _ = QFileDialog.getOpenFileNames(
            self, "Select TDMS events", "", "TDMS files (*.tdms)"
        )
        if filenames and self._load_tdms_events(filenames):
            self._finalize_loaded_data()

    def on_load_data_numpy_clicked(self):
        """Load NPZ entries or entries along an NPY array's outer dimension."""
        numpy_file, _ = QFileDialog.getOpenFileName(
            self, "Open NumPy File", "", "NumPy Files (*.npz *.npy)"
        )
        if not numpy_file:
            return

        try:
            loaded = np.load(numpy_file, allow_pickle=True)
            if isinstance(loaded, np.lib.npyio.NpzFile):
                with loaded as archive:
                    if not archive.files:
                        self.warning("The selected NPZ file contains no events.")
                        return
                    traces = [archive[name] for name in archive.files]
            else:
                if loaded.ndim == 0 or len(loaded) == 0:
                    self.warning("The selected NPY file contains no events.")
                    return
                traces = [np.asarray(trace) for trace in loaded]

            # Ragged NPY collections are commonly stored as object arrays.
            traces = [
                trace.astype(float) if trace.dtype == object else trace
                for trace in traces
            ]
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            self.warning(f"Error loading NumPy file: {exc}")
            return

        folder = os.path.dirname(numpy_file)
        self.datapath = folder
        self.parent.datapath = folder
        self.file_names = [numpy_file] * len(traces)
        self.trace_sources = None
        self.raw_traces_mem = traces
        self.tab0_event_bounds = None
        self.detection_parameters = None
        self.rawfilelengths = [len(trace) if trace.ndim else 0 for trace in traces]
        self.numfiles = len(traces)
        self._finalize_loaded_data()

    def _finalize_loaded_data(self):
        """Keep the NumPy and existing loader entry point compatible."""
        self.on_traces_loaded()

    def on_traces_loaded(self, tab0_event_timestamps=None, tab0_sample_factor=None):
        """Validate traces from any loader, including the event extractor."""

        self.timestamps = None
        self.tab0_event_timestamps = None
        self._timestamp_rate_scale = 1.0
        self._tab0_export_factor = tab0_sample_factor
        self.update_sample_rate_label()
        self.btn_sample_rate.setEnabled(True)
        self._loaded_event_count = len(self.raw_traces_mem)

        valid_pairs = [
            (index, arr, length)
            for index, (arr, length) in enumerate(
                zip(self.raw_traces_mem, self.rawfilelengths)
            )
            if (
                isinstance(arr, np.ndarray)
                and arr.ndim == 1
                and length is not None
                and not np.isnan(length)
                and length > 0
            )
        ]
        if not valid_pairs:
            self.raw_traces_mem = []
            self.rawfilelengths = []
            self.numfiles = 0
            self.trace_sources = None
            self.tab0_event_bounds = None
            self.detection_parameters = None
            self.data_loaded = False
            self.warning("No valid one-dimensional events were loaded.")
            return

        sources = self.trace_sources
        bounds = self.tab0_event_bounds
        self._loaded_event_indices = [index for index, _, _ in valid_pairs]
        if tab0_event_timestamps is not None:
            self.tab0_event_timestamps = [
                tab0_event_timestamps[index] for index, _, _ in valid_pairs
            ]
        if bounds is not None:
            self.tab0_event_bounds = ([tuple(bounds[index]) for index, _, _ in valid_pairs]
                                     if len(bounds) == len(self.raw_traces_mem) else None)
        if sources is not None:
            if len(sources) == len(self.raw_traces_mem):
                self.trace_sources = [sources[index] for index, _, _ in valid_pairs]
            else:
                self.trace_sources = None
        self.raw_traces_mem = [arr for _, arr, _ in valid_pairs]
        self.rawfilelengths = [length for _, _, length in valid_pairs]
        self.numfiles = len(self.raw_traces_mem)

        self.data_loaded = True
        print(f"Successfully loaded {len(self.raw_traces_mem)} events.")

        # Set automatic threshold to 3x median of trace lengths
        if self.rawfilelengths:
            median_length = np.median(self.rawfilelengths)
            self.threshold = int(2 * median_length)
            self.btn_threshold.setText(
                f"Event duration limit: {self.threshold}\n(click to change)"
            )
            print(f"Automatic threshold set to 2x median: {self.threshold}")

        # Create histograms
        self.plot_duration_histogram()
        self.plot_allpoints_histogram()

    def on_load_data_tdms_clicked(self):
        """Load all .tdms event files in a folder."""
        folder = QFileDialog.getExistingDirectory(self, "Open TDMS event folder")
        if not folder:
            return False
        return self._load_tdms_events(sorted(glob.glob(os.path.join(folder, "*.tdms"))))

    def _load_tdms_events(self, tdms_files):
        """Share TDMS reading and correction between file and folder selection."""

        # Filter out unwanted files
        filtered_files = [
            f
            for f in tdms_files
            if "Timed events.tdms" not in f and "Multicolumn.tdms" not in f
        ]

        if not filtered_files:
            self.warning("No TDMS event files found in the selection.")
            return False

        self.datapath = os.path.dirname(os.path.abspath(filtered_files[0]))
        self.parent.datapath = self.datapath

        self.file_names = filtered_files
        self.numfiles = len(filtered_files)
        self.trace_sources = None

        # Initialize data containers without repeated list growth.
        self.tab0_event_bounds = None
        self.detection_parameters = None
        self.raw_traces_mem = [None] * self.numfiles
        self.rawfilelengths = [0] * self.numfiles

        # Progress tracking
        print(f"Loading {self.numfiles} files...")

        # Create PyQt progress dialog
        progress_dialog = QProgressDialog(
            "Loading TDMS files...", "Cancel", 0, self.numfiles, self
        )
        progress_dialog.setWindowTitle("Loading Progress")
        progress_dialog.setModal(True)
        progress_dialog.show()

        # Load TDMS files
        cancelled = False
        for nf, fp in enumerate(filtered_files):
            try:
                td = TdmsFile.read(fp)
                for group in td.groups():
                    for channel in group.channels():
                        arr = channel[:]
                        median = np.median(arr[:50])
                        if median > -0.05:
                            arr -= median
                        self.raw_traces_mem[nf] = arr
                        self.rawfilelengths[nf] = len(arr)
                        break
                    break
            except Exception as e:
                print(f"Error loading {fp}: {e}")
                continue

            # Update progress dialog
            progress_dialog.setValue(nf + 1)
            progress_dialog.setLabelText(
                f"Loading file {nf + 1}/{self.numfiles}: {os.path.basename(fp)}"
            )
            QApplication.processEvents()  # Keep UI responsive

            # Check if user cancelled
            if progress_dialog.wasCanceled():
                print("Loading cancelled by user")
                cancelled = True
                break

            if (nf + 1) % 100 == 0 or (nf + 1) == self.numfiles:
                print(f"Loaded {nf + 1}/{self.numfiles} files")

        # Close progress dialog
        progress_dialog.close()
        if cancelled:
            self.raw_traces_mem = []
            self.rawfilelengths = []
            self.numfiles = 0
            return False
        return True

    def on_load_data_hdf_clicked(self):
        """Load data from Max custom HDF5 file format and create histograms."""
        hdf_file, _ = QFileDialog.getOpenFileName(
            None, "Open HDF5 File", "", "HDF5 Files (*.h5 *.hdf5)"
        )
        if not hdf_file:
            return False
        folder = os.path.dirname(hdf_file)
        self.datapath = folder
        self.parent.datapath = folder
        # load the inidvidual traces which are stored in  current_data group
        try:
            with tb.open_file(hdf_file, mode="r") as f:
                if hasattr(f.root, "current_data"):  #
                    trace_names = []
                    trace_ids = []
                    for node in f.root.current_data._f_list_nodes():
                        match = re.search(r"_(\d+)$", node._v_name)
                        if match and getattr(node, "ndim", None) == 1:
                            trace_names.append(node._v_name)
                            trace_ids.append(int(match.group(1)))
                    # sort the trace names based on the extracted IDs
                    trace_names = [
                        name for _, name in sorted(zip(trace_ids, trace_names))
                    ]
                    self.raw_traces_mem = [
                        f.root.current_data._f_get_child(name)[:]
                        for name in trace_names
                    ]
                    self.rawfilelengths = [len(arr) for arr in self.raw_traces_mem]
                    self.numfiles = len(self.raw_traces_mem)
                    self.file_names = [hdf_file] * self.numfiles
                    self.trace_sources = [
                        f"{hdf_file}:{name}" for name in trace_names
                    ]
                    self.tab0_event_bounds = None
                    self.detection_parameters = None
                    print(f"Successfully loaded {self.numfiles} traces from HDF5.")
                else:
                    self.warning("No 'current_data' group found in the HDF5 file.")
                    return False
        except Exception as e:
            self.warning(f"Error loading HDF5 file: {e}")
            return False
        return bool(self.raw_traces_mem)

    def plot_duration_histogram(self):
        """Plot the event duration histogram."""
        if not hasattr(self, "rawfilelengths") or len(self.rawfilelengths) == 0:
            print("No file length data available for histogram.")
            return

        self.duration_plot.clear()

        # Logarithmic binning
        bins = np.logspace(
            np.log10(0.5 * min(self.rawfilelengths)),
            np.log10(max(self.rawfilelengths)),
            50,
        )

        hist, bin_edges = np.histogram(self.rawfilelengths, bins=bins)

        # Create bar plot
        x = (bin_edges[:-1] + bin_edges[1:]) / 2  # bin centers
        width = bin_edges[1:] - bin_edges[:-1]  # bin widths

        # Use BarGraphItem for better performance
        bg = pg.BarGraphItem(x=x, height=hist, width=width, brush="lightblue")
        self.duration_plot.addItem(bg)

        # Add threshold line
        self.threshold_line = pg.InfiniteLine(
            pos=self.threshold,
            angle=90,
            pen=pg.mkPen("r", width=2, style=Qt.PenStyle.DashLine),
            label="Event duration limit \n (for filtering out long events)",
            labelOpts={"position": 0.9, "color": "k", "fill": (255, 255, 255, 150)},
        )
        self.duration_plot.addItem(self.threshold_line)

        # Set axis range
        self.duration_plot.setXRange(
            0.5 * min(self.rawfilelengths), 1.5 * self.threshold
        )
        self.duration_plot.getPlotItem().setTitle(
            "Event duration Histogram (including padding)"
        )
        # save histogram data to hdf5 file for faster replotting if hdf5 file is written already
        if hasattr(self.parent, "hdf_filepath") and self.parent.hdf_filepath:
            self.write_duration_data_to_hdf()

    def plot_allpoints_histogram(self, use_existing_data=False):
        """Plot the all points histogram."""
        if (
            use_existing_data
            and hasattr(self, "hist_filtered")
            and hasattr(self, "x_centers")
            and hasattr(self, "bin_width")
        ):
            # Use existing data
            hist_filtered = self.hist_filtered
            x_centers = self.x_centers
            bin_width = np.float64(self.bin_width)
        else:
            if not hasattr(self, "raw_traces_mem") or len(self.raw_traces_mem) == 0:
                # raise warning if no data is loaded
                self.warning("No data loaded. Please load TDMS files first.")
                return
            self.allpoints_plot.clear()
            # Concatenate all data points
            allpoints = np.concatenate(self.raw_traces_mem)

            # Create histogram
            bins = np.linspace(-1, 0.1, 100)
            hist, bin_edges = np.histogram(allpoints, bins=bins)

            # Find DNA peak automatically (maximum bin value for data < -0.08)
            if not hasattr(self, "dna_line") or self.xpeak_DNA is None:
                # Find bins that correspond to values < -0.08
                bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                mask_dna_region = bin_centers < -0.08

                if np.any(mask_dna_region):
                    # Find the bin with maximum count in the DNA region
                    hist_dna_region = hist[mask_dna_region]
                    bin_centers_dna = bin_centers[mask_dna_region]

                    if len(hist_dna_region) > 0 and np.max(hist_dna_region) > 0:
                        max_idx = np.argmax(hist_dna_region)
                        self.xpeak_DNA = bin_centers_dna[max_idx]

                        # Update button text
                        self.btn_dna_level.setText(
                            f"DNA Level (I0): {self.xpeak_DNA:.4f}\n(click to change)"
                        )
                        print(f"Automatic DNA level set to: {self.xpeak_DNA:.4f}")

            # Filter out zero values for log scale
            nonzero_mask = hist > 0
            x_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            bin_width = np.float64(bin_edges[1] - bin_edges[0])  # Uniform bin width

            # Handle log scale properly - replace zeros with small values
            hist_filtered = hist.copy().astype(float)
            if np.any(nonzero_mask):
                min_nonzero = np.min(hist[nonzero_mask])
                hist_filtered[hist == 0] = (
                    min_nonzero / 100
                )  # Much smaller than minimum
            else:
                hist_filtered[hist == 0] = 0.1

            self.hist_filtered = hist_filtered  # Store for potential future use
            self.x_centers = x_centers  # Store for potential future use
            self.bin_width = bin_width  # Store for potential future use
            # check if hdf5 file is written already, if not skip
            if hasattr(self.parent, "hdf_filepath") and self.parent.hdf_filepath:
                self.write_histogram_data_to_hdf(
                    overwrite=True
                )  # Save to HDF5 for faster replotting

        bg = pg.BarGraphItem(
            x=x_centers,
            height=hist_filtered,
            width=bin_width
            * 0.95,  # Slightly smaller than bin width for better visualization
            brush="lightgreen",
        )
        self.allpoints_plot.addItem(bg)
        print("finished plotting all points histogram")
        # Set axis properties and title
        self.allpoints_plot.getPlotItem().setTitle("All Points Histogram", color="k")
        # Set log scale using the ViewBox method
        # self.allpoints_plot.getViewBox().setLogMode(y=True)

        # Set proper y-axis range for log scale
        maxval = np.max(hist_filtered[hist_filtered > 0])
        minval = np.min(hist_filtered[hist_filtered > 0])

        # if maxval > minval and maxval > 0:
        #    # Set range with some padding for better visualization
        #    self.allpoints_plot.setYRange(np.log10(minval * 0.1), np.log10(maxval * 10))

        # Set x-axis range
        self.allpoints_plot.setXRange(-0.5, 0.1)

        # save x_centers, hist_filtered, and bin_width for faster replotting into hdf5 file
        # create histogram_data in program attributes if it doesn't exist

        # Add DNA level line if automatically detected
        if self.xpeak_DNA is not None and not hasattr(self, "dna_line_added"):
            self.detect_dna_peak(self.xpeak_DNA)
            self.dna_line_added = True

    def on_duration_plot_clicked(self, event):
        """Handle clicks on the duration histogram to set threshold."""
        if event.double():
            return

        pos = event.scenePos()
        mouse_point = self.duration_plot.getPlotItem().vb.mapSceneToView(pos)
        x_click = mouse_point.x()

        if x_click > 0:
            self.threshold = int(x_click)
            print(f"Event duration limit set from click: {self.threshold}")

            # Update button text
            self.btn_threshold.setText(
                f"Event duration limit: {self.threshold}\n(click to change)"
            )

            # Update threshold line
            if hasattr(self, "threshold_line"):
                self.threshold_line.setValue(self.threshold)

    def on_allpoints_plot_clicked(self, event):
        """Handle clicks on the all points histogram to set DNA level."""
        if event.double():
            return

        pos = event.scenePos()
        mouse_point = self.allpoints_plot.getPlotItem().vb.mapSceneToView(pos)
        x_click = mouse_point.x()

        self.detect_dna_peak(x_click)

        # Update button text
        self.btn_dna_level.setText(
            f"DNA Level (I0): {self.xpeak_DNA:.4f}\n(click to change)"
        )

    def detect_dna_peak(self, xval):
        """Set DNA peak to clicked value and add visual indicator."""
        self.xpeak_DNA = xval
        self.persist_dna_level()
        self.dna_line_added = True  # Mark that DNA line has been added

        # Remove existing DNA and I0 lines
        items_to_remove = []
        for item in self.allpoints_plot.getPlotItem().items:
            if isinstance(item, pg.InfiniteLine):
                items_to_remove.append(item)

        for item in items_to_remove:
            self.allpoints_plot.removeItem(item)

        # Add DNA peak line
        self.dna_line = pg.InfiniteLine(
            pos=self.xpeak_DNA,
            angle=90,
            pen=pg.mkPen("r", width=2, style=Qt.PenStyle.DashLine),
            label="DNA peak",
            labelOpts={"position": 0.9, "color": "k", "fill": (255, 255, 255, 150)},
        )
        self.allpoints_plot.addItem(self.dna_line)

        # Add I0 peak line
        self.i0_line = pg.InfiniteLine(
            pos=self.xpeak_I0,
            angle=90,
            pen=pg.mkPen("g", width=2, style=Qt.PenStyle.DashLine),
            label="baseline \n current",
            labelOpts={
                "position": 0.9,
                "anchor": (0, 0.5),
                "color": "k",
                "fill": (255, 255, 255, 150),
            },
        )
        self.allpoints_plot.addItem(self.i0_line)

        print(f"DNA level set to: {self.xpeak_DNA:.4f}")

    def open_threshold_dialog(self):
        """Open dialog to manually set threshold."""
        val, ok = QInputDialog.getInt(
            None, "Set Threshold", "Enter new threshold:", self.threshold
        )
        if ok:
            self.threshold = val
            self.btn_threshold.setText(
                f"Event duration limit: {self.threshold}\n(click to change)"
            )

            # Update threshold line if it exists
            if hasattr(self, "threshold_line"):
                self.threshold_line.setValue(self.threshold)

    def open_DNA_dialog(self):
        """Open dialog to manually set DNA level."""
        if self.xpeak_DNA is None:
            self.xpeak_DNA = 0.0

        val, ok = QInputDialog.getDouble(
            None, "Set DNA level", "Enter new DNA level", self.xpeak_DNA, decimals=4
        )
        if ok:
            self.xpeak_DNA = val
            self.persist_dna_level()
            self.btn_dna_level.setText(
                f"DNA Level (I0): {self.xpeak_DNA:.4f}\n(click to change)"
            )

            # Update visual indicator
            if hasattr(self, "dna_line"):
                self.dna_line.setValue(self.xpeak_DNA)
            else:
                self.detect_dna_peak(self.xpeak_DNA)

    def persist_dna_level(self, raise_on_error=False):
        """
        Preserve the originally saved DNA level and write the current DNA level.

        Existing files with only ``xpeak_DNA`` are migrated on first use:
        that value becomes ``initial_xpeak_DNA`` before ``xpeak_DNA`` is updated.
        """
        if getattr(self, "_importing_hdf", False):
            return
        hf_path = getattr(self.parent, "hdf_filepath", None)
        if not hf_path or not os.path.exists(hf_path) or self.xpeak_DNA is None:
            return

        try:
            context = nullcontext(hf_path) if raise_on_error else staged_hdf_save(hf_path, source=hf_path)
            with context as working_path, tb.open_file(working_path, mode="a") as f:
                if not hasattr(f.root, "program_attributes"):
                    prog_grp = f.create_group(
                        "/", "program_attributes", "Program Metadata"
                    )
                else:
                    prog_grp = f.root.program_attributes

                attributes = prog_grp._v_attrs
                if not hasattr(attributes, "initial_xpeak_DNA"):
                    if hasattr(attributes, "xpeak_DNA"):
                        attributes.initial_xpeak_DNA = attributes.xpeak_DNA
                    else:
                        attributes.initial_xpeak_DNA = self.xpeak_DNA
                attributes.xpeak_DNA = self.xpeak_DNA
        except Exception as exc:
            if raise_on_error:
                raise
            self.warning(f"Failed to save the DNA level: {exc}")
            return False
        return True

    def open_num_points_dialog(self):
        """Open dialog to manually set number of points for start/end."""
        val, ok = QInputDialog.getInt(
            None,
            "Set Number of Points",
            "Enter new number of points (start/end):",
            self.numpoints_start_end,
            min=1,
        )
        if ok:
            self.numpoints_start_end = val
            self.btn_num_points.setText(
                f"Number of Points (start/end): {self.numpoints_start_end}\n (click to change)"
            )

    def update_sample_rate_label(self):
        self.btn_sample_rate.setText(
            f"Rate (kHz): {self.sample_rate_khz:g}\n(click to change)"
        )

    def set_sample_rate(self, value, sync_tab0=True):
        """Apply one rate and its time multiplier to the complete dataset."""
        value = float(value)
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Sample rate must be finite and positive.")
        multiplier = self.sample_rate_khz / value
        self.sample_rate_khz = value
        self._timestamp_rate_scale *= multiplier
        if self.timestamps is not None:
            self.timestamps = np.asarray(self.timestamps, dtype=float) * multiplier
        if self.tab0_event_timestamps is not None:
            self.tab0_event_timestamps = [
                None if time is None else time * multiplier
                for time in self.tab0_event_timestamps
            ]
        metadata = getattr(self, "metadata_df", None)
        if metadata is not None:
            for column in ("Event duration (us)", "Event charge deficit (fC)", "Timestamps"):
                if column in metadata:
                    metadata[column] = metadata[column] * multiplier
        self.update_sample_rate_label()
        if sync_tab0 and self._tab0_export_factor is not None:
            tab0 = getattr(self.parent, "plot0", None)
            if tab0 is not None:
                tab0.set_tdms_time_increment(
                    1.0 / (value * 1000.0 * self._tab0_export_factor), sync_tab1=False
                )

    def open_samplerate_dialog(self):
        """Open dialog to manually set sample rate."""
        val, ok = QInputDialog.getDouble(
            self,
            "Set Sample Rate",
            "Enter new sample rate (kHz):",
            self.sample_rate_khz,
            0.000001, 1e9, 6,
        )
        if ok:
            self.set_sample_rate(val)

    def on_process_data_clicked(self):
        """Open preprocessing dialog instead of directly processing data."""
        if not self.data_loaded:
            self.warning("No data loaded yet.")
            return

        # Open the preprocessing dialog
        self.preprocessing_dialog = PreprocessingDialog(self)
        self.preprocessing_dialog.exec()

    def filter_cut_normalize_stretch(self, offsetlength=250, progress_dialog=None):
        """Build stretched traces and metadata in one pass."""
        N = self.numfiles
        th = self.threshold
        self.stretch_mem = np.full((N, th), np.nan, dtype=np.float32)

        columns = [
            "category",
            "Event duration (us)",
            "Mean event current (nA)",
            "Peak current value (nA)",
            "Event charge deficit (fC)",
            "fulllength",
            "start",
            "stop",
            "cut_start",
        ]
        self.metadata_df = pd.DataFrame(
            data=np.nan, index=range(self.numfiles), columns=columns
        )
        sources = self.trace_sources
        if sources is not None and len(sources) == self.numfiles:
            self.metadata_df["source"] = list(sources)
        if self.timestamps is not None:
            self.metadata_df["Timestamps"] = self.timestamps

        eventlength = getattr(self, "processing_method", "Duration length")
        self.processing_method = eventlength
        self.filtered_mem = np.full((N, th), np.nan, dtype=np.float32)

        print(f"Processing {self.numfiles} events...")
        owns_progress = progress_dialog is None
        if owns_progress:
            progress_dialog = QProgressDialog(
                "Pre-processing events...", "Cancel", 0, self.numfiles, self
            )
            progress_dialog.setWindowTitle("Pre-processing Progress")
            progress_dialog.setModal(True)
            progress_dialog.show()

        for i, arr in enumerate(self.raw_traces_mem):
            if len(arr) < th:
                self.filtered_mem[i, : len(arr)] = arr
                self.filtered_mem[i, len(arr) :] = np.zeros(th - len(arr))
                previous = self.tab0_event_bounds[i] if self.tab0_event_bounds is not None else None
                start_idx, stop_idx = self.calculate_event_bounds(arr, eventlength, previous_bounds=previous)
                if self._is_valid_event_bounds(start_idx, stop_idx, len(arr)):
                    self._store_processed_event(i, arr, start_idx, stop_idx)
                else:
                    self.metadata_df.loc[i, "category"] = 12
                    self._mark_processing_problem(i)
            else:
                self.metadata_df.loc[i, "category"] = 11
                self._mark_filtered_event(i)

            progress_dialog.setValue(i + 1)
            progress_dialog.setLabelText(f"Processing event {i + 1}/{self.numfiles}")
            QApplication.processEvents()

            if progress_dialog.wasCanceled():
                print("Pre-processing cancelled by user")
                if owns_progress:
                    progress_dialog.close()
                return False

            if (i + 1) % 100 == 0 or (i + 1) == self.numfiles:
                print(f"Processed {i + 1}/{self.numfiles} events")

        if owns_progress:
            progress_dialog.close()
        print("Pre-processing completed!")
        return True

    def calculate_threshold_start(self, trace, x_start, y_thresh, x_min):
        """Calculate start index, returning None when the cutoff is never crossed."""
        # START: walk backward from the requested index until the cutoff is crossed.
        if not len(trace):
            return None, 0
        search_start = min(max(x_start, 0), len(trace) - 1)
        for i in range(search_start, -1, -1):
            if trace[i] > y_thresh:
                return max(i, x_min) if x_min is not None else i, search_start
        return None, search_start

    def calculate_threshold_stop(self, trace, x_stop, y_thresh):
        """Calculate stop index, returning None when the cutoff is never crossed."""
        # STOP: walk backward from the requested position until the cutoff is crossed.
        if not len(trace):
            return None, 0
        search_start = max(len(trace) - x_stop - 1, 0)
        for i in range(search_start, -1, -1):
            if trace[i] < y_thresh:
                return i, search_start
        return None, search_start

    def _threshold_fallback_bounds(self, trace_len, previous_bounds, start_idx, x_start):
        """Prefer incoming bounds; otherwise fit a ten-sample interval in the trace."""
        if previous_bounds is not None and self._is_valid_event_bounds(*previous_bounds, trace_len):
            return tuple(previous_bounds)
        width = min(10, trace_len)
        anchor = start_idx if start_idx is not None else x_start
        start = min(max(anchor, 0), trace_len - width)
        return start, start + width

    def calculate_event_bounds(self, trace, eventlength=None, settings=None, previous_bounds=None):
        """Return the selected start/stop indices for a trace."""
        method = eventlength or getattr(self, "processing_method", "Duration length")
        settings = settings or {}
        def setting(key, default):
            return settings.get(key, getattr(self, key, default))

        if method == "Tab0 limits":
            return tuple(previous_bounds) if previous_bounds is not None else (0, 0)

        if method in ("Simple threshold", "Local baseline noise"):
            if not len(trace):
                return 0, 0
            window = int(setting("noise_window", 250)) if method == "Local baseline noise" else int(setting("numpoints_start_end", 250))
            baseline_samples = previous_bounds[0] if previous_bounds is not None else min(window, max(1, len(trace) // 4))
            level = float(np.median(trace[:max(1, baseline_samples)]))
            depth = (abs(setting("simple_threshold", -0.005)) if method == "Simple threshold"
                     else abs(setting("noise_seed_threshold", 0.1)))
            low, high = previous_bounds if previous_bounds is not None else (0, len(trace))
            candidates = np.flatnonzero(trace[low:high] < level - depth)
            if not len(candidates):
                return 0, 0
            start, end = int(candidates[0] + low), int(candidates[-1] + low)
            if method == "Simple threshold":
                start = walk_edge_to_threshold(trace, start, -1, -depth, level)
                end = walk_edge_to_threshold(trace, end, 1, -depth, level)
            else:
                sigma = float(setting("noise_sigma", 2.0))
                tolerance = int(setting("noise_settling", 5))
                start = refine_edge_to_baseline(trace, start, -1, window, tolerance, sigma)
                end = refine_edge_to_baseline(trace, end, 1, window, tolerance, sigma)
            return start, end + 1  # Tab 1 stores half-open limits.

        if method == "Threshold":
            x_start = setting("threshold_start_x", int(setting("numpoints_start_end", 250)) + 10)
            y_thresh_start = setting("threshold_start_y", -0.005)
            x_min = setting("threshold_start_xmin", None)
            x_stop = setting("threshold_stop_x", 0)
            y_thresh_stop = setting("threshold_stop_y", -0.12)
            start_idx, _ = self.calculate_threshold_start(
                trace, x_start, y_thresh_start, x_min
            )
            stop_idx, _ = self.calculate_threshold_stop(trace, x_stop, y_thresh_stop)
            if not self._is_valid_event_bounds(start_idx, stop_idx, len(trace)):
                return self._threshold_fallback_bounds(
                    len(trace), previous_bounds, start_idx, x_start
                )
            return start_idx, stop_idx

        if method == "Duration length":
            points = int(setting("numpoints_start_end", 250))
            return points, len(trace) - points

        if method == "DNA level":
            start_idx, stop_idx, *_ = self.find_cutoff_pos(trace)
            return start_idx, stop_idx

        if method == "convolution":
            start_idx, stop_idx = misc.find_local_extrema_indices(trace)
            return start_idx, stop_idx

        points = int(getattr(self, "numpoints_start_end", 250))
        return points, len(trace) - points

    def _is_valid_event_bounds(self, start_idx, stop_idx, trace_len):
        return (
            start_idx is not None
            and stop_idx is not None
            and 0 <= start_idx < stop_idx <= trace_len
        )

    def _store_processed_event(self, row_idx, trace, start_idx, stop_idx):
        event_trace = trace[start_idx:stop_idx]
        stretched = np.interp(
            np.linspace(0, 1, self.threshold),
            np.linspace(0, 1, len(trace)),
            trace,
        ).astype(np.float32)
        # fill the filtered memory arrays with zero at the end to
        # ensure t-SNE works
        self.stretch_mem[row_idx] = stretched
        self.metadata_df.loc[row_idx, "category"] = 0
        self.metadata_df.loc[row_idx, "start"] = start_idx
        self.metadata_df.loc[row_idx, "cut_start"] = start_idx
        self.metadata_df.loc[row_idx, "stop"] = stop_idx
        self.metadata_df.loc[row_idx, "fulllength"] = len(trace)
        n_samples = stop_idx - start_idx
        self.metadata_df.loc[row_idx, "Event duration (us)"] = misc.samples_to_us(
            n_samples, self.sample_rate_khz
        )
        self.metadata_df.loc[row_idx, "Mean event current (nA)"] = float(
            event_trace.mean()
        )
        self.metadata_df.loc[row_idx, "Peak current value (nA)"] = float(
            event_trace.min()
        )
        self.metadata_df.loc[row_idx, "Event charge deficit (fC)"] = float(
            misc.charge_deficit_fC(event_trace.mean(), n_samples, self.sample_rate_khz)
        )

    def _mark_filtered_event(self, row_idx):
        self.filtered_mem[row_idx] = np.nan
        self.stretch_mem[row_idx] = np.nan

    def _mark_processing_problem(self, row_idx):
        self.filtered_mem[row_idx] = np.nan
        self.stretch_mem[row_idx] = np.nan
        self.cat12_flag = True

    def find_cutoff_pos(self, trace, cutoff_perc=0.75):
        """Find cutoff positions in the trace."""
        firstpoint = 0
        lastpoint = len(trace) - 1
        cutoff = self.xpeak_DNA + cutoff_perc * (self.xpeak_I0 - self.xpeak_DNA)

        for i in range(len(trace)):
            if trace[i] < cutoff:
                firstpoint = i
                break

        for i in range(len(trace) - 1, 0, -1):
            if trace[i] < cutoff:
                lastpoint = i
                break

        return firstpoint, lastpoint, cutoff

    def calculate_threshold_cutoff(self, trace, previous_bounds=None):
        """Use the shared threshold calculation, including its fallback."""
        return self.calculate_event_bounds(trace, "Threshold", previous_bounds=previous_bounds)

    def get_event_metadata(self):
        """Metadata is generated during preprocessing; keep compatibility."""
        return self.metadata_df

    def build_event_statistics(self):
        """Compatibility shim; statistics are already computed in preprocessing."""
        return self.metadata_df

    def write_data_to_hdf(self, progress_dialog=None):
        """Write raw traces, filtered traces, stretched traces, metadata, and attributes to HDF5."""
        def show_stage(label):
            if progress_dialog is not None:
                progress_dialog.setLabelText(label)
                QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

        if progress_dialog is not None:
            # Saving cannot be cancelled safely partway through the HDF5 writes.
            progress_dialog.setCancelButton(None)
            progress_dialog.setRange(0, 0)
        show_stage("Creating HDF5...")
        original_path = self.parent.hdf_filepath
        hf_path = original_path or self.parent.new_hdf_path(self.datapath)
        try:
            with staged_hdf_save(hf_path, source=original_path) as working_path:
                try:
                    if original_path is None:
                        self.parent.create_hdf(custom_path=working_path)
                    self.parent.hdf_filepath = working_path
                    for label, write, args in (
                        ("Writing raw events...", self.write_raw_traces_to_hdf, (working_path,)),
                        ("Writing processed events...", self.write_filtered_traces_to_hdf, (working_path,)),
                        ("Writing stretched events...", self.write_stretched_traces_to_hdf, (working_path,)),
                        ("Writing event metadata...", self.write_metadata_to_hdf, (working_path,)),
                        ("Writing analysis parameters...", self.analysis_params, ()),
                        ("Writing settings...", self.write_program_attributes_to_hdf, (working_path,)),
                        ("Writing histogram data...", self.write_histogram_data_to_hdf, (False, True)),
                        ("Writing duration data...", self.write_duration_data_to_hdf, ()),
                    ):
                        show_stage(label)
                        if write(*args) is False:
                            raise OSError(f"{label.rstrip('.')}: write failed")
                finally:
                    self.parent.hdf_filepath = original_path
        except Exception as e:
            self.warning(f"Failed to write data to HDF: {e}")
            return False
        self.parent.hdf_filepath = hf_path
        self.parent.update_window_title()
        self.parent.unlock_tabs()
        self.parent.plot0.block_sending()
        self.btn_load_data.setEnabled(False)
        self.parent.load_button.setEnabled(False)
        print("Data successfully written to HDF.")
        return True

    def write_raw_traces_to_hdf(self, hf_path):
        with tb.open_file(hf_path, mode="a") as f:
            if not hasattr(f.root, "trace_data"):
                f.create_group("/", "trace_data", "Trace Data")
            trace_data_grp = f.root.trace_data

            if not hasattr(trace_data_grp, "raw_traces"):
                raw_grp = f.create_group(trace_data_grp, "raw_traces", "Raw Traces")
            else:
                raw_grp = trace_data_grp.raw_traces

            for i, arr in enumerate(self.raw_traces_mem):
                ds_name = f"trace_{i}"
                if hasattr(raw_grp, ds_name):
                    f.remove_node(raw_grp, ds_name)
                try:
                    atom = tb.Atom.from_dtype(arr.dtype)
                    ds = f.create_carray(raw_grp, ds_name, atom, arr.shape)
                    ds[:] = arr
                except Exception as e:
                    raise OSError(f"Failed to write raw event {i}: {e}") from e

    def write_filtered_traces_to_hdf(self, hf_path):
        with tb.open_file(hf_path, mode="a") as f:
            if not hasattr(f.root, "trace_data"):
                f.create_group("/", "trace_data", "Trace Data")
            trace_data_grp = f.root.trace_data

            if not hasattr(trace_data_grp, "processed_traces"):
                proc_grp = f.create_group(
                    trace_data_grp, "processed_traces", "Processed Traces"
                )
            else:
                proc_grp = trace_data_grp.processed_traces

            if hasattr(proc_grp, "length_filtered_traces"):
                f.remove_node(proc_grp, "length_filtered_traces")

            atom = tb.Atom.from_dtype(self.filtered_mem.dtype)
            filters = tb.Filters(complevel=5, complib="zlib")
            ds = f.create_carray(
                proc_grp,
                "length_filtered_traces",
                atom,
                self.filtered_mem.shape,
                filters=filters,
            )
            ds[:] = self.filtered_mem

    def write_stretched_traces_to_hdf(self, hf_path):
        with tb.open_file(hf_path, mode="a") as f:
            if not hasattr(f.root, "trace_data"):
                f.create_group("/", "trace_data", "Trace Data")
            trace_data_grp = f.root.trace_data

            if not hasattr(trace_data_grp, "processed_traces"):
                proc_grp = f.create_group(
                    trace_data_grp, "processed_traces", "Processed Traces"
                )
            else:
                proc_grp = trace_data_grp.processed_traces

            if hasattr(proc_grp, "stretched_length_filtered_traces"):
                f.remove_node(proc_grp, "stretched_length_filtered_traces")

            atom = tb.Atom.from_dtype(self.stretch_mem.dtype)
            filters = tb.Filters(complevel=5, complib="zlib")
            ds = f.create_carray(
                proc_grp,
                "stretched_length_filtered_traces",
                atom,
                self.stretch_mem.shape,
                filters=filters,
            )
            ds[:] = self.stretch_mem

    def write_metadata_to_hdf(self, hf_path):
        with pd.HDFStore(hf_path, mode="a") as store:
            store.put(
                "/trace_metadata/trace_metadata_table",
                self.metadata_df,
                format="table",
                data_columns=True,
            )

    def _write_settings_attributes(self, attrs):
        attrs.sample_rate_khz = self.sample_rate_khz
        settings = {
            key: getattr(self, key) for key in THRESHOLD_PARAMETER_KEYS
            if hasattr(self, key)
        }
        settings.setdefault("processing_method", "Duration length")
        attrs.threshold_parameters = encode_settings(settings)
        if self.detection_parameters is not None:
            attrs.detection_parameters = encode_settings(
                global_detection_settings(self.detection_parameters)
            )

    def write_settings_to_hdf(self, hf_path):
        with tb.open_file(hf_path, mode="a") as hdf:
            self._write_settings_attributes(hdf.root.program_attributes._v_attrs)

    def write_program_attributes_to_hdf(self, hf_path):
        with tb.open_file(hf_path, mode="a") as f:
            if not hasattr(f.root, "program_attributes"):
                prog_grp = f.create_group("/", "program_attributes", "Program Metadata")
            else:
                prog_grp = f.root.program_attributes

            prog_grp._v_attrs.processed = True
            prog_grp._v_attrs.numfiles = self.numfiles
            self._write_settings_attributes(prog_grp._v_attrs)
            if not hasattr(prog_grp._v_attrs, "initial_xpeak_DNA"):
                if hasattr(prog_grp._v_attrs, "xpeak_DNA"):
                    prog_grp._v_attrs.initial_xpeak_DNA = prog_grp._v_attrs.xpeak_DNA
                else:
                    prog_grp._v_attrs.initial_xpeak_DNA = self.xpeak_DNA
            prog_grp._v_attrs.xpeak_DNA = self.xpeak_DNA

            if self.file_names:
                prog_grp._v_attrs.file_location = os.path.dirname(self.file_names[0])

            cat_grp_name = "active_categories"
            if hasattr(prog_grp, cat_grp_name):
                f.remove_node(prog_grp, cat_grp_name, recursive=True)

            cat_grp = f.create_group(prog_grp, cat_grp_name, "Active Categories")
            categories = {"0": ["Unassigned", True], "11": ["Filtered", False]}
            if self.cat12_flag:
                categories["12"] = ["Pre-processing problems", False]

            for cat_id, cat_properties in categories.items():
                sub_grp = f.create_group(cat_grp, f"cat_{cat_id}", f"Category {cat_id}")
                sub_grp._v_attrs.display_name = f"{cat_id}: {cat_properties[0]}"
                sub_grp._v_attrs.active = cat_properties[1]

    def write_duration_data_to_hdf(self, overwrite=False):
        if getattr(self, "_importing_hdf", False):
            return
        # save rawfilelengths as an attribute
        with tb.open_file(self.parent.hdf_filepath, mode="a") as f:
            if not hasattr(f.root.program_attributes, "histogram_data"):
                f.create_group(f.root.program_attributes, "histogram_data")
            hist_grp = f.root.program_attributes.histogram_data
            self.rawfilelengths = np.array(self.rawfilelengths)
            if not hasattr(hist_grp, "all_event_durations"):
                ds = f.create_carray(
                    hist_grp,
                    "all_event_durations",
                    tb.Atom.from_dtype(self.rawfilelengths.dtype),
                    self.rawfilelengths.shape,
                )
                ds[:] = self.rawfilelengths

    def write_histogram_data_to_hdf(self, overwrite=False, raise_on_error=False):
        if getattr(self, "_importing_hdf", False):
            return
        hf_path = self.parent.hdf_filepath
        # Write program attributes
        try:
            context = nullcontext(hf_path) if raise_on_error else staged_hdf_save(hf_path, source=hf_path)
            with context as working_path, tb.open_file(working_path, mode="a") as f:
                if not hasattr(f.root, "program_attributes"):
                    raise ValueError("No program_attributes group found in HDF. Can't save histogram data.")
                else:
                    prog_grp = f.root.program_attributes
                hist_grp_name = "histogram_data"
                if not hasattr(prog_grp, hist_grp_name):
                    hist_grp = f.create_group(prog_grp, hist_grp_name, "Histogram data")
                else:
                    # check if the attributes exist, if not, create them
                    hist_grp = getattr(prog_grp, hist_grp_name)
                # skip if the attributes already exist
                # write x_centers, hist_filtered, as arrays, and bin_width as attribute
                if not hasattr(hist_grp, "allpoints_bin_edges") or overwrite:
                    if overwrite and hasattr(hist_grp, "allpoints_bin_edges"):
                        f.remove_node(hist_grp, "allpoints_bin_edges")
                    ds = f.create_carray(
                        hist_grp,
                        "allpoints_bin_edges",
                        tb.Atom.from_dtype(self.x_centers.dtype),
                        self.x_centers.shape,
                    )
                    ds[:] = self.x_centers
                if not hasattr(hist_grp, "allpoints_hist_filtered") or overwrite:
                    if overwrite and hasattr(hist_grp, "allpoints_hist_filtered"):
                        f.remove_node(hist_grp, "allpoints_hist_filtered")
                    ds = f.create_carray(
                        hist_grp,
                        "allpoints_hist_filtered",
                        tb.Atom.from_dtype(self.hist_filtered.dtype),
                        self.hist_filtered.shape,
                    )
                    ds[:] = self.hist_filtered
                if not hasattr(hist_grp._v_attrs, "allpoints_bin_width") or overwrite:
                    hist_grp._v_attrs.allpoints_bin_width = self.bin_width
        except Exception as e:
            if raise_on_error:
                raise
            self.warning(f"Failed to write histogram data to HDF: {e}")
            return False
        return True

    def load_histogram_data_from_hdf(self):
        """Load histogram data from HDF file, following the same structure as write_histogram_data_to_hdf."""
        try:
            with tb.open_file(self.parent.hdf_filepath, mode="r") as f:
                if hasattr(f.root, "program_attributes"):
                    prog_grp = f.root.program_attributes
                    hist_grp_name = "histogram_data"
                    if hasattr(prog_grp, hist_grp_name):
                        hist_grp = getattr(prog_grp, hist_grp_name)
                        self.x_centers = hist_grp._f_get_child("allpoints_bin_edges")[:]
                        self.hist_filtered = hist_grp._f_get_child(
                            "allpoints_hist_filtered"
                        )[:]
                        self.bin_width = hist_grp._v_attrs.allpoints_bin_width
                        print("Histogram data loaded from HDF.")
                    else:
                        print("No histogram group found in HDF.")
                else:
                    print("No program_attributes group found in HDF.")
        except Exception as e:
            self.warning(f"Failed to load histogram data from HDF: {e}")
            print(f"Failed to load histogram data from HDF: {e}")

    def analysis_params(self, datapath=None):
        hf_path = self.parent.hdf_filepath
        analysis_params_path = None
        if datapath == None:
            datapath = self.datapath
        matches = glob.glob(os.path.join(datapath, "Analysis parameters*.dat"))
        if matches:
            # prefer the first .dat match (should already match by pattern)
            for m in matches:
                if m.lower().endswith(".dat"):
                    analysis_params_path = m
                    break
        print(f"Found analysis parameters file: {analysis_params_path}")
        # If found, open the HDF program_attributes group (create if needed) and load the 10 entries
        if analysis_params_path and os.path.exists(analysis_params_path):
            try:
                af = pd.read_csv(analysis_params_path, sep="\t")
                # get keys from first row and values from second row
                keys = af.columns
                values = af.iloc[0].values
                with tb.open_file(hf_path, mode="a") as f:
                    if not hasattr(f.root, "program_attributes"):
                        prog_grp = f.create_group(
                            "/", "program_attributes", "Program Metadata"
                        )
                    else:
                        prog_grp = f.root.program_attributes

                    if not hasattr(prog_grp, "eventfinder_analysis_parameters"):
                        analysis_group = f.create_group(
                            prog_grp,
                            "eventfinder_analysis_parameters",
                            "Eventfinder Analysis Parameters",
                        )
                    else:
                        analysis_group = prog_grp.eventfinder_analysis_parameters
                    for nk, k in enumerate(keys):
                        analysis_group._v_attrs[k] = values[nk]
            except Exception as e:
                raise OSError(f"Failed to save analysis parameters from '{analysis_params_path}': {e}") from e

    def import_hdf_data(self):
        """Import data from existing HDF file and recreate plots."""
        hf_path = self.parent.hdf_filepath
        if not hf_path or not os.path.exists(hf_path):
            return
        self.tab0_event_bounds = None
        self.tab0_event_timestamps = None
        self.timestamps = None
        self.detection_parameters = None
        self._importing_hdf = True
        self._timestamp_rate_scale = 1.0
        self._tab0_export_factor = None
        self.btn_sample_rate.setEnabled(True)
        self._loaded_event_count = None
        self._loaded_event_indices = []
        try:
            # Read program attributes
            with tb.open_file(hf_path, mode="r") as f:
                if hasattr(f.root, "program_attributes"):
                    pa = f.root.program_attributes._v_attrs
                    settings = decode_settings(getattr(pa, "threshold_parameters", {}))
                    for key in THRESHOLD_PARAMETER_KEYS:
                        if key in settings:
                            setattr(self, key, settings[key])
                        elif hasattr(pa, key):
                            # Read legacy settings without rewriting the input file.
                            setattr(self, key, getattr(pa, key))
                    # Retain provenance for a later save; never resume detection.
                    parameters = getattr(pa, "detection_parameters", None)
                    if parameters is not None:
                        self.detection_parameters = global_detection_settings(parameters)
                    if hasattr(pa, "sample_rate_khz"):
                        self.sample_rate_khz = pa.sample_rate_khz
                    self.update_sample_rate_label()
                    if hasattr(pa, "xpeak_DNA"):
                        self.xpeak_DNA = pa.xpeak_DNA
                    elif hasattr(pa, "initial_xpeak_DNA"):
                        self.xpeak_DNA = pa.initial_xpeak_DNA
                    if hasattr(pa, "numfiles"):
                        self.numfiles = pa.numfiles
                    if hasattr(pa, "file_location"):
                        self.datapath = pa.file_location
                        self.parent.datapath = pa.file_location

            # Read metadata
            store = pd.HDFStore(hf_path, mode="r")
            if "/trace_metadata/trace_metadata_table" in store:
                self.metadata_df = store["/trace_metadata/trace_metadata_table"]
                if "Timestamps" in self.metadata_df:
                    self.timestamps = self.metadata_df["Timestamps"].to_numpy(copy=True)
            store.close()

            # Update UI
            self.btn_threshold.setText(
                f"Event duration limit: {self.threshold}\n(click to change)"
            )
            self.btn_dna_level.setText(
                f"DNA Level (I0): {self.xpeak_DNA}\n(click to change)"
            )

            # Recreate plots
            # check for rawfilelengths in HDF
            with tb.open_file(hf_path, mode="r") as f:
                if hasattr(f.root.program_attributes, "histogram_data"):
                    hist_grp = f.root.program_attributes.histogram_data
                    if hasattr(hist_grp, "all_event_durations"):
                        self.rawfilelengths = hist_grp.all_event_durations[:]
                    else:
                        self.rawfilelengths = []
                else:
                    self.rawfilelengths = []
            # check that rawfilelengths exists and is not empty
            if hasattr(self, "rawfilelengths") and len(self.rawfilelengths) > 0:
                self.data_loaded = True
                self.load_histogram_data_from_hdf()
                self.plot_duration_histogram()
                self.plot_allpoints_histogram(use_existing_data=True)
            else:
                if hasattr(self, "raw_traces_mem") and len(self.raw_traces_mem) > 0:
                    self.rawfilelengths = [len(arr) for arr in self.raw_traces_mem]
                    self.plot_duration_histogram()
                    self.plot_allpoints_histogram()
                # Read raw traces
                else:
                    with tb.open_file(hf_path, mode="r") as f:
                        if hasattr(f.root, "trace_data") and hasattr(
                            f.root.trace_data, "raw_traces"
                        ):
                            raw_grp = f.root.trace_data.raw_traces
                            trace_nodes = raw_grp._f_list_nodes()

                            sorted_nodes = sorted(
                                trace_nodes, key=lambda x: int(x._v_name.split("_")[1])
                            )
                            self.raw_traces_mem = [node[:] for node in sorted_nodes]
                            self.rawfilelengths = [
                                len(arr) for arr in self.raw_traces_mem
                            ]
                    self.plot_duration_histogram()
                    self.plot_allpoints_histogram(use_existing_data=True)

            # Add DNA level line if available
            if self.xpeak_DNA is not None:
                self.detect_dna_peak(self.xpeak_DNA)

            print("HDF data imported successfully into Tab1.")
            self.parent.unlock_tabs()
            self.parent.plot0.block_sending()
            # grey out the "Load Data" button to indicate that data has been loaded
            self.btn_load_data.setEnabled(False)
            self.parent.load_button.setEnabled(False)
            self.data_loaded = True

        except Exception as e:
            print(f"Failed to import HDF data: {e}")
        finally:
            self._importing_hdf = False

    def load_or_create_event_timestamps(self, dialog_parent=None):
        """Use the exported Tab 0 times, or offer the external statistics loaders."""
        if self.tab0_event_timestamps is None:
            return EventTimestampsDialog(self, dialog_parent).exec() == QDialog.DialogCode.Accepted
        QMessageBox.warning(
            dialog_parent or self, "Full recording required",
            "Event timestamps are seconds relative to the experiment start, from "
            "the channel used for detection in Tab 0.\n\n"
            "These timestamps and the times between events only produce meaningful "
            "results when the full trace was recorded."
        )
        if any(value is None for value in self.tab0_event_timestamps):
            self.warning(
                "Some events have no experiment timing in their recording metadata. "
                "Timestamps have not been changed."
            )
            return False
        return self._set_event_timestamps(self.tab0_event_timestamps, apply_rate_scale=False)

    def find_timestamp_statistics(self):
        """Find a full-trace statistics file, ignoring analysis-parameter .dat files."""
        folder = getattr(self, "datapath", "")
        preferred = os.path.join(folder, "Event statistics.dat")
        candidates = []
        for path in sorted(glob.glob(os.path.join(folder, "*.dat"))):
            try:
                columns = pd.read_csv(path, sep="\t", nrows=0).columns
                if {"Time in file/s", "File number"}.issubset(columns):
                    candidates.append(path)
            except (OSError, ValueError):
                continue
        if preferred in candidates:
            return preferred
        if len(candidates) == 1:
            return candidates[0]
        self.warning(
            "No full-trace event statistics .dat file was found in the event folder. "
            "Use Select .dat file."
            if not candidates else
            "Several event statistics .dat files were found. Use Select .dat file."
        )
        return None

    def load_timestamp_statistics(self, filepath, *, direct=False, duration=3.0):
        """Validate and stage times in seconds, preserving the loaded event order."""
        try:
            data = pd.read_csv(filepath, sep="\t")
            if direct:
                timestamps = pd.to_numeric(data["Event timestamp (s)"], errors="raise").to_numpy()
            else:
                within_file = pd.to_numeric(data["Time in file/s"], errors="raise").to_numpy()
                file_numbers = pd.to_numeric(data["File number"], errors="raise").to_numpy()
                if not np.isfinite(duration) or duration <= 0:
                    raise ValueError("Recording duration must be positive and finite.")
                if (not np.isfinite(file_numbers).all() or
                        (file_numbers < 1).any() or (file_numbers % 1 != 0).any()):
                    raise ValueError("File numbers must be positive whole numbers starting at 1.")
                # Recording duration is physical time; downsampling does not change it.
                timestamps = within_file + duration * (file_numbers - 1)
            if len(timestamps) != self.numfiles:
                original_count = getattr(self, "_loaded_event_count", self.numfiles)
                indices = getattr(self, "_loaded_event_indices", [])
                if len(timestamps) == original_count and len(indices) == self.numfiles:
                    timestamps = timestamps[indices]
                else:
                    raise ValueError(
                        f"Event count mismatch: {self.numfiles} loaded events, "
                        f"{len(timestamps)} statistics rows."
                    )
            if not self._set_event_timestamps(timestamps):
                return False
            if not direct:
                self.fulltracelength = duration
            return True
        except (OSError, ValueError, KeyError) as exc:
            self.warning(f"Failed to load event timestamps: {exc}")
            return False

    def _set_event_timestamps(self, timestamps, apply_rate_scale=True):
        times = np.asarray(timestamps, dtype=float)
        if times.shape != (self.numfiles,) or not np.isfinite(times).all():
            self.warning("Provide one finite timestamp in seconds for every loaded event.")
            return False
        self.timestamps = times * self._timestamp_rate_scale if apply_rate_scale else times.copy()
        metadata = getattr(self, "metadata_df", None)
        if metadata is not None and "Timestamps" in metadata and len(metadata) == len(times):
            metadata["Timestamps"] = self.timestamps
        self.plot_timestamps()
        return True

    def plot_timestamps(self):
        """Plot distribution of times between events."""

        # Sorting is only for the histogram: keep event-to-timestamp rows unchanged.
        timediffs = np.diff(np.sort(self.timestamps))
        if not len(timediffs):
            return
        rangemax = float(np.percentile(timediffs, 95))
        if rangemax <= 0:
            return

        previous = getattr(self, "timestamp_plot_dialog", None)
        if previous is not None:
            previous.close()
            previous.deleteLater()
        parent = QApplication.activeModalWidget() or self
        if isinstance(parent, EventTimestampsDialog):
            # The loader accepts immediately after loading. Attach the plot to
            # the longer-lived preprocessing dialog so it remains visible.
            parent = parent.parentWidget() or self
        dialog = QDialog(parent)
        dialog.setWindowTitle("Distribution of times between events")
        dialog.resize(650, 500)
        layout = QVBoxLayout(dialog)
        plot = pg.PlotWidget(background="w")
        plot.setLabel("bottom", "Time", units="s")
        plot.setLabel("left", "Count")
        counts, edges = np.histogram(timediffs, bins=10, range=(0, rangemax))
        plot.plot(edges, counts, stepMode="center", fillLevel=0,
                  brush=pg.mkBrush(70, 130, 180, 100), pen=pg.mkPen("#4682b4"))
        plot.setXRange(0, rangemax, padding=0)
        layout.addWidget(plot)
        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.accept)
        layout.addWidget(close_button)
        self.timestamp_plot_dialog = dialog
        dialog.open()

    def run_denoising(self):
        """Launch denoising dialog."""
        dialog = denoise.DenoisingDialog(self)
        if dialog.exec():
            print("Denoising completed.")

    def warning(self, msg):
        """Display warning message."""
        print("Warning:", msg)
        QMessageBox.warning(None, "Warning", msg)
