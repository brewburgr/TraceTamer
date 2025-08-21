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

import tables as tb
import matplotlib.pyplot as plt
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
)
from PyQt6.QtCore import Qt
import pyqtgraph as pg
import warnings

import denoise
import misc


def gaussian(x, *p):
    A, mu, sigma, offset = p
    return A * np.exp(-((x - mu) ** 2) / (2.0 * sigma**2)) + offset


class PreprocessingDialog(QDialog):
    """
    Dialog for preprocessing data with start/stop recalculation options.
    Features:
    - Length-based start/stop calculation
    - Threshold-based start/stop calculation (similar to tab4)
    - Live preview of the first trace with start/stop visualization
    - Navigation between traces
    - Apply preprocessing to all traces
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.current_trace_idx = 0
        self.total_traces = len(self.parent.raw_traces_mem)

        # Initialize parameters with defaults
        self.length_based_points = self.parent.numpoints_start_end
        self.threshold_start_x = 275
        self.threshold_start_y = -0.005
        self.threshold_start_xmin = None
        self.threshold_stop_x = 0
        # if available use DNA level treshold
        if self.parent.xpeak_DNA is not None:
            self.threshold_stop_y = self.parent.xpeak_DNA
        else:
            self.threshold_stop_y = -0.12

        # Track which method was used last
        self.last_method_used = None  # Will be "length" or "threshold"

        self.setWindowTitle("Preprocessing Configuration")
        self.setMinimumSize(800, 700)

        self.setup_ui()
        self.update_trace_display()

    def setup_ui(self):
        """Set up the user interface."""
        main_layout = QVBoxLayout(self)

        # Create horizontal layout for the two main options to appear side by side
        options_layout = QHBoxLayout()

        # First column - Length-based groupbox
        self.length_group = QGroupBox("Length-based start/stop")
        length_layout = QVBoxLayout(self.length_group)

        length_row = QHBoxLayout()
        length_row.addWidget(QLabel("Number of points (start/end):"))
        self.length_points_input = QLineEdit(str(self.length_based_points))
        length_row.addWidget(self.length_points_input)
        length_layout.addLayout(length_row)

        self.length_trial_btn = QPushButton("Trial on current trace")
        self.length_trial_btn.clicked.connect(self.trial_length_based)
        length_layout.addWidget(self.length_trial_btn)

        options_layout.addWidget(self.length_group)

        # Second column - Threshold-based groupbox
        self.threshold_group = QGroupBox("Threshold-based start/stop")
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
        self.threshold_start_xmin_input = QLineEdit("None")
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

        # Trial button for threshold method
        self.threshold_trial_btn = QPushButton("Trial on current trace")
        self.threshold_trial_btn.clicked.connect(self.trial_threshold_based)
        threshold_main_layout.addWidget(self.threshold_trial_btn)

        options_layout.addWidget(self.threshold_group)

        # Add the side-by-side options layout to main layout
        main_layout.addLayout(options_layout)

        # Trace visualization
        self.trace_plot = pg.PlotWidget(title="Trace Preview")
        self.trace_plot.setBackground("w")
        self.trace_plot.getPlotItem().setLabel("left", "Current (nA)", color="k")
        self.trace_plot.getPlotItem().setLabel("bottom", "Data Points", color="k")
        self.trace_plot.getPlotItem().getAxis("left").setPen("k")
        self.trace_plot.getPlotItem().getAxis("bottom").setPen("k")
        self.trace_plot.getPlotItem().getAxis("left").setTextPen("k")
        self.trace_plot.getPlotItem().getAxis("bottom").setTextPen("k")
        self.trace_plot.getPlotItem().titleLabel.setAttr("color", "k")
        main_layout.addWidget(self.trace_plot)

        # Navigation controls
        nav_layout = QHBoxLayout()

        self.prev_trace_btn = QPushButton("Previous Trace (Q)")
        self.prev_trace_btn.clicked.connect(self.prev_trace)
        nav_layout.addWidget(self.prev_trace_btn)

        self.trace_info_label = QLabel(f"Trace 1 of {self.total_traces}")
        nav_layout.addWidget(self.trace_info_label)

        self.next_trace_btn = QPushButton("Next Trace (E)")
        self.next_trace_btn.clicked.connect(self.next_trace)
        nav_layout.addWidget(self.next_trace_btn)

        self.apply_btn = QPushButton("Apply start/stop to all traces and pre-process")
        self.apply_btn.clicked.connect(self.apply_and_preprocess)
        self.apply_btn.setEnabled(False)  # Initially greyed out
        self.apply_btn.setStyleSheet("color: grey;")
        nav_layout.addWidget(self.apply_btn)

        main_layout.addLayout(nav_layout)

    def show_explanation(self):
        """Show explanation dialog for threshold-based method."""
        QMessageBox.information(
            self,
            "Threshold-based Explanation",
            "Start: From index X walk backward until value > Y.\n"
            "Optional: Enforce a minimum index (Xmin).\n"
            "Stop: From -X (from end) walk forward until value < Y.",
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
            f"Trace {self.current_trace_idx + 1} of {self.total_traces}"
        )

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
        self, trace, start_idx, stop_idx, walking_start, walking_stop
    ):
        """Add visualization for threshold-based calculation including walking paths."""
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
        if walking_start is not None:
            start_x = int(self.threshold_start_x_input.text())
            start_path_x = np.arange(walking_start, start_x + 1)
            start_path_y = trace[walking_start : start_x + 1]
            self.trace_plot.plot(
                start_path_x,
                start_path_y,
                pen=pg.mkPen("g", width=3),
                name="Start walking path",
            )

        if walking_stop is not None:
            stop_x = int(self.threshold_stop_x_input.text())
            stop_start_idx = len(trace) - stop_x - 1  # Starting position for walking
            # Show the walking path from the found stop position to the end
            stop_path_x = np.arange(walking_stop, len(trace))
            stop_path_y = trace[walking_stop : len(trace)]
            self.trace_plot.plot(
                stop_path_x,
                stop_path_y,
                pen=pg.mkPen("r", width=3),
                name="Stop walking path",
            )

    def trial_length_based(self):
        """Trial length-based start/stop calculation on current trace."""
        try:
            points = int(self.length_points_input.text())
            self.length_based_points = points

            # Update display and reset view to show full trace
            self.update_trace_display()
            self.trace_plot.autoRange()  # Reset x and y limits to show current trace

            # Calculate start/stop using length-based method
            current_trace = self.parent.raw_traces_mem[self.current_trace_idx]
            start_idx = points
            stop_idx = len(current_trace) - points

            self.add_start_stop_visualization(start_idx, stop_idx, "Length")

            # Track that length-based method was used last and enable apply button
            self.last_method_used = "length"
            self.apply_btn.setEnabled(True)
            self.apply_btn.setStyleSheet("")  # Remove grey styling

        except ValueError:
            self.parent.warning("Invalid number of points.")

    def trial_threshold_based(self):
        """Trial threshold-based start/stop calculation on current trace."""
        try:
            # Get parameters
            x_start = int(self.threshold_start_x_input.text())
            y_thresh_start = float(self.threshold_start_y_input.text())
            x_min_text = self.threshold_start_xmin_input.text().strip()
            x_min = None if x_min_text == "None" else int(x_min_text)
            x_stop = int(self.threshold_stop_x_input.text())
            y_thresh_stop = float(self.threshold_stop_y_input.text())

            # Update display and reset view to show full trace
            self.update_trace_display()
            self.trace_plot.autoRange()  # Reset x and y limits to show current trace

            # Get current trace
            current_trace = self.parent.raw_traces_mem[self.current_trace_idx]

            # Calculate start/stop using threshold-based method (similar to tab4)
            start_idx, walking_start = self.calculate_threshold_start(
                current_trace, x_start, y_thresh_start, x_min
            )
            stop_idx, walking_stop = self.calculate_threshold_stop(
                current_trace, x_stop, y_thresh_stop
            )

            self.add_start_stop_visualization(start_idx, stop_idx, "Threshold")
            self.add_threshold_visualization(
                current_trace, start_idx, stop_idx, walking_start, walking_stop
            )

            # Track that threshold-based method was used last and enable apply button
            self.last_method_used = "threshold"
            self.apply_btn.setEnabled(True)
            self.apply_btn.setStyleSheet("")  # Remove grey styling

        except ValueError:
            self.parent.warning("Invalid numeric input.")

    def calculate_threshold_start(self, trace, x_start, y_thresh, x_min):
        """Calculate start index using threshold method."""
        # START: walk backward from x_start to 0 (same as tab4)
        i = x_start
        while i >= 0 and i < len(trace):
            if trace[i] > y_thresh:
                if x_min is not None and i < x_min:
                    i = x_min
                break
            i -= 1
        walking_idx = max(i, 0)

        return walking_idx, walking_idx

    def calculate_threshold_stop(self, trace, x_stop, y_thresh):
        """Calculate stop index using threshold method."""
        # STOP: walk backward from len - x_stop - 1 (same as tab4)
        i = len(trace) - x_stop - 1
        while i >= 0:
            if trace[i] < y_thresh:
                break
            i -= 1
        walking_idx = max(i, 0)

        return walking_idx, walking_idx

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
        """Apply start/stop calculation to all traces and run preprocessing."""
        # Check which method was used last
        if self.last_method_used is None:
            self.parent.warning("Please trial a method first before applying.")
            return

        # Store current parameters in parent for use during processing
        if self.last_method_used == "length":
            # Update parent's numpoints_start_end
            try:
                self.parent.numpoints_start_end = int(self.length_points_input.text())
                self.parent.processing_method = "Duration length"
            except ValueError:
                self.parent.warning("Invalid number of points.")
                return

            # Update parent's button text if it exists
            if hasattr(self.parent, "btn_num_points"):
                self.parent.btn_num_points.setText(
                    f"Number of Points (start/end): {self.parent.numpoints_start_end}\n (click to change)"
                )
        else:  # threshold-based
            # Store threshold parameters in parent
            try:
                self.parent.threshold_start_x = int(self.threshold_start_x_input.text())
                self.parent.threshold_start_y = float(
                    self.threshold_start_y_input.text()
                )
                self.parent.threshold_start_xmin = (
                    None
                    if self.threshold_start_xmin_input.text().strip() == "None"
                    else int(self.threshold_start_xmin_input.text())
                )
                self.parent.threshold_stop_x = int(self.threshold_stop_x_input.text())
                self.parent.threshold_stop_y = float(self.threshold_stop_y_input.text())
                self.parent.processing_method = "Threshold"
            except ValueError:
                self.parent.warning("Invalid numeric input for threshold method.")
                return

        # Initialize metadata DataFrame
        self.parent.metadata_df = pd.DataFrame()

        # Run processing pipeline
        self.parent.filter_cut_normalize_stretch()
        self.parent.get_event_metadata()
        self.parent.write_data_to_hdf()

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
        self.raw_traces_mem = deque()
        self.rawfilelengths = []
        self.numfiles = 0
        self.file_names = []
        self.data_loaded = False
        self.cat12_flag = False

        # Parameters
        self.threshold = 1000
        self.sample_rate_khz = 1000.0
        self.nbins = 100
        self.numpoints_start_end = 250
        self.xpeak_DNA = None
        self.xpeak_I0 = 0

        # Processed data arrays
        self.filtered_mem = None
        self.cut_mem = None
        self.norm_mem = None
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
        self.btn_load_data = QPushButton("Load Data")
        self.btn_load_data.clicked.connect(self.on_load_data_clicked)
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

        self.btn_process = QPushButton("Pre-process data")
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
            "bottom", "Event Duration (us)", color="k"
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

        self.btn_timestamps = QPushButton("Calculate timestamps\n(Full trace only)")
        self.btn_timestamps.clicked.connect(self.calculate_timestamps)
        additional_controls_layout.addWidget(self.btn_timestamps)

        self.btn_timestamps_direct = QPushButton(
            "Load timestamps\nevent statistics (jamie)"
        )
        self.btn_timestamps_direct.clicked.connect(self.calculate_timestampsdirect)
        additional_controls_layout.addWidget(self.btn_timestamps_direct)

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

    def on_load_data_clicked(self):
        """Load .tdms files from a folder and create histograms."""
        folder = QFileDialog.getExistingDirectory(None, "Open TDMS Folder")
        if not folder:
            return

        self.datapath = folder
        self.parent.datapath = folder
        tdms_files = glob.glob(os.path.join(folder, "*.tdms"))

        if not tdms_files:
            self.warning("No TDMS files found in the selected folder.")
            return

        # Filter out unwanted files
        filtered_files = [
            f
            for f in tdms_files
            if "Timed events.tdms" not in f and "Multicolumn.tdms" not in f
        ]

        self.file_names = filtered_files
        self.numfiles = len(filtered_files)

        # Initialize data containers
        self.raw_traces_mem = deque(maxlen=self.numfiles)
        self.rawfilelengths.clear()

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
        for nf, fp in enumerate(filtered_files):
            try:
                td = TdmsFile.read(fp)
                for group in td.groups():
                    for channel in group.channels():
                        arr = channel[:]
                        mean = np.mean(arr[:100])
                        arr -= mean
                        self.raw_traces_mem.append(arr)
                        self.rawfilelengths.append(len(arr))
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
                break

            if (nf + 1) % 100 == 0 or (nf + 1) == self.numfiles:
                print(f"Loaded {nf + 1}/{self.numfiles} files")

        # Close progress dialog
        progress_dialog.close()

        self.data_loaded = True
        print(f"Successfully loaded {len(self.raw_traces_mem)} traces.")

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

    def plot_duration_histogram(self):
        """Plot the event duration histogram."""
        if not self.rawfilelengths:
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
        self.duration_plot.setXRange(0.5 * min(self.rawfilelengths), 5000)
        self.duration_plot.getPlotItem().setTitle(
            "Event duration Histogram (including padding)"
        )

    def plot_allpoints_histogram(self):
        """Plot the all points histogram."""
        if not self.raw_traces_mem:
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
        bin_width = bin_edges[1] - bin_edges[0]  # Uniform bin width

        # Handle log scale properly - replace zeros with small values
        hist_filtered = hist.copy().astype(float)
        if np.any(nonzero_mask):
            min_nonzero = np.min(hist[nonzero_mask])
            hist_filtered[hist == 0] = min_nonzero / 100  # Much smaller than minimum
        else:
            hist_filtered[hist == 0] = 0.1
        # print(hist_filtered)
        # Create bar plot with proper width
        bg = pg.BarGraphItem(
            x=x_centers,
            height=hist_filtered,
            width=bin_width
            * 0.95,  # Slightly smaller than bin width for better visualization
            brush="lightgreen",
        )
        self.allpoints_plot.addItem(bg)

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
            self.btn_dna_level.setText(
                f"DNA Level (I0): {self.xpeak_DNA:.4f}\n(click to change)"
            )

            # Update visual indicator
            if hasattr(self, "dna_line"):
                self.dna_line.setValue(self.xpeak_DNA)
            else:
                self.detect_dna_peak(self.xpeak_DNA)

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

    def open_samplerate_dialog(self):
        """Open dialog to manually set sample rate."""
        val, ok = QInputDialog.getDouble(
            None,
            "Set Sample Rate",
            "Enter new sample rate (kHz):",
            self.sample_rate_khz,
        )
        if ok:
            self.sample_rate_khz = val
            self.btn_sample_rate.setText(
                f"Rate(kHz): {self.sample_rate_khz}\n(click to change)"
            )

    def on_process_data_clicked(self):
        """Open preprocessing dialog instead of directly processing data."""
        if not self.data_loaded:
            self.warning("No data loaded yet.")
            return

        # Ensure we have an HDF file
        if not self.parent.hdf_filepath:
            self.parent.create_hdf(folder=self.datapath)

        # Open the preprocessing dialog
        self.preprocessing_dialog = PreprocessingDialog(self)
        self.preprocessing_dialog.exec()

    def filter_cut_normalize_stretch(self, offsetlength=250):
        """
        Create 4 processed arrays:
        - filtered_mem: traces filtered by length threshold
        - cut_mem: traces with event regions isolated
        - norm_mem: normalized traces
        - stretch_mem: traces resampled to uniform length
        """
        N = self.numfiles
        th = self.threshold

        # Initialize arrays
        self.filtered_mem = np.zeros((N, th), dtype=np.float32)
        self.cut_mem = np.zeros((N, th), dtype=np.float32)
        self.norm_mem = np.zeros((N, th), dtype=np.float32)
        self.stretch_mem = np.zeros((N, th), dtype=np.float32)

        # Initialize metadata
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

        eventlength = getattr(
            self, "processing_method", "Duration length"
        )  # Default event length type

        print(f"Processing {self.numfiles} traces...")

        # Create PyQt progress dialog for preprocessing
        progress_dialog = QProgressDialog(
            "Pre-processing traces...", "Cancel", 0, self.numfiles, self
        )
        progress_dialog.setWindowTitle("Pre-processing Progress")
        progress_dialog.setModal(True)
        progress_dialog.show()

        # Process each trace
        for i, arr in enumerate(self.raw_traces_mem):
            if len(arr) < th:
                copy_len = len(arr)
                self.filtered_mem[i, :copy_len] = arr[:copy_len]
                self.metadata_df.loc[i, "category"] = 0
                if eventlength == "Duration length":
                    firstpoint = self.numpoints_start_end
                    lastpoint = copy_len - self.numpoints_start_end
                elif eventlength == "Threshold":
                    firstpoint, lastpoint = self.calculate_threshold_cutoff(arr)
                elif eventlength == "DNA level":
                    firstpoint, lastpoint, cutoff = self.find_cutoff_pos(arr)
                elif eventlength == "convolution":
                    firstpoint, lastpoint = misc.find_local_extrema_indices(arr)

                # Ensure valid cut region
                if (
                    lastpoint is None
                    or firstpoint is None
                    or lastpoint <= firstpoint
                    or eventlength == "eventfinder"
                ):
                    lastpoint = copy_len - offsetlength
                    firstpoint = offsetlength

                length = lastpoint - firstpoint

                if length > 30:
                    # Extract and process trace segment
                    trace = arr[firstpoint:lastpoint]

                    # Store metadata
                    self.metadata_df.loc[i, "start"] = firstpoint
                    self.metadata_df.loc[i, "cut_start"] = firstpoint
                    self.metadata_df.loc[i, "stop"] = lastpoint
                    self.metadata_df.loc[i, "fulllength"] = copy_len
                    self.metadata_df.loc[i, "Event duration (us)"] = length

                    # Pad trace to threshold length
                    trace_pad = np.pad(trace, (0, th - len(trace)))
                    self.cut_mem[i] = trace_pad

                    # Stretch trace to uniform length
                    x = np.linspace(0, 1, len(trace))
                    xnew = np.linspace(0, 1, th)
                    trace_stretch = np.interp(xnew, x, trace)
                    self.stretch_mem[i] = trace_stretch

                    # Normalize by DNA level
                    if self.xpeak_DNA and self.xpeak_DNA != 0:
                        self.norm_mem[i] = trace_stretch / (-self.xpeak_DNA)
                    else:
                        self.norm_mem[i] = trace_stretch

                    self.metadata_df.loc[i, "category"] = 0
                else:
                    # Mark as preprocessing problem
                    self.filtered_mem[i] = np.NaN
                    self.cut_mem[i] = np.NaN
                    self.norm_mem[i] = np.NaN
                    self.stretch_mem[i] = np.NaN
                    self.metadata_df.loc[i, "category"] = 12
                    self.cat12_flag = True
            else:
                # Mark as filtered out
                self.filtered_mem[i] = np.NaN
                self.cut_mem[i] = np.NaN
                self.norm_mem[i] = np.NaN
                self.stretch_mem[i] = np.NaN
                self.metadata_df.loc[i, "category"] = 11

            # Update progress dialog
            progress_dialog.setValue(i + 1)
            progress_dialog.setLabelText(f"Processing trace {i + 1}/{self.numfiles}")
            QApplication.processEvents()  # Keep UI responsive

            # Check if user cancelled
            if progress_dialog.wasCanceled():
                print("Pre-processing cancelled by user")
                break

            if (i + 1) % 100 == 0 or (i + 1) == self.numfiles:
                print(f"Processed {i + 1}/{self.numfiles} traces")

        # Close progress dialog
        progress_dialog.close()
        print("Pre-processing completed!")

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

    def calculate_threshold_cutoff(self, trace):
        """Calculate start and stop using threshold-based method (similar to tab4)."""
        # Get parameters from preprocessing dialog settings
        x_start = getattr(self, "threshold_start_x", 275)
        y_thresh_start = getattr(self, "threshold_start_y", -0.005)
        x_min = getattr(self, "threshold_start_xmin", None)
        x_stop = getattr(self, "threshold_stop_x", 0)
        y_thresh_stop = getattr(self, "threshold_stop_y", -0.12)

        # START: walk backward from x_start to 0 (same as tab4)
        i = x_start
        while i >= 0 and i < len(trace):
            if trace[i] > y_thresh_start:
                if x_min is not None and i < x_min:
                    i = x_min
                break
            i -= 1
        start_idx = max(i, 0)

        # STOP: walk backward from len - x_stop - 1 (same as tab4)
        i = len(trace) - x_stop - 1
        while i >= 0:
            if trace[i] < y_thresh_stop:
                break
            i -= 1
        stop_idx = max(i, 0)

        return start_idx, stop_idx

    def get_event_metadata(self):
        """Compute statistics for each trace and store in metadata."""
        self.build_event_statistics()

    def build_event_statistics(self):
        """Build event statistics from processed traces."""
        category_array = self.metadata_df["category"]

        for i, cat in enumerate(category_array):
            if cat not in [11, 12]:  # Skip filtered and problem traces
                if pd.isna(self.metadata_df.loc[i, "Event duration (us)"]):
                    continue

                length = int(self.metadata_df.loc[i, "Event duration (us)"])
                cut_trace = self.cut_mem[i, :length]

                if np.isnan(cut_trace).any():
                    continue

                mean_current = cut_trace.mean()
                peak_current = cut_trace.min()
                ecd = -length * mean_current

                self.metadata_df.loc[i, "Mean event current (nA)"] = mean_current
                self.metadata_df.loc[i, "Peak current value (nA)"] = peak_current
                self.metadata_df.loc[i, "Event charge deficit (fC)"] = ecd

    def write_data_to_hdf(self):
        """Write all processed data to HDF5 file."""
        hf_path = self.parent.hdf_filepath
        if not hf_path:
            self.warning("No HDF file path set. Can't save.")
            return

        try:
            # Write raw traces
            with tb.open_file(hf_path, mode="a") as f:
                # Create trace_data group
                if not hasattr(f.root, "trace_data"):
                    f.create_group("/", "trace_data", "Trace Data")
                trace_data_grp = f.root.trace_data

                # Raw traces subgroup
                if not hasattr(trace_data_grp, "raw_traces"):
                    raw_grp = f.create_group(trace_data_grp, "raw_traces", "Raw Traces")
                else:
                    raw_grp = trace_data_grp.raw_traces

                # Write each raw trace
                for i, arr in enumerate(self.raw_traces_mem):
                    ds_name = f"trace_{i}"
                    if hasattr(raw_grp, ds_name):
                        f.remove_node(raw_grp, ds_name)

                    atom = tb.Atom.from_dtype(arr.dtype)
                    ds = f.create_carray(raw_grp, ds_name, atom, arr.shape)
                    ds[:] = arr

                # Processed traces subgroup
                if not hasattr(trace_data_grp, "processed_traces"):
                    proc_grp = f.create_group(
                        trace_data_grp, "processed_traces", "Processed Traces"
                    )
                else:
                    proc_grp = trace_data_grp.processed_traces

                # Write processed arrays
                def write_2d_array(name, arr):
                    if hasattr(proc_grp, name):
                        f.remove_node(proc_grp, name)

                    atom = tb.Atom.from_dtype(arr.dtype)
                    filters = tb.Filters(complevel=5, complib="zlib")
                    ds = f.create_carray(
                        proc_grp, name, atom, arr.shape, filters=filters
                    )
                    ds[:] = arr

                write_2d_array("filtered_traces", self.filtered_mem)
                write_2d_array("cut_traces", self.cut_mem)
                write_2d_array("normalized_traces", self.norm_mem)
                write_2d_array("stretched_traces", self.stretch_mem)

            # Write metadata
            store = pd.HDFStore(hf_path, mode="a")
            store.put(
                "/trace_metadata/trace_metadata_table",
                self.metadata_df,
                format="table",
                data_columns=True,
            )
            store.close()

            # Write program attributes
            with tb.open_file(hf_path, mode="a") as f:
                if not hasattr(f.root, "program_attributes"):
                    prog_grp = f.create_group(
                        "/", "program_attributes", "Program Metadata"
                    )
                else:
                    prog_grp = f.root.program_attributes

                # Store processing parameters
                prog_grp._v_attrs.processed = True
                prog_grp._v_attrs.numfiles = self.numfiles
                prog_grp._v_attrs.threshold = self.threshold
                prog_grp._v_attrs.sample_rate_khz = self.sample_rate_khz
                prog_grp._v_attrs.xpeak_DNA = self.xpeak_DNA

                if self.file_names:
                    folder = os.path.dirname(self.file_names[0])
                    prog_grp._v_attrs.file_location = folder

                # Store category information
                cat_grp_name = "active_categories"
                if hasattr(prog_grp, cat_grp_name):
                    f.remove_node(prog_grp, cat_grp_name, recursive=True)

                cat_grp = f.create_group(prog_grp, cat_grp_name, "Active Categories")

                categories = {"0": ["Unassigned", True], "11": ["Filtered", False]}
                if self.cat12_flag:
                    categories["12"] = ["Pre-processing problems", False]

                for cat_id, cat_properties in categories.items():
                    sub_grp = f.create_group(
                        cat_grp, f"cat_{cat_id}", f"Category {cat_id}"
                    )
                    sub_grp._v_attrs.display_name = f"{cat_id}: {cat_properties[0]}"
                    sub_grp._v_attrs.active = cat_properties[1]

            print("Data successfully written to HDF.")
            self.parent.unlock_tabs()

        except Exception as e:
            self.warning(f"Failed to write data to HDF: {e}")

    def import_hdf_data(self):
        """Import data from existing HDF file and recreate plots."""
        hf_path = self.parent.hdf_filepath
        if not hf_path or not os.path.exists(hf_path):
            return

        try:
            # Read program attributes
            with tb.open_file(hf_path, mode="r") as f:
                if hasattr(f.root, "program_attributes"):
                    pa = f.root.program_attributes._v_attrs

                    if hasattr(pa, "threshold"):
                        self.threshold = pa.threshold
                    if hasattr(pa, "sample_rate_khz"):
                        self.sample_rate_khz = pa.sample_rate_khz
                    if hasattr(pa, "xpeak_DNA"):
                        self.xpeak_DNA = pa.xpeak_DNA
                    if hasattr(pa, "numfiles"):
                        self.numfiles = pa.numfiles
                    if hasattr(pa, "file_location"):
                        self.datapath = pa.file_location
                        self.parent.datapath = pa.file_location

                # Read raw traces
                self.raw_traces_mem.clear()
                self.rawfilelengths.clear()

                if hasattr(f.root, "trace_data") and hasattr(
                    f.root.trace_data, "raw_traces"
                ):
                    raw_grp = f.root.trace_data.raw_traces
                    trace_nodes = raw_grp._f_list_nodes()

                    for node in sorted(
                        trace_nodes, key=lambda x: int(x._v_name.split("_")[1])
                    ):
                        arr = node[:]
                        self.raw_traces_mem.append(arr)
                        self.rawfilelengths.append(len(arr))
                    self.filtered_mem = np.zeros(1)

            # Read metadata
            store = pd.HDFStore(hf_path, mode="r")
            if "/trace_metadata/trace_metadata_table" in store:
                self.metadata_df = store["/trace_metadata/trace_metadata_table"]
            store.close()

            # Update UI
            self.btn_threshold.setText(
                f"Event duration limit: {self.threshold}\n(click to change)"
            )
            self.btn_dna_level.setText(
                f"DNA Level (I0): {self.xpeak_DNA}\n(click to change)"
            )

            # Recreate plots
            if self.rawfilelengths:
                self.data_loaded = True
                self.plot_duration_histogram()
                self.plot_allpoints_histogram()

                # Add DNA level line if available
                if self.xpeak_DNA is not None:
                    self.detect_dna_peak(self.xpeak_DNA)

                print("HDF data imported successfully into Tab1.")
                self.parent.unlock_tabs()

        except Exception as e:
            print(f"Failed to import HDF data: {e}")

    def calculate_timestamps(self):
        """Calculate timestamps from event statistics file."""
        if hasattr(self, "datapath"):
            filepath = self.datapath + "/Event statistics.dat"
        else:
            filepath, _ = QFileDialog.getOpenFileName(
                None, "Open .dat file", "", "dat files (*.dat)"
            )
            if not filepath:
                return

        try:
            data = pd.read_csv(filepath, sep="\t", header=0)
            key_t = "Time in file/s"
            key_n = "File number"

            if key_t in data.keys() and key_n in data.keys():
                if len(data[key_t]) != self.numfiles:
                    self.warning(
                        f"Data dimensions mismatch.\nlength_data={self.numfiles}, "
                        f"length_stat={len(data[key_t])}"
                    )
                    return

                timestamps = np.zeros(self.numfiles)
                standardlength = 3
                self.fulltracelength = standardlength * self.sample_rate_khz / 1000

                for n in range(len(data[key_t])):
                    timestamps[n] = data[key_t][n] + self.fulltracelength * (
                        data[key_n][n] - 1
                    )

                self.metadata_df["Timestamps"] = timestamps
                self.timestamps = timestamps
                self.parent.save_hdf()
                self.plot_timestamps()
                print("Timestamps calculated and stored.")

        except Exception as e:
            self.warning(f"Failed to calculate timestamps: {e}")

    def calculate_timestampsdirect(self):
        """Load timestamps directly from event statistics."""
        if hasattr(self, "datapath"):
            filepath = self.datapath + "/Event statistics.dat"
        else:
            filepath, _ = QFileDialog.getOpenFileName(
                None, "Open .dat file", "", "dat files (*.dat)"
            )
            if not filepath:
                return

        try:
            data = pd.read_csv(filepath, sep="\t", header=0)
            self.timestamps = data["Event timestamp (s)"]
            self.metadata_df["Timestamps"] = self.timestamps
            self.parent.save_hdf()
            self.plot_timestamps()
            print("Timestamps loaded directly.")

        except Exception as e:
            self.warning(f"Failed to load timestamps: {e}")

    def plot_timestamps(self):
        """Plot distribution of times between events."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 1, figsize=(7, 7))
        ax.set_title("Distribution of times between events")

        timediffs = np.diff(self.timestamps).tolist()
        rangemax = np.percentile(timediffs, 95)

        ax.set_xlabel("Time (s)")
        ax.set_xlim(0, rangemax)
        ax.hist(timediffs, range=(0, rangemax))
        fig.show()

    def run_denoising(self):
        """Launch denoising dialog."""
        dialog = denoise.DenoisingDialog(self)
        if dialog.exec():
            print("Denoising completed.")

    def warning(self, msg):
        """Display warning message."""
        print("Warning:", msg)
        QMessageBox.warning(None, "Warning", msg)
