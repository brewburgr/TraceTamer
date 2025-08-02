# Standard Library Imports
import inspect
import numpy as np
import pandas as pd
import tables as tb
import os
from collections import deque
from datetime import datetime

from PyQt6.QtWidgets import (
    QDialog,
    QFormLayout,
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
    QSlider,
    QInputDialog,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction
import scipy
from scipy.signal import butter, bessel, lfilter

import pyqtgraph as pg

import pyqtgraph.exporters


class CustomViewBox(pg.ViewBox):
    """
    A custom ViewBox so we can intercept all mouse clicks.
    We hold a reference to the MainWindow to call `stop_dragging()`.
    """

    def __init__(self, main_window, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.main_window = main_window


class DenoisingDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        # ---------------------
        # 1) Load the Data
        # ---------------------
        self.init_gui()
        self.check_processed = False
        self.re_init(initial_init=True, trace_idx=0)

    def re_init(self, initial_init=False, trace_idx=None):
        if trace_idx is not None:
            self.trace_idx = trace_idx
        if initial_init:
            if not self.parent.data_loaded:
                self.warning("No data loaded yet.")
                return
            if self.check_processed == False:
                try:
                    hasfiltered = len(self.parent.filtered_mem)
                    self.is_processed = True
                except:
                    self.warning(
                        "Data not processed, denoised traces will be overwritten by preprocessing."
                    )
                    self.is_processed = False
                self.traces = self.parent.raw_traces_mem
                self.trace_indices = list(range(len(self.traces)))
                self.check_processed = True
        self.load_data()
        self.plot_trace()
        self.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

    def load_data(self):
        """self.metadata_df = self.parent.load_metadata_df()"""
        self.trace = self.traces[self.trace_idx].copy()
        self.trace_denoised = False
        if self.filter_dropdown.currentText() == "Bessel":
            try:
                sample_freq_khz = self.parent.sample_rate_khz
            except:
                self.warning("Sample rate not found.")
            self.trace_denoised = True
            b, a = bessel(
                self.order_slider.value(),
                self.freq_slider.value() * 1000,
                btype="low",
                analog=False,
                fs=sample_freq_khz * 1000,
            )
            self.trace = lfilter(b, a, self.trace)
        elif self.filter_dropdown.currentText() == "Butterworth":
            try:
                sample_freq_khz = self.parent.sample_rate_khz
            except:
                self.warning("Sample rate not found.")
            self.trace_denoised = True
            b, a = butter(
                self.order_slider.value(),
                self.freq_slider.value() * 1000,
                btype="low",
                analog=False,
                fs=sample_freq_khz * 1000,
            )
            self.trace = lfilter(b, a, self.trace)
        self.x = list(range(len(self.trace)))
        self.y = self.trace
        """if self.metadata_df is None or len(self.metadata_df) == 0:
            self.warning("No valid metadata found; cannot initialize denoising.")
            self.initialized = False
            return"""

    def init_gui(self):
        # Main vertical layout for everything
        self.layout = QVBoxLayout(self)
        #
        # --------------------------
        #  TOP ROW (Navigation)
        # --------------------------
        top_row = QHBoxLayout()
        self.layout.addLayout(top_row)

        # 1) Dropdown: Select filter
        self.filter_dropdown = QComboBox()
        self.filter_dropdown.addItems(["No filter", "Bessel", "Butterworth"])
        self.filter_dropdown.currentIndexChanged.connect(self.on_type_change)
        top_row.addWidget(self.filter_dropdown)

        # 2) Button: Previous trace
        self.btn_back = QPushButton("(<-/Q) Prev")
        self.btn_back.clicked.connect(self.on_prev_trace)
        top_row.addWidget(self.btn_back)

        # 3) Button: Next trace
        self.btn_forward = QPushButton("Next (->/E)")
        self.btn_forward.clicked.connect(self.on_next_trace)
        top_row.addWidget(self.btn_forward)

        # 4) Button: Save denoised events
        self.btn_save = QPushButton("Save filter")
        self.btn_save.clicked.connect(self.on_save)
        top_row.addWidget(self.btn_save)

        #
        # --------------------------
        #  PLOT AREA
        # --------------------------
        self.custom_vb = CustomViewBox(main_window=self)
        self.plot_item = pg.PlotItem(viewBox=self.custom_vb)
        self.plot_widget = pg.PlotWidget(plotItem=self.plot_item)
        self.plot_widget.setBackground("w")
        self.layout.addWidget(self.plot_widget)

        #
        # --------------------------
        #  BOTTOM ROW (Filter parameters)
        # --------------------------
        bottom_row = QHBoxLayout()
        self.layout.addLayout(bottom_row)

        # 1) Slider: Cutoff frequency
        freq_layout = QFormLayout()
        self.freq_slider = QSlider(Qt.Orientation.Horizontal)
        self.freq_slider.setRange(1, 200)  # In kHz
        self.freq_slider.setSingleStep(10)
        self.freq_slider.setTickInterval(10)
        self.freq_slider.setTickPosition(QSlider.TickPosition.TicksAbove)
        self.freq_slider.setValue(50)
        self.freq_slider.valueChanged.connect(self.freq_update)

        freq_layout.addRow(self.freq_slider)

        # 2) Label for cuttoff slider
        self.freq_label = QLabel("Cutoff frequency: 50 kHz", self)
        freq_layout.addRow(self.freq_label)
        bottom_row.addLayout(freq_layout)

        # 3) Slider: Order
        order_layout = QFormLayout()
        self.order_slider = QSlider(Qt.Orientation.Horizontal)
        self.order_slider.setRange(1, 40)
        self.order_slider.setSingleStep(1)
        self.order_slider.setTickPosition(QSlider.TickPosition.TicksAbove)
        self.order_slider.setValue(5)
        self.order_slider.valueChanged.connect(self.order_update)

        order_layout.addRow(self.order_slider)

        # 4) Label for order slider
        self.order_label = QLabel("Order: 5", self)
        order_layout.addRow(self.order_label)
        bottom_row.addLayout(order_layout)

    def plot_trace(self, autorange=True):
        #
        # ---------------------
        #  Create PlotWidget
        # ---------------------
        # clear plot_items
        self.plot_item.clear()

        # put ID of trace in title
        self.plot_item.setTitle(f"Trace {self.trace_idx+1}")

        # Create the scatter item
        self.scatter_plot = pg.ScatterPlotItem()
        self.scatter_plot.setSymbol("o")
        self.scatter_plot.setSize(12)
        # We'll set color individually in update_marker_positions
        self.plot_item.addItem(self.scatter_plot)
        if hasattr(self, "data_list"):
            self.scatter_plot.setData(self.data_list)

        self.plot_item.plot(self.x, self.y, pen="k")
        if autorange:
            self.do_autorange()

    def do_autorange(self):
        # get largest values of plot
        x_max = max(self.x)
        x_min = min(self.x)
        y_max = max(self.y)
        y_min = min(self.y)
        diff_x = x_max - x_min
        diff_y = y_max - y_min
        self.plot_item.setXRange(x_min - 0.1 * diff_x, x_max + 0.1 * diff_x)
        self.plot_item.setYRange(y_min - 0.1 * diff_y, y_max + 0.1 * diff_y)

    def keyPressEvent(self, event):
        # If user presses one of the keys for the buttons
        if event.key() == Qt.Key.Key_Right or event.key() == Qt.Key.Key_E:
            self.on_next_trace()
            event.accept()
        elif event.key() == Qt.Key.Key_Left or event.key() == Qt.Key.Key_Q:
            self.on_prev_trace()
            event.accept()
        elif event.key() == Qt.Key.Key_V:
            self.do_autorange()
            event.accept()

    def on_type_change(self):
        """
        Update the plot based on the selected filter.
        """
        self.re_init(self.trace_idx)

    def on_prev_trace(self):
        """
        Decrease trace_idx.
        Then call re_init(new_idx) to load the new trace.
        If check_auto_update is checked, call on_update_df() first (or after).
        """
        # find the previous trace index based on where it is in self.trace_indices
        if self.trace_idx in self.trace_indices:
            pos = self.trace_indices.index(self.trace_idx)
            if pos > 0:
                self.trace_idx = self.trace_indices[pos - 1]
            else:
                self.trace_idx = self.trace_indices[-1]
        else:
            self.trace_idx = self.trace_indices[0]
        self.re_init(self.trace_idx)

    def on_next_trace(self):
        """
        Increase trace_idx similarly, check combo_select, etc.
        """
        # find the previous trace index based on where it is in self.trace_indices
        if self.trace_idx in self.trace_indices:
            pos = self.trace_indices.index(self.trace_idx)
            if pos == len(self.trace_indices) - 1:
                self.trace_idx = self.trace_indices[0]
            else:
                self.trace_idx = self.trace_indices[pos + 1]
        else:
            self.trace_idx = self.trace_indices[0]
        self.re_init(self.trace_idx)

    def freq_update(self, value):
        self.freq_label.setText(f"Cutoff frequency: {value} kHz")
        self.re_init(self.trace_idx)

    def order_update(self, value):
        self.order_label.setText(f"Order: {value}")
        self.re_init(self.trace_idx)

    def on_save(self):
        suffix = 1
        if self.trace_denoised == False:
            return
        if self.is_processed == True:
            hdf_path = self.parent.hf_path
            with tb.open_file(hdf_path, mode="r") as f:
                if hasattr(f.root.trace_data, "denoised_traces"):
                    denoised_supergrp = f.root.trace_data.denoised_traces
                    while hasattr(denoised_supergrp, f"denoised_traces_{suffix}"):
                        suffix += 1

        # ask simple dialog if changes should be saved
        current_text = f"denoised_traces_{suffix}"
        name, ok = QInputDialog.getText(
            None,
            "Save the filter and denoise events?",
            "Enter array name:",
            text=current_text,
        )

        if not ok or not name:
            self.warning("Denoising cancelled.")
            return
        self.save_and_denoise(name)

    def save_and_denoise(self, name):
        #
        # 1) Denoise traces
        #
        if self.filter_dropdown.currentText() == "Bessel":
            try:
                sample_freq_khz = self.parent.sample_rate_khz
            except:
                self.warning("Sample rate not found.")
            b, a = bessel(
                self.order_slider.value(),
                self.freq_slider.value() * 1000,
                btype="low",
                analog=False,
                fs=sample_freq_khz * 1000,
            )
        elif self.filter_dropdown.currentText() == "Butterworth":
            try:
                sample_freq_khz = self.parent.sample_rate_khz
            except:
                self.warning("Sample rate not found.")
            b, a = butter(
                self.order_slider.value(),
                self.freq_slider.value() * 1000,
                btype="low",
                analog=False,
                fs=sample_freq_khz * 1000,
            )
        self.denoised_arr = self.traces
        for i, arr in enumerate(self.traces):
            if self.traces[i] is not np.NaN:
                try:
                    self.denoised_arr[i] = lfilter(b, a, self.traces[i])
                except:
                    self.warning("Trace unable to be denoised.")
        #
        # 2) Write traces to HDF5 file
        #
        folder = self.parent.datapath
        if self.is_processed == False:
            self.create_hdf(folder)
            hdf_path = self.hf_path

        else:
            hdf_path = self.parent.hf_path

        # Step 1: denoised traces
        with tb.open_file(hdf_path, mode="a") as f:
            if not hasattr(f.root, "trace_data"):
                f.create_group("/", "trace_data", "Trace Data")
            trace_data_grp = f.root.trace_data

            # denoised_traces supergroup
            if not hasattr(trace_data_grp, "denoised_traces"):
                denoised_supergrp = f.create_group(
                    trace_data_grp, "denoised_traces", "Denoised Traces"
                )
            else:
                denoised_supergrp = trace_data_grp.denoised_traces

            # denoised_traces subgroup

            if f"{name}" not in denoised_supergrp:
                denoised_subgrp = f.create_group(
                    denoised_supergrp, f"{name}", f"{name}"
                )

                # Write each as trace_i
                for i, arr in enumerate(self.denoised_arr):
                    ds_name = f"trace_{i}"
                    if hasattr(denoised_subgrp, ds_name):
                        f.remove_node(denoised_subgrp, ds_name)
                    shape_ = arr.shape
                    atom_ = tb.Atom.from_dtype(arr.dtype)
                    ds_ = f.create_carray(denoised_subgrp, ds_name, atom_, shape_)
                    ds_[:] = arr
            else:
                self.warning(
                    "Unable to save denoised traces. Please choose a differet name."
                )

        # Step 2: denoising attributes
        with tb.open_file(hdf_path, mode="a") as f:
            if not hasattr(f.root, "denoising_attributes"):
                denoiseatt_supergrp = f.create_group(
                    "/", "denoising_attributes", "Denoising Attributes"
                )
            else:
                denoiseatt_supergrp = f.root.denoising_attributes

            if f"{name}" not in denoiseatt_supergrp:
                denoiseatt_subgrp = f.create_group(
                    denoiseatt_supergrp, f"{name}", f"{name} attributes"
                )

                denoiseatt_subgrp._v_attrs.filtertype = (
                    self.filter_dropdown.currentText()
                )
                denoiseatt_subgrp._v_attrs.filterorder = self.order_slider.value()
                denoiseatt_subgrp._v_attrs.filtercutoffkhz = self.freq_slider.value()

    def create_hdf(self, folder=None, custom_path=None):
        """Creates a new HDF5 file with PyTables."""
        if custom_path:
            final_name = custom_path
            folder = os.path.dirname(custom_path)
        else:
            date_str = datetime.now().strftime("%d%b%y")
            base_name = f"Analysis_{date_str}"
            final_name = base_name + ".h5"

            suffix = 0
            while os.path.exists(final_name):
                suffix += 1
                final_name = f"{base_name}_{suffix}.h5"
            if folder:
                final_name = os.path.join(folder, final_name)
        with tb.open_file(final_name, mode="w") as f:
            f.create_group("/", "trace_data", "Trace Data")
            f.create_group("/", "trace_metadata", "Trace Metadata")
            f.create_group("/", "peak_data", "Peak Data")
            grp4 = f.create_group("/", "program_attributes", "Program Metadata")
            grp4._v_attrs.savepath = folder
            grp4._v_attrs.CreationDate = datetime.now().isoformat()
            grp4._v_attrs.processed = False

        self.hf_path = final_name

    def warning(self, msg):
        print("Warning:", msg)
        QMessageBox.warning(None, "Warning", msg)
