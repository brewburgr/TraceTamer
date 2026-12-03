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
import importlib.util
import numpy as np
import pandas as pd
import tables as tb
import os
from collections import deque
from datetime import datetime
from dataclasses import dataclass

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
    QStackedWidget,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction
import scipy
from scipy.signal import butter, bessel, filtfilt


import pyqtgraph as pg

import pyqtgraph.exporters


def apply_lowpass(b, a, trace):
    """Low-pass `trace` with zero phase, filtering forwards and then back.

    filtfilt rather than lfilter. A single causal pass starts the filter from
    rest, so the opening samples of a trace climb up from zero and read as a
    deep blockade -- detected as an event at the very start of every file --
    and it delays the whole signal by the filter's group delay, which shifts
    every event boundary downstream of it. Running back over the trace cancels
    both. The cost is that the response is applied twice, so the roll-off is
    twice as steep as the chosen order suggests and the -3 dB point sits a
    little below the cutoff asked for.
    """
    trace = np.asarray(trace, dtype=float)
    if trace.size < 2:
        return trace.copy()
    # filtfilt extends the ends before filtering, and cannot extend them by
    # more than the trace holds.
    padlen = min(3 * max(len(a), len(b)), trace.size - 1)
    return filtfilt(b, a, trace, padlen=padlen)


def available_filter_methods():
    """Return denoisers in preferred order, omitting unavailable optional ones."""
    methods = ["Bessel", "Butterworth"]
    if importlib.util.find_spec("pywt") is not None:
        methods.insert(0, "Stationary wavelet")
    return methods


@dataclass(frozen=True)
class TraceDenoiser:
    """The same filters used by the denoising dialog, for a full recording."""

    method: str
    cutoff_khz: float = 50
    order: int = 5
    wavelet: str = "bior1.5"
    level: int = 4
    threshold_mode: str = "garrote"

    def __call__(self, trace, time_increment):
        if self.method == "Stationary wavelet":
            return stationary_wavelet_denoise(
                trace, wavelet=self.wavelet, level=self.level,
                threshold_mode=self.threshold_mode,
            )
        sample_rate = 1.0 / time_increment
        cutoff = self.cutoff_khz * 1000
        if not np.isfinite(cutoff) or not 0 < cutoff < sample_rate / 2:
            raise ValueError("Denoising cutoff must be positive and below half the sample rate of the signal being filtered.")
        if not 1 <= self.order <= 40:
            raise ValueError("Denoising order must be between 1 and 40.")
        designer = {"Bessel": bessel, "Butterworth": butter}[self.method]
        b, a = designer(self.order, cutoff, btype="low", analog=False, fs=sample_rate)
        return apply_lowpass(b, a, trace)


def stationary_wavelet_denoise(
    trace, wavelet="bior1.5", level=5, threshold_mode="garrote"
):
    try:
        import pywt
    except ImportError:
        text = (
            "The 'pywt' package is required for stationary wavelet denoising. "
            "Please install it using 'pip install PyWavelets'."
        )
        QMessageBox.warning(None, "Warning", text)
        raise ImportError(text)
    """Apply the SWT/LDT denoising procedure described by Shekar et al."""
    data = np.asarray(trace, dtype=np.float64)
    if data.ndim != 1:
        raise ValueError("Stationary wavelet denoising requires a 1D trace.")
    if data.size == 0:
        return data.copy()
    if level < 1:
        raise ValueError("The SWT decomposition level must be at least 1.")

    # SWT requires a length divisible by 2**level. Reflect padding avoids
    # introducing a flat or zero-valued artificial edge into short events.
    block_size = 2**level
    padded_length = ((data.size + block_size - 1) // block_size) * block_size
    total_padding = padded_length - data.size
    pad_left = total_padding // 2
    pad_right = total_padding - pad_left
    pad_mode = "reflect" if data.size > 1 else "edge"
    padded = np.pad(data, (pad_left, pad_right), mode=pad_mode)

    coefficients = pywt.swt(padded, wavelet, level=level)
    thresholded = []
    for approximation, detail in coefficients:
        # Level-dependent threshold (LDT): estimate sigma with MAD, then
        # lambda_j = sigma_j * sqrt(2 ln(N_j)); SWT has N_j = N.
        sigma = np.median(np.abs(detail - np.mean(detail))) / 0.6745
        threshold = sigma * np.sqrt(2.0 * np.log(detail.size))
        if threshold <= np.finfo(np.float64).eps:
            filtered_detail = detail.copy()
        else:
            filtered_detail = pywt.threshold(detail, threshold, mode=threshold_mode)
        thresholded.append((approximation, filtered_detail))

    reconstructed = pywt.iswt(thresholded, wavelet)
    return reconstructed[pad_left : pad_left + data.size]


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
                    # see if data is loaded, and if not, load the raw traces from the parent
                    if (
                        not hasattr(self.parent, "raw_traces_mem")
                        or len(self.parent.raw_traces_mem) == 0
                    ):
                        raw_traces_dict = self.parent.parent.load_raw_traces()
                        trace_names = sorted(
                            raw_traces_dict,
                            key=lambda name: int(name.rsplit("_", 1)[1]),
                        )
                        self.parent.raw_traces_mem = [
                            raw_traces_dict[name] for name in trace_names
                        ]
                    self.is_processed = True
                except Exception as e:
                    self.warning(
                        f"Data not processed, denoised traces will be overwritten by preprocessing. \n Error: {e}"
                    )
                    self.is_processed = False
                self.traces = [
                    arr.copy() if hasattr(arr, "copy") else arr
                    for arr in self.parent.raw_traces_mem
                ]
                self.trace_indices = list(range(len(self.traces)))
                self.check_processed = True
        self.load_data()
        self.plot_trace()
        self.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

    def load_data(self):
        """self.metadata_df = self.parent.load_metadata_df()"""
        self.trace = self.traces[self.trace_idx].copy()
        self.trace_denoised = False
        filter_name = self.filter_dropdown.currentText()
        if filter_name in ("Bessel", "Butterworth"):
            try:
                sample_freq_khz = self.parent.sample_rate_khz
            except:
                self.warning("Sample rate not found.")
            self.trace_denoised = True
            self.trace = TraceDenoiser(
                filter_name, cutoff_khz=self.freq_slider.value(), order=self.order_slider.value(),
            )(self.trace, 1.0 / (sample_freq_khz * 1000))
        elif self.filter_dropdown.currentText() == "Stationary wavelet":
            self.trace_denoised = True
            self.trace = TraceDenoiser(
                filter_name,
                wavelet=self.wavelet_dropdown.currentText(),
                level=self.swt_level_slider.value(),
                threshold_mode=self.swt_threshold_dropdown.currentData(),
            )(self.trace, None)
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
        self.filter_dropdown.addItems(available_filter_methods())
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

        # Optional 2D outputs for Tab2
        extra_row = QHBoxLayout()
        self.chk_save_length_filtered = QCheckBox("Save length-filtered traces")
        self.chk_save_length_filtered.setChecked(True)
        extra_row.addWidget(self.chk_save_length_filtered)

        self.chk_save_stretched_filtered = QCheckBox(
            "Save stretched length-filtered traces"
        )
        self.chk_save_stretched_filtered.setChecked(False)
        extra_row.addWidget(self.chk_save_stretched_filtered)
        self.layout.addLayout(extra_row)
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
        self.bottom_row_stack = QStackedWidget(self)
        self.layout.addWidget(self.bottom_row_stack)
        self.bottom_row_for_stationary_wavelet()
        self.bottom_row_for_bessel_butterworth()
        self.bottom_row_stack.setCurrentIndex(0)

    def bottom_row_for_bessel_butterworth(self):
        page = QWidget(self.bottom_row_stack)
        bottom_row = QHBoxLayout(page)
        bottom_row.setContentsMargins(0, 0, 0, 0)
        bottom_row.setSpacing(20)

        # Cutoff-frequency controls
        freq_layout = QVBoxLayout()

        self.freq_slider = QSlider(Qt.Orientation.Horizontal)
        self.freq_slider.setRange(1, 200)
        self.freq_slider.setSingleStep(10)
        self.freq_slider.setTickInterval(10)
        self.freq_slider.setTickPosition(QSlider.TickPosition.TicksAbove)
        self.freq_slider.setValue(50)
        self.freq_slider.valueChanged.connect(self.freq_update)

        self.freq_label = QLabel("Cutoff frequency: 50 kHz")

        freq_layout.addWidget(self.freq_slider)
        freq_layout.addWidget(self.freq_label)

        bottom_row.addLayout(freq_layout)

        # Filter-order controls
        order_layout = QVBoxLayout()

        self.order_slider = QSlider(Qt.Orientation.Horizontal)
        self.order_slider.setRange(1, 40)
        self.order_slider.setSingleStep(1)
        self.order_slider.setTickInterval(1)
        self.order_slider.setTickPosition(QSlider.TickPosition.TicksAbove)
        self.order_slider.setValue(5)
        self.order_slider.valueChanged.connect(self.order_update)

        self.order_label = QLabel("Order: 5")

        order_layout.addWidget(self.order_slider)
        order_layout.addWidget(self.order_label)

        bottom_row.addLayout(order_layout)
        self.bottom_row_stack.addWidget(page)

    def bottom_row_for_stationary_wavelet(self):
        page = QWidget(self.bottom_row_stack)
        bottom_row = QHBoxLayout(page)
        bottom_row.setContentsMargins(0, 0, 0, 0)
        bottom_row.setSpacing(20)

        bottom_row.addWidget(QLabel("SWT wavelet:"))

        self.wavelet_dropdown = QComboBox()
        self.wavelet_dropdown.addItems(["bior1.5"])
        self.wavelet_dropdown.currentIndexChanged.connect(self.on_type_change)
        bottom_row.addWidget(self.wavelet_dropdown)

        bottom_row.addWidget(QLabel("Decomposition level:"))

        self.swt_level_slider = QSlider(Qt.Orientation.Horizontal)
        self.swt_level_slider.setRange(1, 12)
        self.swt_level_slider.setSingleStep(1)
        self.swt_level_slider.setValue(4)
        self.swt_level_slider.setTickInterval(1)
        self.swt_level_slider.setTickPosition(QSlider.TickPosition.TicksAbove)
        self.swt_level_slider.valueChanged.connect(self.swt_level_update)
        bottom_row.addWidget(self.swt_level_slider)

        self.swt_level_label = QLabel("4")
        bottom_row.addWidget(self.swt_level_label)

        bottom_row.addWidget(QLabel("Threshold:"))

        self.swt_threshold_dropdown = QComboBox()
        self.swt_threshold_dropdown.addItem("Garrote (nanopore)", "garrote")
        self.swt_threshold_dropdown.addItem("Hard (ion channel)", "hard")
        self.swt_threshold_dropdown.addItem("Soft", "soft")
        self.swt_threshold_dropdown.currentIndexChanged.connect(self.on_type_change)
        bottom_row.addWidget(self.swt_threshold_dropdown)
        self.bottom_row_stack.addWidget(page)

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
        is_wavelet = self.filter_dropdown.currentText() == "Stationary wavelet"
        self.bottom_row_stack.setCurrentIndex(0 if is_wavelet else 1)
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

    def swt_level_update(self, value):
        self.swt_level_label.setText(str(value))
        self.re_init(self.trace_idx)

    def on_save(self):
        suffix = 1
        if self.trace_denoised == False:
            return
        if self.is_processed == True:
            hdf_path = self.parent.parent.hdf_filepath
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
        filter_name = self.filter_dropdown.currentText()
        if filter_name == "Bessel":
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
        elif filter_name == "Butterworth":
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
        self.denoised_arr = []
        for arr in self.traces:
            if arr is None:
                self.denoised_arr.append(None)
                continue
            try:
                if filter_name == "Stationary wavelet":
                    denoised = stationary_wavelet_denoise(
                        arr,
                        wavelet=self.wavelet_dropdown.currentText(),
                        level=self.swt_level_slider.value(),
                        threshold_mode=self.swt_threshold_dropdown.currentData(),
                    )
                else:
                    denoised = apply_lowpass(b, a, arr)
                self.denoised_arr.append(denoised)
            except Exception as error:
                self.warning(f"Trace unable to be denoised: {error}")
                self.denoised_arr.append(arr.copy() if hasattr(arr, "copy") else arr)

        length_filtered_arr = None
        stretched_length_filtered_arr = None
        if (
            self.chk_save_length_filtered.isChecked()
            or self.chk_save_stretched_filtered.isChecked()
        ):
            target_length = int(
                getattr(
                    self.parent, "threshold", max(len(arr) for arr in self.denoised_arr)
                )
            )
            length_filtered_arr = np.full(
                (len(self.denoised_arr), target_length), np.nan, dtype=np.float32
            )
            stretched_length_filtered_arr = np.full(
                (len(self.denoised_arr), target_length), np.nan, dtype=np.float32
            )
            for i, arr in enumerate(self.denoised_arr):
                if arr is None or len(arr) == 0:
                    continue
                copy_len = min(len(arr), target_length)
                if self.chk_save_length_filtered.isChecked():
                    length_filtered_arr[i, :copy_len] = arr[:copy_len]
                    length_filtered_arr[i, copy_len:] = np.zeros(
                        target_length - copy_len, dtype=np.float32
                    )
                if self.chk_save_stretched_filtered.isChecked() and len(arr) > 1:
                    stretched_length_filtered_arr[i] = np.interp(
                        np.linspace(0, 1, target_length),
                        np.linspace(0, 1, len(arr)),
                        arr,
                    ).astype(np.float32)
        #
        # 2) Write traces to HDF5 file
        #
        if self.is_processed == False:
            self.warning(
                "Data not preprocessed - please process first to create hdf file"
            )
            self.close()
            return
        else:
            if hasattr(self.parent, "hf_path"):
                hdf_path = self.parent.hf_path
            else:
                try:
                    hdf_path = self.parent.parent.hdf_filepath
                except:
                    self.warning("No HDF5 filepath found.")
                    self.close()
                    return

        # Step 1: denoised traces
        with self.parent.parent.hdf_update(protected=False), tb.open_file(hdf_path, mode="a") as f:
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
            if f"{name}" in denoised_supergrp:
                denoised_subgrp = denoised_supergrp._f_get_child(name)
            else:
                denoised_subgrp = f.create_group(
                    denoised_supergrp, f"{name}", f"{name}"
                )

            # Write each as trace_i
            for i, arr in enumerate(self.denoised_arr):
                ds_name = f"trace_{i}"
                if hasattr(denoised_subgrp, ds_name):
                    f.remove_node(denoised_subgrp, ds_name)
                try:
                    shape_ = arr.shape
                    atom_ = tb.Atom.from_dtype(arr.dtype)
                    ds_ = f.create_carray(denoised_subgrp, ds_name, atom_, shape_)
                    ds_[:] = arr
                except Exception as e:
                    if self.parent.parent.hdf_session:
                        self.parent.parent.hdf_session.uncertain = True
                    self.warning(
                        f"Error occurred while creating carray for trace {i}: {e}. \n Continuing with next trace."
                    )

            # Create or refresh the metadata subgroup
            if hasattr(denoised_subgrp, "denoising_attributes"):
                denoise_att_grp = denoised_subgrp.denoising_attributes
            else:
                denoise_att_grp = f.create_group(
                    denoised_subgrp, "denoising_attributes", "Denoising Attributes"
                )
            denoise_att_grp._v_attrs.filterorder = self.order_slider.value()
            denoise_att_grp._v_attrs.filtercutoffkhz = self.freq_slider.value()
            denoise_att_grp._v_attrs.filtertype = self.filter_dropdown.currentText()
            if filter_name == "Stationary wavelet":
                denoise_att_grp._v_attrs.wavelet = self.wavelet_dropdown.currentText()
                denoise_att_grp._v_attrs.decompositionlevel = (
                    self.swt_level_slider.value()
                )
                denoise_att_grp._v_attrs.thresholdscheme = (
                    self.swt_threshold_dropdown.currentData()
                )
            if (
                length_filtered_arr is not None
                and self.chk_save_length_filtered.isChecked()
            ):
                self._write_2d_dataset(
                    f,
                    denoised_subgrp,
                    "length_filtered_traces",
                    length_filtered_arr,
                )
            if (
                stretched_length_filtered_arr is not None
                and self.chk_save_stretched_filtered.isChecked()
            ):
                self._write_2d_dataset(
                    f,
                    denoised_subgrp,
                    "stretched_length_filtered_traces",
                    stretched_length_filtered_arr,
                )

    def _write_2d_dataset(self, h5file, group, dataset_name, data):
        """Write a 2D array into /trace_data/processed_traces as a compressed carray."""
        if hasattr(group, dataset_name):
            h5file.remove_node(group, dataset_name)

        atom = tb.Atom.from_dtype(data.dtype)
        filters = tb.Filters(complevel=5, complib="zlib")
        ds = h5file.create_carray(
            group, dataset_name, atom, data.shape, filters=filters
        )
        ds[:] = data

    def warning(self, msg):
        print("Warning:", msg)
        QMessageBox.warning(None, "Warning", msg)
