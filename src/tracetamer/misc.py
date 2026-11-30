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

import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
import pickle
from PyQt6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QLineEdit,
    QLabel,
    QPushButton,
    QHBoxLayout,
    QCheckBox,
)
from PyQt6 import QtCore
from matplotlib.widgets import Button, Rectangle
import tables as tb


# Class to create and manage a progress bar
class ProgressBar:
    def __init__(self, ax, max_val):
        self.ax = ax
        self.max_val = max_val
        self.progress = 0
        self.bar = Rectangle((0, 0), 0, 1, color="blue")
        self.ax.add_patch(self.bar)
        self.ax.set_xlim(0, max_val)
        self.ax.set_ylim(0, 1)
        self.ax.axis("off")

    def update(self, progress):
        self.progress = progress
        self.bar.set_width(progress)
        self.ax.figure.canvas.draw()


# Define root directory for saving figures
root = "D:/OneDrive - Cambridge/OneDrive - University of Cambridge/Usb_stick/Code"


# Function to save figures in multiple formats
def save_fig(name, fig_object=None, folder="figures"):
    """
    Saves svg, png and reaccessible
    """
    dir = root + "/" + folder + "/"
    Path(dir).mkdir(parents=True, exist_ok=True)
    if fig_object is None:
        print(
            "No figure object given, please put plt.figure before where you started figure or provide fig"
        )
    else:
        fig_object.savefig(root + "/" + folder + "/" + name + ".png", dpi=300)
        fig_object.savefig(root + "/" + folder + "/" + name + ".svg")
        fig_object.savefig(root + "/" + folder + "/" + name + ".pdf")
        pickle.dump(
            fig_object, open(root + "/" + folder + "/" + name + ".pickle", "wb")
        )


# Function to load saved figures
def load_fig(name, folder="figures"):
    """
    Loads a figure from the figures folder
    """
    fig_object = pickle.load(open(root + "/" + folder + "/" + name, "wb"))
    return fig_object


# Function to handle text input submission
def on_submit(text, additional_param):
    print(f"Text entered: {text}")
    print(f"Additional parameter: {additional_param}")


# Function to calculate the width of an event in a trace
def get_width(trace, wid=0.1):
    """
    Function that returns the width of the event in the trace
    Does so by convolution with step function and taking maxima

    Parameters
    ----------
    trace : array_like
        Signal as a 1D array of values.
    wid : float, optional
        Width of the step function as a fraction of the trace length. The default is 0.25.
    """
    # Obtain step function and padding length from absolute length
    tlen = len(trace)
    stepwid = int(tlen * wid)
    # 1.
    step = np.concatenate((np.ones(stepwid) / stepwid, -np.ones(stepwid) / stepwid))
    conv = np.convolve(trace, step, mode="same")
    # 2.
    minconv = np.argmin(conv)
    maxconv = np.argmax(conv)
    # 3.
    return minconv, maxconv


# Function to add a scale bar to a plot
def get_plot_scale_bar(
    trace,
    ax,
    points_per_ms=1000,
    cut_steps=[0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    Y0_float=0.9,
    X0_float=0,
    xlabel_offset=0.01,
    ylabel_offset=0.01,
    xlims=None,
    ylims=None,
    manual_scale=None,
    return_annotations=False,
    customx=None,
):
    """
    Adds a scale bar to a plot.

    :param trace: Array of data points for the plot.
    :param ax: The matplotlib axis object to add the scale bar to.
    :param points_per_ms: Number of data points per millisecond.
    :param cut_steps: Thresholds for deciding the scale bar width.
    :param label_steps: Labels corresponding to the cut_steps.
    :param Y0_float, X0_float: Relative positions for the scale bar.
    :param label_offset: Offset for the scale bar label.
    :param xlims, ylims: Limits for the x and y axes.
    :param manual_scale: Tuple (X_scale, Y_scale) to set scale bar manually.
    """

    # Determine the minimum y-value for scaling.
    minim = min(trace) if ylims is None else min(np.min(trace), *ylims)

    # Set vertical size of the scale bar, based on data range.
    cutindex = 0
    while cutindex < len(cut_steps) - 1 and np.abs(minim) > cut_steps[cutindex]:
        cutindex += 1
    if len(cut_steps) == 0:
        return
    Ywid = cut_steps[cutindex] * 0.1
    # Ywid = np.max([int(abs(minim) * 2), 0.5]) * 0.1
    Ylabel = "{:10.2f} nA".format(Ywid)
    Y0 = Y0_float * minim

    # Set initial horizontal position of the scale bar.
    if customx is not None:
        X0 = X0_float * len(trace) + customx[0]
    else:
        X0 = X0_float * len(trace)

    # Set the scale bar width automatically or use manual setting.
    if manual_scale:
        Xwid, Ywid = manual_scale
        Xlabel = f"{Xwid} ms"
        Ylabel = f"{Ywid} nA"
    else:
        for n, c in enumerate(cut_steps):
            if len(trace) < points_per_ms * c:
                Xwid = points_per_ms * c * 0.1
                Xlabel = str(c * 0.1) + " ms"
                break

    Xlabel = "{:10.2f} ms".format(Xwid * 0.001)
    # Set plot limits if specified.
    if xlims is not None:
        ax.set_xlim(xlims)
    if ylims is not None:
        ax.set_ylim(ylims)

    # Define points for the scale bar.
    X = [X0, X0, X0 + Xwid]
    Y = [Y0 + Ywid, Y0, Y0]

    # Add scale bar to the plot.
    ax.plot(X, Y, color="black")

    # Annotate the scale bar with labels.
    text_x = ax.annotate(
        Xlabel,
        xy=(X0 + Xwid / 2, Y0 + ylabel_offset * minim),
        color="black",
        fontsize=12,
        ha="center",
        va="top",
    )
    text_y = ax.annotate(
        Ylabel,
        xy=(X0 - xlabel_offset * len(trace), Y0 + Ywid / 2),
        color="black",
        fontsize=12,
        ha="right",
        va="center",
    )
    if return_annotations:
        return text_x, text_y


# Function to increase the size of a checkbox
def increase_checkboxsize(box):
    # dir(box)
    new_width = 0.1
    new_height = 0.3
    try:
        rectangles = box.rectangles
        check_lines = box.lines
    except AttributeError:
        try:
            rectangles = box._rectangles
            check_lines = box._lines
        except:
            return
    # in case non works, return

    for rect, lines in zip(rectangles, check_lines):
        rect.set_width(new_width)
        rect.set_height(new_height)
        x0, y0 = rect.get_xy()
        width, height = new_width, new_height

        # Adjust the lines to fit the rectangle
        x_center = x0 + width / 2
        y_center = y0 + height / 2
        offset_x = width / 3
        offset_y = height / 3

        lines[0].set_data(
            [x_center - offset_x, x_center + offset_x],
            [y_center - offset_y, y_center + offset_y],
        )
        lines[1].set_data(
            [x_center - offset_x, x_center + offset_x],
            [y_center + offset_y, y_center - offset_y],
        )


# Functions to zoom in/out and pan on a plot along x-axis
def zoom_in_x(ax):
    xlim = ax.get_xlim()
    X0, X1 = xlim
    diff = X1 - X0
    ax.set_xlim(X0 + diff * 0.2, X1 - diff * 0.2)


def zoom_out_x(ax):
    xlim = ax.get_xlim()
    X0, X1 = xlim
    diff = X1 - X0
    ax.set_xlim(X0 - diff * 0.2, X1 + diff * 0.2)


def zoom_out_x_10times(ax):
    xlim = ax.get_xlim()
    X0, X1 = xlim
    diff = X1 - X0
    ax.set_xlim(X0 - diff * 10, X1 + diff * 10)


def pan_left(ax):
    xlim = ax.get_xlim()
    X0, X1 = xlim
    diff = X1 - X0
    ax.set_xlim(X0 - diff * 0.2, X1 - diff * 0.2)


def pan_right(ax):
    xlim = ax.get_xlim()
    X0, X1 = xlim
    diff = X1 - X0
    ax.set_xlim(X0 + diff * 0.2, X1 + diff * 0.2)


# Functions to zoom in/out and pan on a plot along y-axis
def zoom_in_y(ax):
    ylim = ax.get_ylim()
    Y0, Y1 = ylim
    diff = Y1 - Y0
    ax.set_ylim(Y0 + diff * 0.2, Y1 - diff * 0.2)


def zoom_out_y(ax):
    ylim = ax.get_ylim()
    Y0, Y1 = ylim
    diff = Y1 - Y0
    ax.set_ylim(Y0 - diff * 0.2, Y1 + diff * 0.2)


def pan_up(ax):
    ylim = ax.get_ylim()
    Y0, Y1 = ylim
    diff = Y1 - Y0
    ax.set_ylim(Y0 + diff * 0.2, Y1 + diff * 0.2)


def pan_down(ax):
    ylim = ax.get_ylim()
    Y0, Y1 = ylim
    diff = Y1 - Y0
    ax.set_ylim(Y0 - diff * 0.2, Y1 - diff * 0.2)


def zoom_out_both(ax):
    zoom_out_x(ax)
    zoom_out_y(ax)


def zoom_in_both(ax):
    zoom_in_x(ax)
    zoom_in_y(ax)


# Dialog class to enter a category name
class CategoryDialog(QDialog):
    category_submitted = QtCore.pyqtSignal(
        str
    )  # Signal emitted when category is submitted

    def __init__(self):
        super().__init__()
        self.initUI()
        self.category_name = ""

    def initUI(self):
        self.setWindowTitle("Enter Category Name")

        self.layout = QVBoxLayout(self)

        self.input_layout = QHBoxLayout()
        self.category_input = QLineEdit(self)
        self.category_input.textChanged.connect(self.update_category_name)
        self.input_layout.addWidget(QLabel("Enter Category:"))
        self.input_layout.addWidget(self.category_input)

        self.layout.addLayout(self.input_layout)

        self.submit_button = QPushButton("Submit", self)
        self.submit_button.clicked.connect(self.accept)
        self.layout.addWidget(self.submit_button)

        self.setLayout(self.layout)

    def update_category_name(self, text):
        self.category_name = text

    def accept(self):
        if self.category_name:
            self.category_submitted.emit(self.category_name)
        super().accept()


# Dialog class to enter a name
class NameDialog(QDialog):
    category_submitted = QtCore.pyqtSignal(
        str
    )  # Signal emitted when category is submitted

    def __init__(self, title=None, label=None, init_text=""):
        super().__init__()
        self.category_name = ""
        self.title = title
        self.label = label
        self.init_text = init_text
        self.initUI()

    def initUI(self):
        if self.title is not None:
            self.setWindowTitle(self.title)
        else:
            self.setWindowTitle("Enter Name")

        self.layout = QVBoxLayout(self)

        self.input_layout = QHBoxLayout()
        self.category_input = QLineEdit(self, text=self.init_text)
        self.category_input.textChanged.connect(self.update_category_name)
        if self.label is not None:
            self.input_layout.addWidget(QLabel(self.label))
        self.input_layout.addWidget(self.category_input)
        self.layout.addLayout(self.input_layout)

        self.submit_button = QPushButton("Submit", self)
        self.submit_button.clicked.connect(self.accept)
        self.layout.addWidget(self.submit_button)

        self.setLayout(self.layout)

    def update_category_name(self, text):
        self.category_name = text

    def accept(self):
        if self.category_name:
            self.category_submitted.emit(self.category_name)
        super().accept()


# Toggle button class for switching between two states
class ToggleButton:
    def __init__(
        self, ax, label_on="Zoom", label_off="Lasso", on_color="red", off_color="green"
    ):
        self.ax = ax
        self.button = Button(ax, label_off)
        self.on_color = on_color
        self.off_color = off_color
        self.zoomactive = False
        self.update_color()
        self.button.on_clicked(self.toggle)
        self.label_on = label_on
        self.label_off = label_off

    def update_color(self):
        color = self.on_color if self.zoomactive else self.off_color
        self.ax.set_facecolor(color)
        self.ax.figure.canvas.draw()

    def toggle(self, event=None):
        self.zoomactive = not self.zoomactive
        self.button.label.set_text(self.label_on if self.zoomactive else self.label_off)
        self.update_color()


from PyQt6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QComboBox,
    QCheckBox,
    QLineEdit,
    QPushButton,
    QFileDialog,
)
from math import ceil


class SaveFigureDialog(QDialog):
    def __init__(self, parent, available_indices, selected_indices):
        super().__init__(parent)
        self.setWindowTitle("Save Figure Options")
        self.all_indices = available_indices
        self.selected_indices = selected_indices
        self.layout = QVBoxLayout()
        self.parent2 = parent

        # File type dropdown
        self.filetype_label = QLabel("File Type:")
        self.filetype_dropdown = QComboBox()
        self.filetype_dropdown.addItems([".svg", ".png", ".jpeg", ".pdf"])
        self.layout.addWidget(self.filetype_label)
        self.layout.addWidget(self.filetype_dropdown)

        # DPI input
        self.dpi_label = QLabel("DPI:")
        self.dpi_input = QLineEdit()
        self.dpi_input.setText("300")
        self.layout.addWidget(self.dpi_label)
        self.layout.addWidget(self.dpi_input)

        # Save options dropdown
        self.save_option_label = QLabel("Save Option:")
        self.save_option_dropdown = QComboBox()
        self.save_option_dropdown.addItems(
            ["All Traces on Current Page", "Selected Trace(s)"]
        )
        self.layout.addWidget(self.save_option_label)
        self.layout.addWidget(self.save_option_dropdown)

        # Same scale checkbox
        self.same_scale_checkbox_x = QCheckBox("Same Scale x")
        self.layout.addWidget(self.same_scale_checkbox_x)

        # Same scale checkbox
        self.same_scale_checkbox_y = QCheckBox("Same Scale y")
        self.layout.addWidget(self.same_scale_checkbox_y)

        # Scalebar checkbox
        self.scalebar_checkbox = QCheckBox("Show Scalebar")
        self.scalebar_checkbox.setChecked(True)
        self.layout.addWidget(self.scalebar_checkbox)

        # add stretching facotr input
        self.stretching_factor_label = QLabel(
            "Stretching Factor (increase if traces look compressed):"
        )
        self.stretching_factor_input = QLineEdit()
        self.stretching_factor_input.setText("2.5")
        self.layout.addWidget(self.stretching_factor_label)
        self.layout.addWidget(self.stretching_factor_input)

        # Event ID checkbox
        self.event_id_checkbox = QCheckBox("Show Event ID")
        self.event_id_checkbox.setChecked(True)
        self.layout.addWidget(self.event_id_checkbox)

        # Save to current folder checkbox
        self.current_folder_checkbox = QCheckBox(
            "Save to Current Folder (uncheck to change file name)"
        )
        self.current_folder_checkbox.setChecked(True)
        self.layout.addWidget(self.current_folder_checkbox)

        # Buttons
        self.button_layout = QHBoxLayout()
        self.save_button = QPushButton("Save")
        self.save_button.clicked.connect(self.save)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.button_layout.addWidget(self.save_button)
        self.button_layout.addWidget(self.cancel_button)
        self.layout.addLayout(self.button_layout)

        self.setLayout(self.layout)

    def save(self):
        filetype = self.filetype_dropdown.currentText()
        dpi = int(self.dpi_input.text())
        save_option = self.save_option_dropdown.currentText()
        same_scale_x = self.same_scale_checkbox_x.isChecked()
        same_scale_y = self.same_scale_checkbox_y.isChecked()
        scalebar = self.scalebar_checkbox.isChecked()
        show_event_id = self.event_id_checkbox.isChecked()
        save_to_current_folder = self.current_folder_checkbox.isChecked()
        stretching_factor = float(self.stretching_factor_input.text())
        # Determine filename
        # check if selected indices box is checked
        if save_option == "Selected Trace(s)":
            saveflag = False
            indices_to_save = self.selected_indices
            filename_base = f"Events {'_'.join(map(str, indices_to_save))}"
            if len(indices_to_save) == 0:
                saveflag = True
                print("No traces selected, saving all traces")

        if save_option == "All Traces on Current Page" or saveflag:
            indices_to_save = self.all_indices
            filename_base = (
                f"Events {'_'.join(map(str, [indices_to_save[0],indices_to_save[-1]]))}"
            )
        else:
            pass

        if save_to_current_folder:
            with tb.open_file(self.parent2.parent.hdf_filepath, mode="r") as f:
                # grp4 = f.create_group("/", "program_attributes", "Program Metadata")
                grp4 = f.get_node("/program_attributes")
                folder = grp4._v_attrs.savepath
            filenamefolder = folder
            filename = f"{filenamefolder}//{filename_base}{filetype}"
        else:
            filename, _ = QFileDialog.getSaveFileName(
                self, "Save File", filename_base, f"Images (*{filetype})"
            )

        if filename:
            self.accept()
            self.parent().save_traces_to_file(
                filename,
                dpi,
                indices_to_save,
                same_scale_x,
                same_scale_y,
                scalebar,
                show_event_id,
                stretching_factor,
            )


import numpy as np


def find_local_extrema_indices(
    trace,
    sigma_threshold=3,
    smoothness_window=3,
    scaling=6,
    kernel_type="tanh",
    length=10,
    std=15,
    frontfactor=1.5,
    frontendoffset=50,
):
    """
    Finds the first local maximum (from the start) and the first local minimum (from the end)
    in the convolution of the trace with a kernel. The candidate is accepted only if it remains
    a local extremum over a specified smoothness window and crosses a sigma threshold.

    Parameters:
    1. trace (np.array): The raw trace data.
    2. sigma_threshold (float): Sigma multiplier to determine the threshold from the baseline std.
    3. smoothness_window (int): Number of points over which the candidate must remain the extremum.
    4. scaling (float): Factor to scale the convolution result.
    5. kernel_type (str): Currently supports "tanh".
    6. length (int): Parameter for the tanh kernel (controls kernel length).
    7. std (float): Standard deviation used to scale the tanh kernel.
    8. frontfactor (float): Additional multiplier for the threshold in the front search.

    Returns:
    (local_max_idx, local_min_idx): Tuple of indices for the front local maximum and the back local minimum.
    """

    # Build the kernel based on the kernel_type. Currently only "tanh" is supported.
    if kernel_type == "tanh":
        # Create a tanh kernel over a symmetric range.
        kernel = np.tanh(np.linspace(-length, length, 2 * length) / std)
    else:
        raise ValueError("Unsupported kernel type. Only 'tanh' is supported.")

    # Renormalize kernel so that the sum of the absolute values equals 1.
    kernel = kernel / np.sum(np.abs(kernel))

    # Compute the convolution of the trace with the kernel and apply scaling.
    conv = np.convolve(trace, kernel, mode="same") * scaling

    # Compute the baseline standard deviation from the first and last 100 points of conv.
    baseline_std = np.std(np.concatenate([conv[:100], conv[-100:]]))
    threshold_val = sigma_threshold * baseline_std

    # --- Find the first local maximum from the start that exceeds threshold_val * frontfactor ---
    local_max_idx = None

    for i in range(frontendoffset, len(conv) - 1):
        if (
            conv[i] > conv[i - 1]
            and conv[i] > conv[i + 1]
            and conv[i] > threshold_val * frontfactor
        ):
            # Check smoothness: candidate must be the maximum over the next 'smoothness_window' points.
            end_idx = min(i + smoothness_window, len(conv))
            if conv[i] == np.max(conv[i:end_idx]):
                local_max_idx = i
                break

    # --- Find the first local minimum from the end that goes below -threshold_val ---
    local_min_idx = None
    for i in range(len(conv) - frontendoffset, 0, -1):
        if conv[i] < conv[i - 1] and conv[i] < conv[i + 1] and conv[i] < -threshold_val:
            # Check smoothness: candidate must be the minimum over the previous 'smoothness_window' points.
            start_idx = max(i - smoothness_window + 1, 0)
            if conv[i] == np.min(conv[start_idx : i + 1]):
                local_min_idx = i
                break

    return local_max_idx, local_min_idx


def us_per_sample(sample_rate_khz):
    """Duration of one sample in microseconds."""
    return 1000.0 / sample_rate_khz


def samples_to_us(n_samples, sample_rate_khz):
    """Convert a number of samples to a duration in microseconds."""
    return n_samples * us_per_sample(sample_rate_khz)


def charge_deficit_fC(mean_current_nA, n_samples, sample_rate_khz):
    """Event charge deficit: mean blockade current (nA) times duration (us) gives fC.

    Negated so that a negative-going blockade yields a positive deficit.
    """
    return -mean_current_nA * samples_to_us(n_samples, sample_rate_khz)


def valid_event_bounds(start, stop, length):
    """Whether half-open event limits identify a nonempty slice."""
    try:
        return bool(0 <= start < stop <= length and int(start) == start and int(stop) == stop)
    except (TypeError, ValueError, OverflowError):
        return False


def event_metadata(trace, sample_rate_khz, start=None, stop=None, previous_bounds=None):
    """Metrics from valid limits, incoming Tab 0 limits, or the full event."""
    if not valid_event_bounds(start, stop, len(trace)):
        if previous_bounds is not None and valid_event_bounds(*previous_bounds, len(trace)):
            start, stop = previous_bounds
        else:
            start, stop = 0, len(trace)
    start, stop = int(start), int(stop)
    event = np.asarray(trace)[start:stop]
    mean = float(event.mean()) if len(event) else np.nan
    return {
        "start": start, "stop": stop, "fulllength": len(trace),
        "Event duration (us)": samples_to_us(stop - start, sample_rate_khz),
        "Mean event current (nA)": mean,
        "Peak current value (nA)": float(event.min()) if len(event) else np.nan,
        "Event charge deficit (fC)": charge_deficit_fC(mean, stop - start, sample_rate_khz),
    }


def calc_integral(trace_fraction, us_per_sample=1.0):
    # Calculate the integral of the trace fraction between the two peaks
    # calculate area of trapezoid between first and last position, linear interpolation
    point0 = [0, trace_fraction[0]]
    point1 = [len(trace_fraction) - 1, trace_fraction[-1]]
    # calculate integral as trapezoid area
    integral_trapezoid = np.abs(0.5 * (point1[1] + point0[1]) * len(trace_fraction))
    # calculate integral under curve
    integral_trace = np.abs(np.sum(trace_fraction))
    diff = integral_trace - integral_trapezoid
    # if diff is negative, set it to 0
    if diff < 0:
        diff = 0
    # The sums above are in (nA x samples); scale to (nA x us) = fC.
    return diff * us_per_sample


from matplotlib.ticker import MaxNLocator


def set_max_labels(ax, n=5, x=True, y=True):
    """Applies MaxNLocator to limit axis labels."""
    if x:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=n))
    if y:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=n))



