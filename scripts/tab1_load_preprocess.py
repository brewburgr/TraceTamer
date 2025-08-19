import sys

sys.path.append("../")
import misc
import os
import re
import glob
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import butter, bessel, lfilter
from nptdms import TdmsFile
from collections import deque

import tables as tb
from PyQt6.QtWidgets import QFileDialog, QMessageBox, QInputDialog, QComboBox
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
import matplotlib.text as mtext
import warnings

import denoise


###########################
# Helper: Gaussian function
###########################
def gaussian(x, *p):
    A, mu, sigma, offset = p
    return A * np.exp(-((x - mu) ** 2) / (2.0 * sigma**2)) + offset


class LoadAndHist(FigureCanvas):
    """
    Merged version of the 'tab1_load_preprocess.py' that retains:
      - Original button layout (Load Data, threshold text, 'pre-process data' button, etc.).
      - The ability to click on plots (manual level setting, thresholding).
      - The new HDF5 logic to store raw & processed data, plus metadata, instead of self.parent.shared_dict.

    Key changes:
      1) We do not store anything in self.parent.shared_dict, but keep it in memory + write to HDF5.
      2) The 'Change threshold' text box and any other UI elements are reconnected to new callbacks.
      3) Manual level / peak detection are restored (click on the second histogram).
      4) We unify the "filter/cut/normalize" into a single pipeline that creates 4 arrays.
      5) If the user wants old checkboxes for filter/cut/normalize, you can re-add them similarly.
    """

    def __init__(self, parent=None):
        self.fig, self.ax = plt.subplots(1, 2, figsize=(9, 4))
        super().__init__(self.fig)

        self.parent = parent  # main App, which has create_hdf, hdf_filepath, etc.

        ###############
        # In-memory data
        ###############
        self.raw_traces_mem = []
        self.rawfilelengths = []
        self.numfiles = 0
        self.file_names = []
        self.data_loaded = False
        self.cat12_flag = False

        # For threshold & sample rate
        self.threshold = 1000
        self.sample_rate_khz = 1000.0

        # For analyzing data
        self.filtered_mem = None
        self.cut_mem = None
        self.norm_mem = None
        self.stretch_mem = None

        # For manual level, peak detection
        self.nbins = 100
        self.xpeak_DNA = None
        self.xpeak_I0 = 0

        # UI / Plot Setup
        # self.fig.set_dpi(20)
        self.setup_ui()
        self.connect_events()
        self.init_plots()
        warnings.filterwarnings("ignore")

    ########################
    # UI Setup & Plot Layout
    ########################

    def setup_ui(self):
        """
        Create buttons aligned horizontally across the top of the figure.
        """
        # All buttons at the top (y ~ 0.92).
        # We'll increment x for each button or text box.

        # 1) Load Data Button
        ax_load_data = self.fig.add_axes([0.02, 0.92, 0.1, 0.06])
        self.btn_load_data = widgets.Button(ax_load_data, "Load Data")
        self.btn_load_data.on_clicked(self.on_load_data_clicked)

        # 2) Threshold button that opens a dialog
        ax_thresh = self.fig.add_axes([0.15, 0.92, 0.1, 0.06])
        self.btn_thresh = widgets.Button(
            ax_thresh,
            "Event duration limit: " + str(self.threshold) + "\n (click to change)",
        )
        self.btn_thresh.on_clicked(self.open_threshold_dialog)

        # 3) Sample Rate button that opens a dialog
        ax_sr = self.fig.add_axes([0.28, 0.92, 0.1, 0.06])
        self.btn_sr = widgets.Button(
            ax_sr, "Rate(kHz): " + str(self.sample_rate_khz) + "\n (click to change)"
        )
        self.btn_sr.on_clicked(self.open_samplerate_dialog)

        # 4) Manual DNA level button instead of a checkbox
        ax_DNA = self.fig.add_axes([0.41, 0.92, 0.1, 0.06])
        self.btn_manual = widgets.Button(
            ax_DNA, f"DNA Level: " + str(self.xpeak_DNA) + "\n (click to change)"
        )
        self.btn_manual.on_clicked(self.open_DNA_dialog)

        # 5) Pre-process data Button
        ax_process = self.fig.add_axes([0.54, 0.94, 0.1, 0.04])
        self.btn_process = widgets.Button(ax_process, "pre-process data")
        self.btn_process.on_clicked(self.on_process_data_clicked)

        # 6) Denoising
        ax_denoise = self.fig.add_axes([0.54, 0.89, 0.1, 0.04])
        self.btn_denoise = widgets.Button(ax_denoise, "Denoising")
        self.btn_denoise.on_clicked(self.run_denoising)

        # 7) Calculate time since start of measurement
        ax_timestamps = self.fig.add_axes([0.67, 0.92, 0.1, 0.06])
        self.btn_time = widgets.Button(
            ax_timestamps, "Calculate timestamps \n (Full trace only)"
        )
        self.btn_time.on_clicked(self.calculate_timestamps)

        # 8) Load timestamps since start of measurement
        ax_timestamps = self.fig.add_axes([0.80, 0.92, 0.1, 0.06])
        self.btn_time2 = widgets.Button(
            ax_timestamps, "Load timestamps \n  event statistics (jamie)"
        )
        self.btn_time2.on_clicked(self.calculate_timestampsdirect)

        self.draw()

    def open_threshold_dialog(self, event):
        """
        Opens an input dialog for setting the threshold.
        """
        val, ok = QInputDialog.getInt(
            None, "Set Threshold", "Enter new threshold:", self.threshold
        )
        if ok:
            self.threshold = val
            self.btn_thresh.label.set_text(f"Event duration limit: {self.threshold}")
            # update line
            self.ax[0].lines[-1].set_xdata([self.threshold, self.threshold])
            self.ax[0].lines[-1].set_ydata(self.ax[0].get_ylim())
        self.fig.canvas.draw_idle()

    def open_samplerate_dialog(self, event):
        """
        Opens an input dialog for setting the sample rate.
        """
        val, ok = QInputDialog.getDouble(
            None,
            "Set Sample Rate",
            "Enter new sample rate (kHz):",
            self.sample_rate_khz,
        )
        if ok:
            self.sample_rate_khz = val
            self.btn_sr.label.set_text(f"Rate(kHz): {self.sample_rate_khz}")

    def open_DNA_dialog(self, event):
        """
        Opens an input dialog for setting the DNA level.
        """
        if self.xpeak_DNA is None:
            self.xpeak_DNA = 0.0
        val, ok = QInputDialog.getDouble(
            None, "Set DNA level", "Enter new DNA level", self.xpeak_DNA, decimals=4
        )
        if ok:
            self.xpeak_DNA = val
            self.btn_manual.label.set_text(
                f"DNA level: {self.xpeak_DNA:.4f}\n(click to change)"
            )
            # remove self.gaussian if exists
            if hasattr(self, "gaussian"):
                if len(self.gaussian) > 0:
                    for line in self.gaussian:
                        line.remove()
                self.gaussian.clear()
            # remove vertical lines
            if hasattr(self, "dnaline"):
                self.dnaline.remove()
            self.dnaline = self.ax[1].axvline(
                self.xpeak_DNA, color="r", linestyle="--", label="DNA peak"
            )
        self.fig.canvas.draw_idle()

    def init_plots(self):
        """Initialize the two subplots."""
        self.ax[0].set_title("Event duration Histogram")
        self.ax[1].set_title("All Points Histogram")
        self.draw()

    def connect_events(self):
        """
        Connects mouse / keyboard events for:
         - clicking on histogram to set threshold or manual level
        """
        self.fig.canvas.mpl_connect("button_press_event", self.on_mouse_click)
        self.fig.canvas.mpl_connect("resize_event", self.resize_font)

    def resize_font(self, event):
        fig_width, fig_height = self.fig.get_size_inches()
        base_font_size = 4  # Base font size for a standard figure size
        scaling_factor = 6  # Adjust this factor to scale the font size
        new_font_size = base_font_size * (fig_width / scaling_factor)

        for txt in self.fig.findobj(lambda x: isinstance(x, mtext.Text)):
            txt.set_fontsize(new_font_size)

    ################################
    # UI Callback Methods
    ################################
    def on_load_data_clicked(self, event):
        """
        Called when 'Load Data' is clicked.
        Lets user select a folder, loads .tdms -> raw_traces_mem
        """
        folder = QFileDialog.getExistingDirectory(None, "Open TDMS Folder")
        if not folder:
            return
        self.datapath = folder
        self.parent.datapath = folder
        tdms_files = glob.glob(os.path.join(folder, "*.tdms"))
        if not tdms_files:
            self.warning("No TDMS files found in the selected folder.")
            return

        self.raw_traces_mem = deque(maxlen=len(tdms_files))
        self.rawfilelengths.clear()
        self.file_names = tdms_files
        # check if file_names contains "Timed events" and remove them
        if self.datapath + "\\Timed events.tdms" in self.file_names:
            self.file_names.remove(self.datapath + "\\Timed events.tdms")
        elif self.datapath + "/Timed events.tdms" in self.file_names:
            self.file_names.remove(self.datapath + "/Timed events.tdms")
        if self.datapath + "\\Multicolumn.tdms" in self.file_names:
            self.file_names.remove(self.datapath + "\\Multicolumn.tdms")
        elif self.datapath + "/Multicolumn.tdms" in self.file_names:
            self.file_names.remove(self.datapath + "/Multicolumn.tdms")
        self.numfiles = len(self.file_names)
        # progress bar
        fig, ax = plt.subplots(figsize=(6, 1))
        plt.subplots_adjust(left=0.1, right=0.9, top=0.8, bottom=0.2)
        progress_bar = misc.ProgressBar(ax, self.numfiles)
        fig.canvas.manager.set_window_title("Loading Progress")
        fig.show()
        # create dataframe to store metadata
        for nf, fp in enumerate(tdms_files):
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
            if (nf + 1) % 10 == 0 or (nf + 1) == self.numfiles:
                progress_bar.update(nf + 1)
                fig.canvas.flush_events()
        self.data_loaded = True
        print(f"Loaded {self.numfiles} raw traces from {folder}.")

        # plot histogram of lengths
        self.ax[0].clear()
        # get logarithmic binning
        bins = np.logspace(
            np.log10(0.5 * min(self.rawfilelengths)),
            np.log10(max(self.rawfilelengths)),
            50,
        )
        self.ax[0].hist(self.rawfilelengths, bins=bins, alpha=0.7)
        self.ax[0].axvline(
            self.threshold, color="r", linestyle="--", label="Event duration limit"
        )
        self.ax[0].set_title("Event duration Histogram (including  padding)")
        self.ax[0].set_xlim(0.5 * min(self.rawfilelengths), 5000)
        self.ax[0].legend()

        # histogram of all points
        allpoints = np.concatenate(self.raw_traces_mem)
        self.ax[1].clear()
        bins = np.linspace(-1, 0.1, 100)
        hist = self.ax[1].hist(allpoints, bins=bins, alpha=0.7)
        self.ax[1].set_yscale("log")
        # get max value of bin
        maxval = np.max(hist[0])
        self.ax[1].set_ylim(maxval / 1e3, maxval)
        # self.
        self.ax[1].set_title("All Points Histogram")
        plt.close(fig)
        self.draw()

    def on_threshold_changed(self, txt):
        """Update self.threshold from the text box."""
        try:
            val = int(txt)
            self.threshold = val
            print(f"Event duration limit updated to {self.threshold}")
        except ValueError:
            self.warning("Event duration limit must be an integer.")

    def on_samplerate_changed(self, txt):
        """Update self.sample_rate_khz from the text box."""
        try:
            val = float(txt)
            self.sample_rate_khz = val
            print(f"Sample rate updated to {self.sample_rate_khz} kHz.")
        except ValueError:
            self.warning("Sample rate must be a float.")

    def on_process_data_clicked(self, event):
        """
        Called when user clicks 'pre-process data'.
        1) If no HDF file -> create one
        2) Do filter/cut/normalize => produce 4 arrays
        3) Build metadata
        4) Write everything to HDF
        """
        if not self.data_loaded:
            self.warning("No data loaded yet.")
            return

        # ensure we have an HDF file
        if not self.parent.hdf_filepath:
            self.parent.create_hdf(folder=self.datapath)

            # For storing event metadata
        self.metadata_df = pd.DataFrame()

        # pipeline
        self.filter_cut_normalize_stretch()
        self.get_event_metadata()  # or load from .dat if you want
        self.write_data_to_hdf()

    ################################
    # Mouse Click on Plots
    ################################
    def on_mouse_click(self, event):
        """
        Called whenever user clicks in the figure.
        - If click in ax[0], sets threshold with the x-value
        - If click in ax[1]  sets xpeak_DNA with the x-value
          and tries a gaussian fit or something
        """
        # check which axes
        if event.inaxes == self.ax[0]:
            # user clicked on left histogram => set threshold
            xval = event.xdata
            if xval is not None:
                self.threshold = int(xval)
                print(f"Event duration limit set from click: {self.threshold}")
                # update the red line
                self.ax[0].lines[-1].set_xdata([self.threshold, self.threshold])
                self.ax[0].lines[-1].set_ydata(self.ax[0].get_ylim())
                # update button label
                self.btn_thresh.label.set_text(
                    f"Event duration limit: {self.threshold}\n (click to change)"
                )
                self.fig.canvas.draw_idle()

        elif event.inaxes == self.ax[1]:
            # user clicked on right histogram
            xval = event.xdata
            if xval is not None:
                self.detect_dna_peak(xval)
                # update button label
                self.btn_manual.label.set_text(
                    f"DNA Level: {self.xpeak_DNA:.4f}\n(click to change)"
                )

    ###############################
    # Filter/Cut/Normalize/Stretch
    ###############################

    # Find cutoff positions in the trace
    def find_cutoff_pos(self, trace, cutoff_perc=0.75, usecounting=True):
        firstpoint = 0
        lastpoint = len(trace) - 1
        cutoff = self.xpeak_DNA + cutoff_perc * (self.xpeak_I0 - self.xpeak_DNA)
        if usecounting:
            return firstpoint + 250, lastpoint - 250, cutoff
        for i in range(len(trace)):
            if trace[i] < cutoff:
                firstpoint = i
                break
        for i in range(len(trace) - 1, 0, -1):
            if trace[i] < cutoff:
                lastpoint = i
                break
        return firstpoint, lastpoint, cutoff

    def filter_cut_normalize_stretch(self, offsetlength=250):
        """
        Create 4 arrays:
          filtered_mem
          cut_mem
          norm_mem
          stretch_mem
        shape = (numfiles, threshold)
        Example logic:
          - filter: copy up to threshold
          - cut: skip 50 from start/end if possible
          - norm: zero-mean
          - stretch: just copy norm for now
        """
        N = self.numfiles
        th = self.threshold
        self.filtered_mem = np.zeros((N, th), dtype=np.float32)
        self.cut_mem = np.zeros((N, th), dtype=np.float32)
        self.norm_mem = np.zeros((N, th), dtype=np.float32)
        self.stretch_mem = np.zeros((N, th), dtype=np.float32)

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
        # if os.path.isfile(self.datapath + "/Event statistics.dat"):
        #    self.load_event_statistics(self.datapath + "/Event statistics.dat")
        #    eventstats = True
        # else:
        eventlength = "standard_250pt"
        self.metadata_df = pd.DataFrame(
            data=np.nan, index=range(self.numfiles), columns=columns
        )
        # filter
        for i, arr in enumerate(self.raw_traces_mem):
            if len(arr) < th:
                copy_len = len(arr)
                self.filtered_mem[i, :copy_len] = arr[:copy_len]
                self.metadata_df.loc[i, "category"] = 0
                if eventlength == "standard_250pt":
                    firstpoint = 250
                    lastpoint = copy_len - 250
                if eventlength == "Event duration limit":
                    firstpoint, lastpoint, cutoff = self.find_cutoff_pos(arr)
                elif eventlength == "convolution":
                    firstpoint, lastpoint = misc.find_local_extrema_indices(arr)
                if (
                    lastpoint is None
                    or firstpoint is None
                    or eventlength == "eventfinder"
                ):
                    lastpoint = copy_len - offsetlength
                    firstpoint = offsetlength

                length = lastpoint - firstpoint
                if length > 30:
                    trace = arr[firstpoint:lastpoint]
                    self.metadata_df.loc[i, "start"] = firstpoint
                    self.metadata_df.loc[i, "cut_start"] = firstpoint
                    self.metadata_df.loc[i, "stop"] = lastpoint
                    self.metadata_df.loc[i, "fulllength"] = copy_len
                    self.metadata_df.loc[i, "Event duration (us)"] = length
                    trace_pad = np.pad(trace, (0, th - len(trace)))
                    self.cut_mem[i] = trace_pad
                    x = np.linspace(0, 1, len(trace))
                    xnew = np.linspace(0, 1, th)
                    trace_stretch = np.interp(xnew, x, trace)
                    self.stretch_mem[i] = trace_stretch
                    self.norm_mem[i] = trace_stretch / (-self.xpeak_DNA)
                    self.metadata_df.loc[i, "category"] = 0
                else:
                    # insert nans
                    self.filtered_mem[i] = np.NaN
                    self.cut_mem[i] = np.NaN
                    self.norm_mem[i] = np.NaN
                    self.stretch_mem[i] = np.NaN
                    self.metadata_df.loc[i, "category"] = 12
                    # check if category 12 exists already in attributes
                    self.cat12_flag = True
            else:
                # insert nans
                self.filtered_mem[i] = np.NaN
                self.cut_mem[i] = np.NaN
                self.norm_mem[i] = np.NaN
                self.stretch_mem[i] = np.NaN
                self.metadata_df.loc[i, "category"] = 11

    ###############################
    # Build Metadata
    ###############################
    def get_event_metadata(self):
        """
        Compute basic stats for each trace:
         - fulllength
         - event_duration_s
         - mean event current, peak current
         - event charge deficit
        Then store in self.metadata_df
        """
        dataflag = False
        """
        if hasattr(self, "datapath"):
            if os.path.isfile(self.datapath + "/Event statistics.dat"):
                dataflag = True
        if dataflag:
            self.load_event_statistics(self.datapath + "/Event statistics.dat")
        else:
        """
        self.build_event_statistics()

    def calculate_timestamps(self, event):
        if hasattr(self, "datapath"):
            filepath = self.datapath + "/Event statistics.dat"
        else:
            try:
                hf_path = self.parent.hdf_filepath
                with tb.open_file(hf_path, mode="a") as f:
                    filepath = (
                        f.root.program_attributes._v_attrs.file_location
                        + "/Event statistics.dat"
                    )
            except:
                # open file dialog to get file (not folder)
                filepath = QFileDialog.getOpenFileName(
                    None, "Open .dat file", "", "dat files (*.dat)"
                )
                if filepath[0] == "":
                    return
        data = pd.read_csv(filepath, sep="\t", header=0)
        key_t = "Time in file/s"
        key_n = "File number"
        if key_t in data.keys() and key_n in data.keys():
            l = len(data[key_t])
            if not l == self.numfiles:
                self.warning(
                    f"Data dimensions of Event statistics file dont' match.\n length_data={self.numfiles}, length_stat={l}. Please delete and reload to continue"
                )
                return
            timestamps = np.zeros(self.numfiles)
            # standard length of full trace in seconds, usually 3
            standardlength = 3
            # calculate full trace length in seconds based on sample rate
            self.fulltracelength = standardlength * self.sample_rate_khz / 1000
            for n in range(l):
                timestamps[n] = data[key_t][n] + self.fulltracelength * (
                    data[key_n][n] - 1
                )
            # add new column to metadata_df
            self.metadata_df["Timestamps"] = timestamps
            self.timestamps = timestamps
            self.parent.save_hdf()
            self.plot_timestamps()
            print("Timestamps calculated and stored in metadata_df.")

    def calculate_timestampsdirect(self, event):
        if hasattr(self, "datapath"):
            filepath = self.datapath + "/Event statistics.dat"
        else:
            try:
                hf_path = self.parent.hdf_filepath
                with tb.open_file(hf_path, mode="a") as f:
                    filepath = (
                        f.root.program_attributes._v_attrs.file_location
                        + "/Event statistics.dat"
                    )
            except:
                # open file dialog to get file (not folder)
                filepath = QFileDialog.getOpenFileName(
                    None, "Open .dat file", "", "dat files (*.dat)"
                )
                if filepath[0] == "":
                    return
        data = pd.read_csv(filepath, sep="\t", header=0)
        try:
            self.timestamps = data["Event timestamp (s)"]
        except:
            self.warning(f"Event timestamps not loaded from event statistics")
        # add new column to metadata_df
        self.metadata_df["Timestamps"] = self.timestamps
        self.parent.save_hdf()
        print("Timestamps calculated and stored in metadata_df.")
        self.plot_timestamps()

    def plot_timestamps(self):
        """Plot distribution of times between events as a histogram and display in a separate window."""
        self.tfig, self.tax = plt.subplots(1, 1, figsize=(7, 7))
        self.tax.set_title("Distribution of times between events")
        self.tfig.canvas.draw()
        self.timediffs = np.diff(self.timestamps).tolist()
        rangemax = np.percentile(self.timediffs, 95)
        self.tax.set_xlabel("Time (s)")
        self.tax.set_xlim(0, rangemax)
        self.tax.hist(self.timediffs, range=(0, rangemax))
        self.tfig.show()

    def run_denoising(self, event):
        dialog = denoise.DenoisingDialog(self)
        if dialog.exec():
            print("Denoising done.")

    def load_event_statistics(self, filename):
        data = pd.read_csv(filename, sep="\t", header=0)
        # check that the length of the columns is the same as the number of files
        if "Event duration (s)" in data.keys():
            if len(data["Event duration (s)"]) == self.numfiles:
                samedims = True
            else:
                l = len(data["Event duration (s)"])
                self.warning(
                    f"Data dimensions of Event statistics file dont' match.\n length_data={self.numfiles}, length_stat={l}. Please delete and reload to continue"
                )
                return
            """
            else:
                # check if bulk of loaded files starts with "Separateevent",
                # separate files [0] after last /
                string = self.files[0].split("/")[-1]
                if string[:14] == "Separateevent":
                    samedims = False
                    numbers = self.extract_numbers()
                    for n in range(len(data["Event duration (s)"])):
                        if n not in numbers:
                            self.parent.shared_dict["11"].append(n)
            """
        else:
            self.warning(
                "Problem with Event statistics file . Please delete and reload to continue"
            )
            return

        for header in [
            "Event duration (s)",
            "Mean event current (nA)",
            "Peak current value (nA)",
            "Event charge deficit (fC)",
        ]:
            if header in data.keys():
                if header == "Event duration (s)":
                    header1 = "Event duration (us)"
                    self.metadata_df[header1] = data[header].values * 1e6
                elif (
                    header == "Mean event current (nA)"
                    or header == "Peak current value (nA)"
                ):
                    self.metadata_df[header] = -data[header].values
                else:
                    self.metadata_df[header] = data[header].values

                '''
                else:
                    # getindices from the numbers in self.files
                    """update "traces", "lengths", "allpoints"
                    considering the changed indexing of the files"""
                    for key in ["traces", "lengths", "allpoints"]:
                        # create masked array with the larger shape now
                        newarray = np.ma.masked_array(
                            np.zeros_like(self.parent.shared_dict[key]), mask=False
                        )
                        # fill the new array with the old data
                        for n0, n in enumerate(numbers):
                            newarray[n] = self.parent.shared_dict[key][n0]
                            newarray.mask[n] = True
                        self.parent.shared_dict[key] = newarray
                '''
            else:
                self.warning(
                    "Problem with Event statistics file (missing column). Please delete and reload to continue"
                )
                return

    def extract_numbers(self):
        numbers = np.zeros(len(self.files), dtype=int)
        for n, path in enumerate(self.files):
            match = re.search(r"Separateevent (\d+)", path)
            if match:
                numbers.append(int(match.group(1)))
        return numbers

    def build_event_statistics(self):
        category_array = self.metadata_df["category"]
        for i, cat in enumerate(category_array):
            if cat != 11 and cat != 12:
                if pd.isna(self.metadata_df.loc[i, "Event duration (us)"]):
                    self.warning("Event duration not found for trace " + str(i))
                    continue
                length = int(self.metadata_df.loc[i, "Event duration (us)"])
                cut_trace = self.cut_mem[i, :length]
                if np.isnan(cut_trace).any():
                    continue
                mean_ = cut_trace.mean()
                peak_ = cut_trace.min()
                ECD = -length * mean_
                self.metadata_df["Mean event current (nA)"][i] = mean_
                self.metadata_df["Peak current value (nA)"][i] = peak_
                self.metadata_df["Event charge deficit (fC)"][i] = ECD

        # print("Built metadata_df:\n", self.metadata_df.head())

    ###############################
    # Peak Detection
    ###############################

    def detect_dna_peak(self, xval):
        # smply set xpeak_DNA to the clicked value
        self.xpeak_DNA = xval
        # remove all lines from self.ax[1]
        for line in self.ax[1].lines:
            line.remove()

        self.dnaline = self.ax[1].axvline(
            self.xpeak_DNA, color="r", linestyle="--", label="DNA peak"
        )
        self.ax[1].axvline(self.xpeak_I0, color="g", linestyle="--", label="I0 peak")
        # update button label
        self.btn_manual.label.set_text(
            f"DNA Level: {self.xpeak_DNA:.4f}\n(click to change)"
        )
        self.draw()

    def detect_dna_peak_gaussian(self, xval):
        """
        Restored version of detect_dna_peak that:
        1) Takes the x-value from the click.
        2) Applies a partial region or cutoff logic to find approximate data around xval.
        3) Does a Gaussian curve fit with curve_fit.
        4) Sets xpeak_DNA, draws lines on the histogram, etc.
        """
        if not self.data_loaded:
            return

        # 1) Gather histogram data from the right histogram
        #    (If you stored them in self.ax[1], or re-plot them dynamically)
        # Here is an example approach:
        concat = np.concatenate(self.raw_traces_mem)
        # maxval = np.max(concat)
        # minval = np.min(concat)
        # bins = int((maxval - minval) * 150)

        n, bins = np.histogram(concat, bins=self.nbins)
        # midpoints for each bin
        xdata = bins[:-1] + np.diff(bins) / 2
        ydata = n

        # 2) Optionally define a cutoff region near xval, so we only fit around the chosen peak.
        #    Suppose we fit ±some_width around xval. For demonstration:
        fit_width = (bins[-1] - bins[0]) * 0.1  # e.g. 10% of the full range
        left_bound = xval - fit_width
        right_bound = xval + fit_width
        # Filter xdata, ydata to that region
        mask = (xdata >= left_bound) & (xdata <= right_bound)
        x_fit = xdata[mask]
        y_fit = ydata[mask]
        if len(x_fit) < 3:
            print("Not enough data points in the selected region to fit.")
            return

        # 3) Provide an initial guess p0 for A, mu, sigma, offset
        p0 = [max(y_fit), xval, 0.05, min(y_fit)]  # adjust to your typical scale
        try:
            popt, _ = curve_fit(gaussian, x_fit, y_fit, p0=p0)
            # 4) popt holds [A, mu, sigma, offset]
            self.xpeak_DNA = popt[1]
            self.xpeak_I0 = 0  # or something else if you had logic for I0
            print(f"DNA peak fitted at {self.xpeak_DNA}, I0 set to {self.xpeak_I0}")

            # 5) Plot the fit line + vertical lines
            # Re-plot or overlay the histogram with alpha
            self.ax[1].clear()
            self.ax[1].hist(
                np.concatenate(self.raw_traces_mem), bins=self.nbins, alpha=0.6
            )
            # Plot the fitted Gaussian over the entire x_fit region
            x_fine = np.linspace(x_fit[0], x_fit[-1], 200)
            y_fine = gaussian(x_fine, *popt)
            self.gaussian = self.ax[1].plot(x_fine, y_fine, "r--", label="Gaussian fit")
            self.dnaline = self.ax[1].axvline(
                self.xpeak_DNA, color="r", linestyle="--", label="DNA peak"
            )
            self.ax[1].axvline(
                self.xpeak_I0, color="g", linestyle="--", label="I0 peak"
            )
            self.ax[1].legend()
            self.ax[1].set_yscale("log")
            self.ax[1].set_title("All Points Histogram (Fitted)")
            self.draw()
            # save I0 level, DNA peak, etc. to metadata_df

        except RuntimeError:
            print(
                "Gaussian fit failed; try adjusting your click or the initial guesses."
            )

    ###############################
    # Write Data to HDF
    ###############################
    def write_data_to_hdf(self):
        """
        1) Writes each raw trace => /trace_data/raw_traces/trace_i
        2) Writes 4 arrays => /trace_data/processed_traces/
        3) Writes metadata_df => /trace_metadata/trace_metadata_table
        4) Writes program_attributes => threshold, sample_rate, file_location, categories
        """
        hf_path = self.parent.hdf_filepath
        self.hf_path = hf_path
        if not hf_path:
            self.warning("No HDF file path set. Can't save.")
            return

        # Step 1: raw traces
        with tb.open_file(hf_path, mode="a") as f:
            if not hasattr(f.root, "trace_data"):
                f.create_group("/", "trace_data", "Trace Data")
            trace_data_grp = f.root.trace_data

            # raw_traces
            if not hasattr(trace_data_grp, "raw_traces"):
                raw_grp = f.create_group(trace_data_grp, "raw_traces", "Raw Traces")
            else:
                raw_grp = trace_data_grp.raw_traces

            # Write each as trace_i
            for i, arr in enumerate(self.raw_traces_mem):
                ds_name = f"trace_{i}"
                if hasattr(raw_grp, ds_name):
                    f.remove_node(raw_grp, ds_name)
                shape_ = arr.shape
                atom_ = tb.Atom.from_dtype(arr.dtype)
                ds_ = f.create_carray(raw_grp, ds_name, atom_, shape_)
                ds_[:] = arr

            # processed_traces
            if not hasattr(trace_data_grp, "processed_traces"):
                proc_grp = f.create_group(
                    trace_data_grp, "processed_traces", "Processed Traces"
                )
            else:
                proc_grp = trace_data_grp.processed_traces

            def write_2d(name, arr):
                if hasattr(proc_grp, name):
                    f.remove_node(proc_grp, name)
                shape_ = arr.shape
                atom_ = tb.Atom.from_dtype(arr.dtype)
                filters_ = tb.Filters(complevel=5, complib="zlib")
                ds_ = f.create_carray(proc_grp, name, atom_, shape_, filters=filters_)
                ds_[:] = arr

            write_2d("filtered_traces", self.filtered_mem)
            write_2d("cut_traces", self.cut_mem)
            write_2d("normalized_traces", self.norm_mem)
            write_2d("stretched_traces", self.stretch_mem)

        # Step 2: metadata_df => /trace_metadata/trace_metadata_table
        store = pd.HDFStore(hf_path, mode="a")
        store.put(
            "/trace_metadata/trace_metadata_table",
            self.metadata_df,
            format="table",
            data_columns=True,
        )
        store.close()

        # Step 3: program_attributes
        with tb.open_file(hf_path, mode="a") as f:
            if not hasattr(f.root, "program_attributes"):
                prog_grp = f.create_group("/", "program_attributes", "Program Metadata")
            else:
                prog_grp = f.root.program_attributes

            prog_grp._v_attrs.processed = True
            prog_grp._v_attrs.numfiles = self.numfiles
            prog_grp._v_attrs.threshold = self.threshold
            prog_grp._v_attrs.sample_rate_khz = self.sample_rate_khz
            prog_grp._v_attrs.xpeak_DNA = self.xpeak_DNA
            if self.file_names:
                folder_ = os.path.dirname(self.file_names[0])
                prog_grp._v_attrs.file_location = folder_

            # store category display names
            cat_grp_name = "active_categories"
            if hasattr(prog_grp, cat_grp_name):
                f.remove_node(prog_grp, cat_grp_name, recursive=True)
            cat_grp = f.create_group(prog_grp, cat_grp_name, "Active Categories")
            # Define category names
            categories = {"0": ["Unassigned", True], "11": ["Filtered", False]}
            if self.cat12_flag:
                categories["12"] = ["Pre-processing problems", False]

            # Create a subgroup for each category
            for cat_id, cat_properties in categories.items():
                sub_grp = f.create_group(cat_grp, f"cat_{cat_id}", f"Category {cat_id}")
                sub_grp._v_attrs.display_name = f"{cat_id}: {cat_properties[0]}"
                sub_grp._v_attrs.active = cat_properties[1]

        print("Data successfully written to HDF.")
        self.parent.unlock_tabs()

    def import_hdf_data(self):
        """
        Imports data from an existing HDF file and recreates the plots/parameters on Tab 1.
        """
        # Make sure we have a valid HDF path
        hf_path = self.parent.hdf_filepath
        self.hf_path = hf_path
        if not hf_path or not os.path.exists(hf_path):
            self.warning("No valid HDF file to import from.")
            return

        try:
            self.unlockflag = False
            # Open read-only
            with tb.open_file(hf_path, mode="r") as f:
                # -----------------------------
                # 1) Read program_attributes
                # -----------------------------
                if hasattr(f.root, "program_attributes"):
                    pa = f.root.program_attributes._v_attrs
                    # Restore threshold
                    if hasattr(pa, "Event duration limit"):
                        self.threshold = pa.threshold
                    # Restore sample_rate_khz
                    if hasattr(pa, "sample_rate_khz"):
                        self.sample_rate_khz = pa.sample_rate_khz
                    # If you saved xpeak_DNA or other attributes, restore them similarly
                    if hasattr(pa, "xpeak_DNA"):
                        self.xpeak_DNA = pa.xpeak_DNA
                    if hasattr(pa, "numfiles"):
                        self.numfiles = pa.numfiles
                    if hasattr(pa, "processed"):
                        self.data_loaded = pa.processed
                        if not self.data_loaded:
                            self.warning("HDF file not fully processed.")
                        else:
                            self.unlockflag = True
                    if hasattr(pa, "file_location"):
                        self.datapath = pa.file_location
                        self.parent.datapath = pa.file_location

                # -----------------------------
                # 2) Read raw_traces
                # -----------------------------
                self.raw_traces_mem.clear()
                self.rawfilelengths.clear()

                if hasattr(f.root.trace_data, "raw_traces") and self.numfiles > 0:
                    raw_grp = f.root.trace_data.raw_traces
                    # raw_traces is a group containing multiple carrays or earrays, e.g. trace_1, trace_2, ...
                    trace_nodes = raw_grp._f_list_nodes()
                    for node in trace_nodes:
                        arr = node[:]  # read the entire array
                        self.raw_traces_mem.append(arr)
                        self.rawfilelengths.append(len(arr))
                else:
                    # show warning
                    self.warning(
                        "Your HDF file does not contain traces. Please start by loading new data"
                    )
                    return

            # -----------------------------
            # 3) read metadata_df
            # -----------------------------
            store = pd.HDFStore(hf_path, mode="r")
            if "/trace_metadata/trace_metadata_table" in store:
                self.metadata_df = store["/trace_metadata/trace_metadata_table"]
            else:
                self.warning("No metadata found in HDF file.")
            store.close()

            # -----------------------------
            # 4) Update UI elements
            # -----------------------------
            self.btn_thresh.label.set_text(
                "Event duration limit: " + str(self.threshold) + " \n (click to change)"
            )
            self.btn_sr.label.set_text(
                "Sample rate (kHz): " + str(self.threshold) + " \n (click to change)"
            )
            self.btn_manual.label.set_text(
                f"DNA Level: {self.xpeak_DNA:.4f} (click to change)"
            )

            # -----------------------------
            # 5) Re-create the plots
            # -----------------------------
            self.ax[0].clear()
            self.ax[0].hist(self.rawfilelengths, bins=50, alpha=0.7)
            self.ax[0].axvline(
                self.threshold, color="r", linestyle="--", label="Event duration limit"
            )
            self.ax[0].set_title("Event duration Histogram (including  padding)")
            self.ax[0].legend()

            allpoints = np.concatenate(self.raw_traces_mem)
            self.ax[1].clear()
            self.ax[1].hist(allpoints, bins=self.nbins, alpha=0.7)
            self.ax[1].set_yscale("log")
            self.ax[1].set_title("All Points Histogram")

            self.draw()
            self.data_loaded = True
            print("HDF data imported successfully into Tab1.")
            if self.unlockflag:
                self.parent.unlock_tabs()
            else:
                self.warning(
                    "HDF file not fully processed. Start from scratch to avoid complications"
                )

        except Exception as e:
            self.warning(f"Failed to import data:\n{e}")

    ###############################
    # Warning Helper
    ###############################
    def warning(self, msg):
        print("Warning:", msg)
        QMessageBox.warning(None, "Warning", msg)
