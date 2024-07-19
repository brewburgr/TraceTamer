import pickle
import numpy as np
from scipy.optimize import curve_fit
from nptdms import TdmsFile
from PyQt6.QtWidgets import QFileDialog
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
import misc
import pandas as pd
import os

# Global dictionary to store data
data_dict = {}


# Function for Gaussian fitting
def gaussian(x, *p):
    A, mu, sigma, offset = p
    return A * np.exp(-((x - mu) ** 2) / (2.0 * sigma**2)) + offset


# Class for loading and processing data, and plotting histograms
class LoadAndHist(FigureCanvas):
    def __init__(self, dict0, parent=None):
        self.fig, self.ax = plt.subplots(1, 2)
        super().__init__(self.fig)
        self.data_loaded = False
        self.dict0 = dict0
        self.dict0["active_categories_labels"] = []
        self.standard_categories()
        self.rawfiles = []
        self.rawfilelengths = []
        self.start_point = (0, 0)
        self.treshold = 1000
        self.setup_ui()
        self.connect_events()
        self.nbins = 500
        self.filter = True
        self.cut = True
        self.normalize = True
        self.stretch = True
        self.dict0["processed"] = False

    # Function to plot histograms
    def plothistograms(self):
        print("Plotting histograms")
        self.plot_allwids_histogram()
        self.plot_allp_histogram()

    # Setup user interface components
    def setup_ui(self):
        # Create buttons on top of the plot
        ax_load_data = self.fig.add_axes([0.02, 0.875, 0.1, 0.05])
        self.btn_load_data = widgets.Button(ax_load_data, "Load Data")
        self.btn_load_data.on_clicked(lambda event: self.load_data())

        # Create checkboxes for filtering, cutting, normalizing and scaling
        ax_filter = self.fig.add_axes([0.4, 0.9, 0.2, 0.075])
        ax_cutting = self.fig.add_axes([0.4, 0.825, 0.2, 0.075])
        ax_normalizing = self.fig.add_axes([0.6, 0.9, 0.2, 0.075])
        ax_stretching = self.fig.add_axes([0.6, 0.825, 0.2, 0.075])
        self.filter_box = widgets.CheckButtons(ax_filter, ["Filter(by length)"], [True])
        self.cut_box = widgets.CheckButtons(ax_cutting, ["Cut"], [True])
        self.normalize_box = widgets.CheckButtons(ax_normalizing, ["Normalize"], [True])
        self.stretch_box = widgets.CheckButtons(
            ax_stretching, ["Stretch to same length \n (treshold below)"], [True]
        )

        for box in [
            self.filter_box,
            self.cut_box,
            self.normalize_box,
            self.stretch_box,
        ]:
            misc.increase_checkboxsize(box)
            box.on_clicked(self.update_checkbox)

        # Add button to start processing
        ax_process = self.fig.add_axes([0.85, 0.875, 0.14, 0.05])
        self.btn_process = widgets.Button(ax_process, "pre-process data")
        self.btn_process.on_clicked(
            lambda event: self.filter_cut_normalize_stretch(event)
        )

        # Add widget for changing threshold value
        ax_change_treshold = self.fig.add_axes([0.25, 0.875, 0.05, 0.05])
        self.treshold_box = widgets.TextBox(
            ax_change_treshold, r"Change Treshold", initial=str(self.treshold)
        )
        self.treshold_box.on_submit(lambda event: self.change_treshold(event))

        # Make main axes smaller on the right
        self.fig.subplots_adjust(top=0.77)

    # Command line execution function
    def command_line_function(self, event):
        exec(event)

    # Change threshold value based on textbox input
    def change_treshold(self, event):
        self.treshold = float(event)
        self.plot_allwids_histogram()

    # Update the state of checkboxes
    def update_checkbox(self, label):
        self.filter = self.filter_box.get_status()[0]
        self.cut = self.cut_box.get_status()[0]
        self.normalize = self.normalize_box.get_status()[0]
        self.stretch = self.stretch_box.get_status()[0]

    # Connect mouse and keyboard events
    def connect_events(self):
        self.fig.canvas.mpl_connect("button_press_event", self.on_press)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        self.fig.canvas.mpl_connect("resize_event", self.resize_font)

    def on_release(self, event):
        pass

    # Handle mouse press events for peak detection and threshold setting
    def on_press(self, event):
        if event.inaxes == self.ax[1] and self.data_loaded:
            self.start_point = (event.xdata, event.ydata)
            self.detect_peaks()
        if event.inaxes == self.ax[0] and self.data_loaded:
            self.start_point = (event.xdata, event.ydata)
            self.custom_treshold()

    # Resize font based on figure size
    def resize_font(self, event):
        fig_width, fig_height = self.fig.get_size_inches()
        base_font_size = 4  # Base font size for a standard figure size
        scaling_factor = 6  # Adjust this factor to scale the font size
        new_font_size = base_font_size * (fig_width / scaling_factor)

        # Update font sizes
        for axx in self.ax:
            axx.xaxis.label.set_size(new_font_size)
            axx.yaxis.label.set_size(new_font_size)
            axx.title.set_size(new_font_size)
            for label in axx.get_xticklabels() + axx.get_yticklabels():
                label.set_size(new_font_size)
            if axx.get_legend() is not None and len(axx.get_legend().get_texts()) > 0:
                axx.get_legend().get_texts()[0].set_size(new_font_size)

        # Update font sizes in all buttons and textboxes
        self.filter_box.labels[0].set_size(new_font_size)
        self.cut_box.labels[0].set_size(new_font_size)
        self.normalize_box.labels[0].set_size(new_font_size)
        self.stretch_box.labels[0].set_size(new_font_size)
        self.btn_process.label.set_size(new_font_size)
        self.treshold_box.label.set_size(new_font_size)
        self.btn_load_data.label.set_size(new_font_size)
        self.draw()

    # Define standard categories
    def standard_categories(self):
        for n in range(12):
            if str(n) not in self.dict0:
                self.dict0[str(n)] = []
            if n == 0:
                self.dict0["active_categories_labels"].append((n, "0: Unassigned"))
            if n == 10:
                self.dict0["active_categories_labels"].append((n, "10: Removed traces"))
            if n == 11:
                self.dict0["active_categories_labels"].append(
                    (n, "11: Filtered traces")
                )

    # Load data from TDMS files
    def load_data(self, numpointsaverage=50):
        if not isinstance(numpointsaverage, int):
            print("numpointsaverage should be an integer")
            print(numpointsaverage)
        else:
            print("Start loading data")

        file_dialog = QFileDialog()
        folder = file_dialog.getExistingDirectory(None, "Open TDMS Folder")
        if folder:
            import glob

            files = glob.glob(folder + "/*.tdms")

        if files:
            l = len(files)
            if folder + "\Timed events.tdms" in files:
                files.remove(folder + "\Timed events.tdms")
                l -= 1
                print("Timed events file removed")
            self.rawfiles = [[] for _ in range(l)]
            self.rawfilelengths = np.zeros(l, dtype=int)

            fig, ax = plt.subplots(figsize=(6, 1))
            plt.subplots_adjust(left=0.1, right=0.9, top=0.8, bottom=0.2)
            progress_bar = misc.ProgressBar(ax, l)
            fig.canvas.manager.set_window_title("Loading Progress")
            fig.show()

            for nf, file in enumerate(files):
                tdms_file = TdmsFile.read(file)
                for group in tdms_file.groups():
                    for channel in group.channels():
                        trace = channel[:]
                        if numpointsaverage == None or numpointsaverage == 0:
                            averagestart = 0
                        else:
                            averagestart = np.mean(trace[:numpointsaverage])
                        self.rawfiles[nf] = trace - averagestart
                        self.rawfilelengths[nf] = len(trace)

                if (nf + 1) % 10 == 0 or (nf + 1) == l:
                    progress_bar.update(nf + 1)
                    fig.canvas.flush_events()

            self.dict0["traces"] = self.rawfiles
            self.dict0["lengths"] = np.array(self.rawfilelengths)
            self.dict0["allpoints"] = np.concatenate(self.rawfiles)
            self.dict0["numfiles"] = l
            self.data_loaded = True
            self.numfiles = l

            if os.path.isfile(folder + "/Event statistics.dat"):
                self.load_event_statistics(folder + "/Event statistics.dat")

            self.plot_allwids_histogram()
            self.plot_allp_histogram()
            self.standard_categories()
            plt.close(fig)

    # Load event statistics from file
    def load_event_statistics(self, path):
        data = pd.read_csv(path, sep="\t", header=0)
        for header in [
            "Event duration (s)",
            "Mean event current (nA)",
            "Peak current value (nA)",
            "Event charge deficit (fC)",
        ]:
            if header in data.keys():
                if (
                    header == "Mean event current (nA)"
                    or header == "Peak current value (nA)"
                ):
                    self.dict0[header] = -data[header].values
                else:
                    self.dict0[header] = data[header].values

    # Plot histogram of event widths
    def plot_allwids_histogram(self):
        self.ax[0].clear()
        if "lengths" in self.dict0:
            X = self.dict0["lengths"]
            bins = np.logspace(np.log10(min(X)), np.log10(max(X)), 50)
            histdata = self.ax[0].hist(
                self.dict0["lengths"], bins=bins, alpha=0.75, label="Widths Histogram"
            )
            self.ax[0].set_title("Widths Histogram")
            self.ax[0].axvline(
                self.treshold, color="r", linestyle="--", label="treshold"
            )
            self.ax[0].set_xlabel("event length [ms]")
            self.ax[0].set_ylabel("counts")
            self.ax[0].set_yscale("symlog", linthresh=0.8, linscale=0.3)

            maxval = max(histdata[0])
            ytickvals = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
            for y in ytickvals:
                if maxval < y:
                    self.ax[0].set_yticks(ytickvals[: ytickvals.index(y) + 1])
                    self.ax[0].yaxis.set_major_formatter(
                        plt.FuncFormatter(lambda x, _: int(x))
                    )
                    self.ax[0].set_ylim(0, ytickvals[ytickvals.index(y) + 1])
                    break

            self.ax[0].set_xscale("symlog", linthresh=min(X))
            xticks = [100, 200, 500, 1000, 2000, 5000, 10000]
            xticksmin = [x for x in xticks if x < min(X)]
            xticksmax = [x for x in xticks if x > max(X)]
            if len(xticksmin) > 0:
                minv = xticksmin[-1]
                for x in xticksmin[:-1]:
                    xticks.remove(x)
            else:
                maxv = 0
            if len(xticksmax) > 0:
                maxv = xticksmax[0]
                for x in xticksmax[1:]:
                    xticks.remove(x)
            else:
                maxv = 10000
            self.ax[0].set_xlim([minv - 10, maxv + 10])
            self.ax[0].set_xticks(xticks)
            self.ax[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: int(x)))
            self.ax[0].legend(loc="upper right", fontsize="small")
        else:
            self.ax[0].text(
                0.5,
                0.5,
                "Load data first",
                horizontalalignment="center",
                verticalalignment="center",
                transform=self.ax[0].transAxes,
            )
        self.draw()

    # Set custom threshold based on click event
    def custom_treshold(self):
        self.treshold = int(self.start_point[0])
        for line in self.ax[0].lines:
            if line.get_linestyle() == "--":
                line.remove()
        self.ax[0].axvline(self.treshold, color="r", linestyle="--", label="treshold")
        self.treshold_box.set_val(str(self.treshold))

    # Plot histogram of all data points
    def plot_allp_histogram(self):
        self.ax[1].clear()
        if "allpoints" in self.dict0:
            minval = min(self.dict0["allpoints"])
            maxval = max(self.dict0["allpoints"])
            self.allpointshistogram = self.ax[1].hist(
                self.dict0["allpoints"], bins=self.nbins, alpha=0.75
            )
            self.ax[1].set_title("All Points Histogram")
            self.ax[1].set_xlabel("current value [nA]")
            self.ax[1].set_ylabel("counts")

            maxvalx = max(self.allpointshistogram[1])
            maxvaly = max(self.allpointshistogram[0])
            self.ax[1].set_yscale("log")
            ytickvals = [x * z for x in [1, 2, 5] for z in 10 ** np.arange(0, 8)]
            for y in ytickvals:
                if maxvaly < y:
                    self.ax[1].set_yticks(ytickvals[: ytickvals.index(y) + 1])
                    break
            self.ax[1].set_ylim(0.5, ytickvals[ytickvals.index(y) + 1])
            if minval < -1:
                self.ax[1].set_xlim([-1, maxvalx + 0.1])

            maxcount = max(self.allpointshistogram[0])
            max_index = min(
                np.argwhere(self.allpointshistogram[0] > 0.0001 * maxcount)
            )[0]

        else:
            self.ax[1].text(
                0.5,
                0.5,
                "Load data first",
                horizontalalignment="center",
                verticalalignment="center",
                transform=self.ax[1].transAxes,
            )
        self.draw()

    # Detect peaks in the data
    def detect_peaks(self):
        xval = self.start_point[0]
        cutoff = xval / 2
        if "allpoints" in self.dict0:
            X = self.allpointshistogram
            max_index = min(np.argwhere(X[1] > cutoff))[0]
            ydata = X[0][:max_index]
            xdata = X[1][:max_index] + np.diff(X[1][: max_index + 1]) / 2
            p0 = [max(ydata), xval, 0.05, 0]
            popt, _ = curve_fit(gaussian, xdata, ydata, p0=p0)
            xpeak_I0 = popt[1]
            xpeak_DNA = 0
            if len(self.ax[1].lines) > 0:
                for line in self.ax[1].lines:
                    if line.get_linestyle() == "--":
                        line.remove()
            self.ax[1].axvline(xpeak_DNA, color="r", linestyle="--", label="DNA peak")
            self.ax[1].axvline(xpeak_I0, color="g", linestyle="--", label="I0 peak")
            Yplot = gaussian(xdata, *popt)
            self.ax[1].plot(xdata, Yplot, "k--", label="Gaussian fit")
            self.ax[1].legend()
            self.draw()
            self.xpeak_DNA = xpeak_DNA
            self.xpeak_I0 = xpeak_I0

    # Filter, cut, normalize, and stretch the data
    def filter_cut_normalize_stretch(self, event):
        processedtraces = np.zeros((self.numfiles, self.treshold))
        maskarray = np.zeros((self.numfiles, self.treshold), dtype=bool)
        startstopindices = np.zeros((self.numfiles, 2), dtype=int)
        for i in range(self.numfiles):
            trace = np.copy(self.rawfiles[i])
            if self.dict0["lengths"][i] > self.treshold and self.filter == True:
                self.dict0["11"].append(i)
                maskarray[i] = np.ones_like(maskarray[i], dtype=bool)
                x0 = np.linspace(0, len(trace), self.treshold)
                x1 = np.linspace(0, len(trace), len(trace))
                processedtraces[i] = np.interp(x0, x1, trace)
            else:
                self.dict0["0"].append(i)
                if self.cut == True:
                    firstpoint, lastpoint, cutoff = self.find_cutoff_pos(trace)
                    startstopindices[i][0] = firstpoint
                    startstopindices[i][1] = lastpoint
                    trace = trace[firstpoint:lastpoint]
                if self.normalize == True:
                    trace /= np.abs(self.xpeak_I0)
                if self.stretch == True:
                    x = np.linspace(0, 1, len(trace))
                    xnew = np.linspace(0, 1, self.treshold)
                    trace = np.interp(xnew, x, trace)
                else:
                    trace = np.pad(trace, (0, self.treshold - len(trace)))
                processedtraces[i] = trace
        self.dict0["traces_processed"] = np.ma.masked_array(processedtraces, maskarray)
        self.dict0["startstopindices"] = startstopindices
        print("Data processed")
        self.dict0["processed"] = True

    # Find cutoff positions in the trace
    def find_cutoff_pos(self, trace, cutoff_perc=0.4):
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

    # Return the data dictionary
    def return_dict(self):
        return self.dict0

    # Save the data dictionary to a file
    def save_dict(self):
        file_dialog = QFileDialog()
        filename, _ = file_dialog.getSaveFileName(
            None, "Save file", "", "Pickle files (*.pkl)"
        )
        if filename:
            with open(filename, "wb") as f:
                pickle.dump(self.dict0, f)
        print("Data saved in ", filename)
