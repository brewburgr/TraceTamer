# Standard Library Imports
import inspect
import numpy as np
import pandas as pd
import misc

from PyQt6.QtWidgets import (
    QDialog,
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
    QProgressDialog,
)
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication
import tables as tb
import scipy

#
# SciPy for peak detection algorithm
from scipy.signal import find_peaks

'''
Rorys code
@dataclass
class Algorithm:
    name: str
    function: Callable
    args: Dict[str, Any]
    description: str
    dialog_options: Dict[str, Any]

def new_algorithm_dialog(algorithm: Algorithm):
    ...

    for opt in algorithm.dialog_options:
        if opt == "dropdown":
            dialog.add_dropdown(opt, algorithm.dialog_options[opt])
        elif opt == "number":
            ...
        elif opt == "dropdown":
            ...

    return Qdialog

    def test_create_hdf(self):
        """Test function to create a new HDF5 file."""
        self.create_hdf()
        self.unlock_tabs()
        assert 
'''


class PeakAnalysisDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        # File type dropdown
        self.parent = parent
        self.layout = QVBoxLayout()
        self.selection_label = QLabel("Run on")
        self.selection_dropdown = QComboBox()
        self.selection_dropdown.addItems(
            ["Current Category", "Selected traces", "All traces"]
        )
        self.layout.addWidget(self.selection_label)
        self.layout.addWidget(self.selection_dropdown)

        self.traces_label = QLabel("Traces")
        self.traces_dropdown = QComboBox()
        self.traces_dropdown.addItems(["cut+filtered"])  # , "fully_processed", "Raw"])
        # Removed others due to complicated peak position assignment
        self.layout.addWidget(self.traces_label)
        self.layout.addWidget(self.traces_dropdown)

        self.maxpeak_label = QLabel("Maximum number of peaks:")
        self.maxpeak_input = QLineEdit()
        self.maxpeak_input.setText("None")
        self.layout.addWidget(self.maxpeak_label)
        self.layout.addWidget(self.maxpeak_input)

        # add checkbox for running custom peakwidth
        self.run_peakwidth_checkbox = QCheckBox("Run Max' peakwidth")
        self.run_peakwidth_checkbox.setChecked(True)
        self.layout.addWidget(self.run_peakwidth_checkbox)

        # add textfield for peakwidth tolerance
        self.peakwidth_tolerance_label = QLabel(
            "Peakwidth #strikes: (increase for wider peaks)"
        )
        self.peakwidth_tolerance_input = QLineEdit()
        self.peakwidth_tolerance_input.setText("2")
        self.layout.addWidget(self.peakwidth_tolerance_label)
        self.layout.addWidget(self.peakwidth_tolerance_input)

        # textfield for peakwidth smoothing factor
        self.peakwidth_smoothing_label = QLabel("Peakwidth smoothing: ")
        self.peakwidth_smoothing_input = QLineEdit()
        self.peakwidth_smoothing_input.setText("5")
        self.layout.addWidget(self.peakwidth_smoothing_label)
        self.layout.addWidget(self.peakwidth_smoothing_input)

        # textfield for peakwidth maxsteps
        self.peakwidth_maxsteps_label = QLabel("Peakwidth maxsteps: ")
        self.peakwidth_maxsteps_input = QLineEdit()
        self.peakwidth_maxsteps_input.setText("20")
        self.layout.addWidget(self.peakwidth_maxsteps_label)
        self.layout.addWidget(self.peakwidth_maxsteps_input)

        # textfield for duplicate peak removal tolerance
        self.duplicate_tolerance_label = QLabel("Duplicate peak tolerance: ")
        self.duplicate_tolerance_input = QLineEdit()
        self.duplicate_tolerance_input.setText("10")
        self.layout.addWidget(self.duplicate_tolerance_label)
        self.layout.addWidget(self.duplicate_tolerance_input)

        # textfield for max width of peaks - i.e. if higher, reset to maxsteps
        self.maxpeakwidth_label = QLabel("Recalculate peakwidth \n if larger than: ")
        self.maxpeakwidth_input = QLineEdit()
        self.maxpeakwidth_input.setText("100")
        self.layout.addWidget(self.maxpeakwidth_label)
        self.layout.addWidget(self.maxpeakwidth_input)

        self.filetype_label = QLabel("Algorithm:")
        self.filetype_dropdown = QComboBox()
        self.filetype_dropdown.addItems(["Please select", "scipy.find_peaks"])
        self.layout.addWidget(self.filetype_label)
        self.layout.addWidget(self.filetype_dropdown)
        # add additional buttons upone selection of algorithm
        self.filetype_dropdown.currentIndexChanged.connect(self.on_algorithm_change)
        self.main_layout = QHBoxLayout()
        self.layout2 = QVBoxLayout()
        self.main_layout.addLayout(self.layout)
        self.setLayout(self.main_layout)

    def on_algorithm_change(self):
        if self.filetype_dropdown.currentText() == "scipy.find_peaks":
            self.algorithm = find_peaks
        self.args = self.get_args()
        # create second layout argument to be added in 2nd column
        # add arguments as text fields with default values
        self.lineedits = []
        for arg, default in self.args:
            arg_label = QLabel(arg)
            arg_input = QLineEdit()
            arg_input.setObjectName(arg)
            if self.filetype_dropdown.currentText() == "scipy.find_peaks":
                if arg == "height":
                    default = 0.1
                elif arg == "prominence":
                    default = 0.1
                elif arg == "width":
                    default = 5
                elif arg == "rel_height":
                    default = 0.3
            arg_input.setText(str(default))
            self.layout2.addWidget(arg_label)
            self.layout2.addWidget(arg_input)
        # add button to run the algorithm
        self.run_button = QPushButton("Run")
        self.run_button.clicked.connect(self.run_analysis)
        self.layout.addWidget(self.run_button)
        self.main_layout.addLayout(self.layout2)
        # reset previous layout

    def get_args(self):
        sig = inspect.signature(self.algorithm)
        all_args = []
        for name, param in sig.parameters.items():
            all_args.append(
                (name, param.default)
                if param.default is not inspect.Parameter.empty
                else (name, None)
            )
        # remove x from arguments
        all_args = all_args[1:]
        return all_args

    def run_analysis(self):
        # get values from textfields
        args = {}
        for arg, default in self.args:
            arg_input = self.findChild(QLineEdit, arg)
            # check if nonetype object
            if arg_input is None:
                args[arg] = default
            else:
                x = arg_input.text()
                # check if float
                try:
                    x = float(x)
                except ValueError:
                    pass
                if x == "None":
                    x = None
                args[arg] = x

        print(args)
        # run algorithm
        if self.selection_dropdown.currentText() == "Current Category":
            # get categories of dataframe
            c = self.parent.current_category
            indices = self.parent.metadata_df[
                self.parent.metadata_df["category"] == c
            ].index
        elif self.selection_dropdown.currentText() == "Selected traces":
            indices = self.parent.parent.selected
        elif self.selection_dropdown.currentText() == "All traces":
            indices = self.parent.metadata_df[
                self.parent.metadata_df["category"] != 11
            ].index
        dataset = self.traces_dropdown.currentText()
        if dataset == "Raw":
            traces = self.parent.traces
        elif dataset == "cut+filtered":
            # load from hdf5 file
            traces = self.parent.parent.load_processed_traces(load_cut=True)
        elif dataset == "fully_processed":
            traces = self.parent.parent.load_processed_traces()
        # create df to store peak data in easy append mode
        allpeaks_global = []

        # Create and configure progress dialog
        progress = QProgressDialog(
            "Analyzing peaks...", "Cancel", 0, len(indices), self
        )
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)  # Show immediately
        progress.setValue(0)

        # Track if user cancelled
        cancelled = False

        for n, i in enumerate(indices):
            # Update progress dialog
            progress.setValue(n)
            progress.setLabelText(f"Processing trace {n+1} of {len(indices)} (ID: {i})")

            # Process events to update the dialog and check for cancellation
            QApplication.processEvents()

            # Check if user cancelled
            if progress.wasCanceled():
                cancelled = True
                break

            # run algorithm
            if dataset == "Raw":
                trace = traces[f"trace_{i}"]
            else:
                trace = traces[i]
            # all data is stored in format "trace_id", "peak_id", "peak_position", "peak_heights", "prominences", "left_index", "right_index"
            if self.algorithm == find_peaks:
                if n == 0:
                    data, labels = self.run_findpeaks(
                        trace, args, i, dataset, return_labels=True
                    )
                else:
                    data = self.run_findpeaks(trace, args, i, dataset)
                if len(data) == 0:
                    print(f"No peaks found in trace {i}")
                elif len(labels) != len(data[0]):
                    print("Length not matching")
                    print(i, labels, data[0])
                # if checkbox is checked, run peakwidth
                if self.run_peakwidth_checkbox.isChecked():
                    for nn, d in enumerate(data):
                        left = self.find_peak_lims(trace, d[5], mode="left")
                        right = self.find_peak_lims(trace, d[6], mode="right")
                        # print(data[nn], left, right)
                        if (
                            abs(left - data[nn][5]) < 150
                            and abs(right - data[nn][6]) < 150
                        ):
                            data[nn][5] = left
                            data[nn][6] = right
            allpeaks_global.extend(data)

        # Close progress dialog
        progress.setValue(len(indices))
        progress.close()

        # If user cancelled, don't proceed with saving
        if cancelled:
            print("Peak analysis cancelled by user.")
            return
        # create df from allpeaks_globals with labels
        df = pd.DataFrame(allpeaks_global, columns=labels)
        if hasattr(self.parent, "peak_df"):
            # open saving/appending prompt
            self.prompt_peak_df(df)
        else:
            self.parent.peak_df = df
            self.parent.parent.save_peak_df(object=self)
        # close dialog
        # change checkbox to checked
        # self.parent.color_peaks_checkbox.setChecked(True)
        self.close()

    def check_interpeakdistance(self, peaks, properties):
        # check if peaks are too close to each other
        # get value from textfield
        duplicate_tolerance = self.duplicate_tolerance_input.text().strip()
        if duplicate_tolerance.isdigit():
            duplicate_tolerance = int(duplicate_tolerance)
            if len(peaks) > 1:
                for n in range(len(peaks) - 1, 0, -1):  # Iterate backwards
                    if peaks[n] - peaks[n - 1] < duplicate_tolerance:
                        peaks = np.delete(peaks, n - 1)
                        properties["peak_heights"] = np.delete(
                            properties["peak_heights"], n - 1
                        )
                        properties["prominences"] = np.delete(
                            properties["prominences"], n - 1
                        )
                        if "left_ips" in properties and "right_ips" in properties:
                            properties["left_ips"] = np.delete(
                                properties["left_ips"], n - 1
                            )
                            properties["right_ips"] = np.delete(
                                properties["right_ips"], n - 1
                            )
        return peaks, properties

    def check_peakwidth(self, peaks, properties, trace):
        maxwidth = self.maxpeakwidth_input.text().strip()
        if maxwidth.isdigit():
            maxwidth = int(maxwidth)
            for n, peak in enumerate(peaks):
                if (
                    abs(properties["right_ips"][n] - properties["left_ips"][n])
                    > maxwidth
                ):
                    left, right = self.find_peak_lims(
                        trace, peak, mode="both", maxstepsfactor=2
                    )
                    properties["left_ips"][n] = left
                    properties["right_ips"][n] = right
        return peaks, properties

    def run_findpeaks(
        self, trace, args, i, dataset, return_labels=False, printpeaks=False
    ):
        trace *= -1
        peaks, properties = find_peaks(trace, **args)
        if printpeaks:
            print(peaks)
            print(properties["peak_heights"])
            print(properties["prominences"])
        # delete peaks if they are too close to each other - i.e. for every peak,
        # check if the previous peak is within 10 points of the current peak, and if so
        # delete it
        peaks, properties = self.check_interpeakdistance(peaks, properties)
        # check if peaks are too wide
        peaks, properties = self.check_peakwidth(peaks, properties, trace)
        peaks = np.array(peaks)
        # get integrals of peaks
        # add integrals to properties
        properties.setdefault("integral (fC)", [])
        for n_peak, p in enumerate(peaks):
            # get left and right index of peak
            # offset = self.parent.metadata_df.at[i, "cut_start"]
            left_index = int(properties["left_ips"][n_peak])
            right_index = int(properties["right_ips"][n_peak])
            # calculate integral of peak
            integral = misc.calc_integral(-trace[left_index:right_index])
            # add integral to properties
            properties["integral (fC)"].append(integral)
        # Choose a metric for sorting peaks: prioritize 'height' then 'prominence'
        # Build the peakdata dictionary with dynamic column names
        if return_labels:
            col_labels = ["trace_id", "peak_id", "peak_position"]
            for key in properties:
                if key in [
                    "peak_heights",
                    "prominences",
                    "left_ips",
                    "right_ips",
                    "integral (fC)",
                ]:
                    if key == "left_ips":
                        col_labels.append("left_index")
                    elif key == "right_ips":
                        col_labels.append("right_index")
                    else:
                        col_labels.append(key)
            col_labels.append("Dataset")
            col_labels.append("modified_tab4")

        if len(peaks) == 0:
            allpeaks = []
        else:
            try:
                if "prominences" in properties and np.any(properties["prominences"]):
                    sort_metric = np.array(properties["prominences"])
                elif "peak_heights" in properties and np.any(
                    properties["peak_heights"]
                ):
                    sort_metric = np.array(properties["peak_heights"])

                # Sort peaks by the chosen metric in descending order
                sorted_idx = np.argsort(sort_metric)[::-1]

                # Get the maximum number of peaks to keep from the QLineEdit input
                try:
                    n_maxpeak = int(self.maxpeak_input.text())
                except ValueError:
                    n_maxpeak = len(peaks)  # fallback if input is not an integer
                if n_maxpeak > len(peaks):
                    n_maxpeak = len(peaks)

                # Select the top n_maxpeak peaks based on the metric
                top_peak_idx = sorted_idx[:n_maxpeak]

                # Re-sort these selected peaks by their actual position in the trace (ascending)
                order_by_position = np.argsort(peaks[top_peak_idx])
                top_peak_idx = top_peak_idx[order_by_position]

                # Loop over the selected peaks: count is the order among selected peaks (starting at 1)
                allpeaks = []
                for count, peak_index in enumerate(top_peak_idx):
                    # Build a list for parts of the column name:
                    # - Trace identifier (you could use a specific trace id; here we use the peak index for simplicity)
                    # - The order (npeak)
                    # - The peak position
                    peaklist = []
                    peaklist.append(i)
                    peaklist.append(count)
                    peaklist.append(peaks[peak_index])
                    # peaklist.append(peak_index)
                    for key in properties:
                        if key in [
                            "peak_heights",
                            "prominences",
                            "left_ips",
                            "right_ips",
                            "integral (fC)",
                        ]:
                            # Append the property value for this peak; rounding can be applied if needed
                            peaklist.append(properties[key][peak_index])
                    peaklist.append(dataset)
                    peaklist.append("Original")
                    allpeaks.append(peaklist)
            except UnboundLocalError:

                allpeaks = []
        if return_labels:
            return allpeaks, col_labels
        else:
            return allpeaks

    def find_peak_lims(self, dt0, peak_loc, mode="both", maxstepsfactor=1):
        strikes_total = 0
        lftdlt = 0
        lftlim = None
        lgrad = 0

        rgtdlt = 0
        rgtlim = None
        rgrad = 0
        if mode == "both":
            rgtdone = False
            lftdone = False
        elif mode == "left":
            rgtdone = True
            lftdone = False
        elif mode == "right":
            rgtdone = False
            lftdone = True
        else:
            self.parent.warning("Invalid peak limit mode. Defaulting to 'both'.")
            rgtdone = False
            lftdone = False
        peak_loc = int(peak_loc)

        # First find left limit
        # get values from textboxes
        peakwidth_tolerance = self.peakwidth_tolerance_input.text().strip()
        peakwidth_smoothing = self.peakwidth_smoothing_input.text().strip()
        peakwidth_maxsteps = self.peakwidth_maxsteps_input.text().strip()

        if not peakwidth_tolerance.isdigit():
            peakwidth_tolerance = 2
            self.warning("Peakwidth tolerance must be an integer. Defaulting to 2.")
        else:
            peakwidth_tolerance = int(peakwidth_tolerance)
        if not peakwidth_smoothing.isdigit():
            peakwidth_smoothing = 5
            self.warning("Peakwidth smoothing must be an integer. Defaulting to 5.")
        else:
            peakwidth_smoothing = int(peakwidth_smoothing)

        if not peakwidth_maxsteps.isdigit():
            peakwidth_maxsteps = None
            self.warning("Peakwidth maxsteps must be an integer. Defaulting to None.")
        else:
            peakwidth_maxsteps = int(peakwidth_maxsteps) * maxstepsfactor
        # perform smoothing
        dt = scipy.ndimage.gaussian_filter(dt0, sigma=peakwidth_smoothing)
        strikes = peakwidth_tolerance
        while not lftdone:
            lftdlt += 1
            if peak_loc - lftdlt <= 0:
                lftlim = 0
                lftdone = True
            else:
                lgradnew = (dt[peak_loc - lftdlt] - dt[peak_loc - lftdlt + 1]) / np.abs(
                    (dt[peak_loc - lftdlt] - dt[peak_loc - lftdlt + 1])
                )
                if lgradnew * lgrad < 0:
                    strikes_total += 1
                    if strikes_total >= strikes:
                        lftlim = peak_loc - lftdlt + 1 + strikes_total
                        lftdone = True
                else:
                    strikes_total = 0
                    lgrad = lgradnew

        strikes_total = 0

        # Finding right limit
        while not rgtdone:
            rgtdlt += 1
            if peak_loc + rgtdlt > (len(dt) - 1):
                rgtlim = len(dt) - 1
                rgtdone = True
            else:
                rgradnew = (dt[peak_loc + rgtdlt] - dt[peak_loc + rgtdlt - 1]) / np.abs(
                    (dt[peak_loc + rgtdlt] - dt[peak_loc + rgtdlt - 1])
                )
                if rgradnew * rgrad < 0:
                    strikes_total += 1
                    if strikes_total >= strikes:
                        rgtlim = peak_loc + rgtdlt - 1 - strikes_total
                        rgtdone = True
                else:
                    strikes_total = 0
                    rgrad = rgradnew
        # check if peakwidth is an integer
        if isinstance(peakwidth_maxsteps, int):
            if mode == "both" or mode == "left":
                if np.abs(lftlim - peak_loc) > int(peakwidth_maxsteps):
                    lftlim = peak_loc - int(peakwidth_maxsteps)
            if mode == "both" or mode == "right":
                if np.abs(rgtlim - peak_loc) > int(peakwidth_maxsteps):
                    rgtlim = peak_loc + int(peakwidth_maxsteps)
        if lftlim == 0:
            lftlim = 5
        if mode == "both":
            return lftlim, rgtlim
        elif mode == "left":
            return lftlim
        elif mode == "right":
            return rgtlim

    def prompt_peak_df(self, new_df):
        # Create a message box
        # check if dataframes have the same columns
        msg_box = QMessageBox()
        msg_box.setWindowTitle("Found existing peak_dataframe")
        # check that both dfs have peak_id, trace_id, left_index, right_index, peak_heights
        columns = [
            "trace_id",
            "peak_id",
            "left_index",
            "right_index",
            "peak_heights",
            "integral (fC)",
        ]
        dfcols = new_df.columns.tolist()
        parentcols = self.parent.peak_df.columns.tolist()
        # check that all columns are in the new_df
        check_columns1 = all([col in dfcols for col in columns])
        # check that all columns are in the old_df
        check_columns2 = all([col in parentcols for col in columns])

        if not check_columns1 or not check_columns2:
            msg_box.setText(
                "How would you like to proceed? \n Merging of dataframes not possible due to central missing columns"
            )
            discard_button = msg_box.addButton(
                "Overwrite old", QMessageBox.ButtonRole.ActionRole
            )
            replace_button = msg_box.addButton(
                "Keep old (choose different name)", QMessageBox.ButtonRole.ActionRole
            )
            reduced = True
        else:
            if len(dfcols) == len(parentcols) and (dfcols == parentcols):
                msg_box.setText("How would you like to proceed?")
            else:
                msg_box.setText(
                    "How would you like to proceed? \n Columns inconsistent, but merging is possible"
                )
            # Add custom buttons
            keep_button = msg_box.addButton(
                "Merge dataframes \n (overwrite indices if duplicate)",
                QMessageBox.ButtonRole.ActionRole,
            )
            keep2_button = msg_box.addButton(
                "Merge dataframes \n (keep old indices if duplicate)",
                QMessageBox.ButtonRole.ActionRole,
            )
            discard_button = msg_box.addButton(
                "Discard old", QMessageBox.ButtonRole.ActionRole
            )
            replace_button = msg_box.addButton(
                "Keep old (choose different name)", QMessageBox.ButtonRole.ActionRole
            )
            reduced = False
        # Show the message box and wait for the user's response
        msg_box.exec()
        # Action: Discard old DataFrame
        if msg_box.clickedButton() == discard_button:
            self.parent.peak_df = new_df
            self.parent.parent.save_peak_df(object=self, name="old")
            print("Old DataFrame discarded. New DataFrame is now active.")
        # Action: Save old DataFrame and replace
        elif msg_box.clickedButton() == replace_button:
            # Save old DataFrame with a timestamp
            # open promt for filename with default text
            self.parent.peak_df = new_df
            self.parent.parent.save_peak_df(object=self)
            # Replace old with new
            print("New DataFrame is now active.")
        if not reduced:
            # Action: Merge and overwrite duplicates
            if msg_box.clickedButton() == keep_button:
                # Remove duplicates from the old DataFrame
                indices = new_df["trace_id"].unique()
                self.parent.peak_df = self.parent.peak_df[
                    ~self.parent.peak_df["trace_id"].isin(indices)
                ]
                # Concatenate new data
                self.parent.peak_df = pd.concat(
                    [self.parent.peak_df, new_df], ignore_index=True, join="outer"
                )
                # sort by trace_id and peak_id
                self.parent.peak_df.sort_values(
                    by=["trace_id", "peak_id"], ignore_index=True, inplace=True
                )
                self.parent.parent.save_peak_df(object=self, name="old")
                print("Merged dataframes (overwritten duplicates).")

            # Action: Merge but keep old duplicates
            elif msg_box.clickedButton() == keep2_button:
                # Keep old duplicates by filtering out new ones that already exist
                indices = self.parent.peak_df["trace_id"].unique()
                new_df = new_df[~new_df["trace_id"].isin(indices)]
                # Concatenate only new non-duplicate data
                self.parent.peak_df = pd.concat(
                    [self.parent.peak_df, new_df], ignore_index=True, join="outer"
                )
                # sort by trace_id and peak_id
                self.parent.peak_df.sort_values(
                    by=["trace_id", "peak_id"], ignore_index=True, inplace=True
                )
                self.parent.parent.save_peak_df(object=self, name="old")
                print("Merged dataframes (kept old duplicates).")


class LoadPeaksDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.path = self.parent.parent.hdf_filepath
        # Open the HDF5 file to check for subgroups

    def run(self, peakbutton=False):
        with tb.open_file(self.path, mode="r") as f:
            if not hasattr(f.root, "peak_data"):
                if peakbutton:
                    QMessageBox.warning(
                        self,
                        "No Peak Data",
                        "No peak_data group found in HDF5. The file is probably corrupt.",
                    )
                # don't open dialog
                self.close()
                return "Load0"

            peak_data_group = f.root.peak_data
            subgroups = list(peak_data_group._v_children.keys())

            if len(subgroups) == 0:
                if peakbutton:
                    QMessageBox.warning(
                        self, "No DataFrames", "No DataFrames found in peak_data."
                    )
                return "Load0"
            elif len(subgroups) == 1:
                # Only one DataFrame, load it automatically
                df_name = subgroups[0]
                self.load_df(df_name)
                return "Load1"
            else:
                # Multiple DataFrames, create buttons for each
                # print("Found multiple subgroups:", subgroups)
                self.setWindowTitle("Load Peaks Data")
                self.setMinimumWidth(400)

                # Main Layout
                layout = QVBoxLayout(self)
                for df_name in subgroups:
                    # Load DataFrame to get details
                    store = pd.HDFStore(self.path, mode="r")
                    df = store[f"/peak_data/{df_name}"]
                    store.close()

                    # Calculate details
                    # get unique indices
                    indices = df["trace_id"].unique()
                    num_indices = len(indices)
                    total_peaks = len(df)
                    # get categories for indices
                    if "category" in df.columns:
                        categories = self.parent.metadata_df.loc[indices, "category"]
                        most_common_category = categories.mode()[0]
                    else:
                        most_common_category = "N/A"
                    # Button with details
                    button = QPushButton(
                        f"{df_name} | Indices: {num_indices} \n Total Peaks: {total_peaks} | Most Common Category: {most_common_category}"
                    )
                    button.clicked.connect(
                        lambda checked, name=df_name: self.load_df(name)
                    )
                    # Add button to layout
                    layout.addWidget(button)
                self.setLayout(layout)
                return "Load2"

    def load_df(self, df_name):
        """Load the selected DataFrame and update parent object"""
        with pd.HDFStore(self.parent.parent.hdf_filepath, mode="r") as store:
            df = store[f"/peak_data/{df_name}"]
            self.parent.peak_df = df
            print(f"Loaded peak DataFrame: {df_name}")
            QMessageBox.information(self, "Loaded", f"Loaded peak DataFrame: {df_name}")
            self.parent.peak_df_name = df_name
            # close qdialog
            self.accept()
