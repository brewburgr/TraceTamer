# Standard Library Imports
import inspect
import numpy as np
import pandas as pd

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
)
from PyQt6.QtCore import Qt
import tables as tb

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
        self.traces_dropdown.addItems(["cut+filtered", "fully_processed", "Raw"])
        self.layout.addWidget(self.traces_label)
        self.layout.addWidget(self.traces_dropdown)

        self.maxpeak_label = QLabel("Maximum number of peaks:")
        self.maxpeak_input = QLineEdit()
        self.maxpeak_input.setText("None")
        self.layout.addWidget(self.maxpeak_label)
        self.layout.addWidget(self.maxpeak_input)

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
                    default = 0.6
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
            indices = self.parent.selected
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
        for n, i in enumerate(indices):
            # logging in status bar
            # if n//10 == 0:
            #   self.parent.statusBar().showMessage(f"Running on trace {n+1}/{len(indices)}")
            # run algorithm
            if dataset == "Raw":
                trace = traces[f"trace_{i}"]
            else:
                trace = traces[i]

            if self.algorithm == find_peaks:
                if n == 0:
                    data, labels = self.run_findpeaks(
                        trace, args, i, dataset, return_labels=True
                    )
                    if len(labels) != len(data[0]):
                        print(labels, data[0])
                else:
                    data = self.run_findpeaks(trace, args, i, dataset)
                    if len(labels) != len(data[0]):
                        print(labels, data[0])
                allpeaks_global.extend(data)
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
        #self.parent.color_peaks_checkbox.setChecked(True)
        self.close()

    def run_findpeaks(self, trace, args, i, dataset, return_labels=False):
        trace *= -1
        peaks, properties = find_peaks(trace, **args)
        peaks = np.array(peaks)

        # Choose a metric for sorting peaks: prioritize 'height' then 'prominence'
        # Build the peakdata dictionary with dynamic column names
        if return_labels:
            col_labels = ["trace_id", "peak_id"]
            for key in properties:
                if key in ["peak_heights", "prominences", "left_ips", "right_ips"]:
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
                    # peaklist.append(peak_index)
                    for key in properties:
                        if key in [
                            "peak_heights",
                            "prominences",
                            "left_ips",
                            "right_ips",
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

    def prompt_peak_df(self, new_df):
        # Create a message box
        # check if dataframes have the same columns
        msg_box = QMessageBox()
        msg_box.setWindowTitle("Found existing peak_dataframe")
        # check that both dfs have peak_id, trace_id, left_index, right_index, peak_heights
        columns = ["trace_id", "peak_id", "left_index", "right_index", "peak_heights"]
        # check that all columns are in the new_df
        check_columns1 = all([col in new_df.columns.tolist() for col in columns])
        # check that all columns are in the old_df
        check_columns2 = all(
            [col in self.parent.peak_df.columns.tolist() for col in columns]
        )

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
            if not all(self.parent.peak_df.columns == new_df.columns):
                msg_box.setText(
                    "How would you like to proceed? \n Columns inconsistent, but merging is possible"
                )
            else:
                msg_box.setText("How would you like to proceed?")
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

            if len(subgroups) == 0 and peakbutton:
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
