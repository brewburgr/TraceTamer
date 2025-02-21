import sys
import os

os.environ["QT_LOGGING_RULES"] = "qt.qpa.window.*=false"
import datetime
import tables as tb
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
    QTabWidget,
    QFileDialog,
    QPushButton,
    QMessageBox,
)
from PyQt6 import QtCore
import pandas as pd

# Example placeholders for the tab content:
import tab1_load_preprocess
import tab2_2Dvisualization
import tab3_classvisualizer


class App(QMainWindow):
    """Main application class for the Interactive Plot GUI."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Interactive Plot GUI")
        self.setGeometry(50, 50, 1200, 800)

        self.hdf_filepath = None  # Track the currently open/created HDF5 file

        # Keep track of which tabs are active
        self.tab2active = False
        self.tab3active = False
        self.current_tab = 0

        # Initialize the GUI
        main_widget = QWidget(self)
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        button_layout = QHBoxLayout()
        layout.addLayout(button_layout)

        # Create Tab Widget
        self.tab_widget = QTabWidget()
        layout.addWidget(self.tab_widget)

        # Create 3 tabs
        self.tab1 = QWidget()
        self.tab2 = QWidget()
        self.tab3 = QWidget()

        self.tab_widget.addTab(self.tab1, "Load and Histogram")
        self.tab_widget.addTab(self.tab2, "2D Representation")
        self.tab_widget.addTab(self.tab3, "Class visualization")

        # Add tab1 content
        self.tab1_layout = QVBoxLayout(self.tab1)
        self.plot1 = tab1_load_preprocess.LoadAndHist(parent=self)
        self.tab1_layout.addWidget(self.plot1)

        # We'll init tab2 and tab3 on demand
        self.tab_widget.setTabEnabled(1, False)
        self.tab_widget.setTabEnabled(2, False)

        # Connect tab change event
        self.tab_widget.currentChanged.connect(self.on_tab_change)

        # Create buttons in the top layout
        self.load_button = QPushButton("Load HDF")
        self.load_button.clicked.connect(self.load_hdf_file)
        button_layout.addWidget(self.load_button)

        self.save_button = QPushButton("Save HDF")
        self.save_button.clicked.connect(self.save_hdf)
        button_layout.addWidget(self.save_button)

        self.flip_button = QPushButton("Flip Traces")
        self.flip_button.clicked.connect(self.flip_traces)
        button_layout.addWidget(self.flip_button)

        self.show()

    def on_tab_change(self, index):
        """Handles tab change events."""
        if self.current_tab == 1:
            self.plot2.on_exit()
        if self.current_tab == 2:
            self.plot3.on_exit()
        self.current_tab = index
        if index == 1:
            if not self.tab2active:
                self.init_tab2()
            else:
                self.plot2.re_init()
        elif index == 2:
            if not self.tab3active:
                self.init_tab3()
            else:
                self.plot3.re_init()

    def init_tab2(self):
        """Initializes the second tab."""
        self.tab2_layout = QVBoxLayout(self.tab2)
        self.plot2 = tab2_2Dvisualization.TraceVisualizer(parent=self)
        self.tab2_layout.addWidget(self.plot2)
        self.tab2active = True

    def init_tab3(self):
        """Initializes the third tab."""
        self.tab3_layout = QVBoxLayout(self.tab3)
        self.plot3 = tab3_classvisualizer.ClassVisualizer(parent=self)
        self.tab3_layout.addWidget(self.plot3)
        self.tab3active = True

    # -------------------------------
    # HDF5 Creation using PyTables
    # -------------------------------
    def create_hdf(self, folder=None):
        """Creates a new HDF5 file with PyTables."""
        date_str = datetime.datetime.now().strftime("%d%b%y")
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
            grp4._v_attrs.CreationDate = datetime.datetime.now().isoformat()
            grp4._v_attrs.processed = False

        self.hdf_filepath = final_name
        # print(f"Created new HDF file: {final_name}")
        # self.warning(f"Created new HDF file: {final_name}")

    def unlock_tabs(self):
        """Unlock tabs after creating a new HDF5 file."""
        self.tab_widget.setTabEnabled(1, True)
        self.tab_widget.setTabEnabled(2, True)

    def load_raw_traces(self):
        """
        Loads the raw_traces dataset from HDF5 and returns it as a NumPy array.
        Returns:
            np.ndarray: The raw_traces array of shape (num_traces, threshold).

        Raises:
            FileNotFoundError: If hdf_filepath is not valid.
            ValueError: If raw_traces does not exist in the file structure.
        """
        hdf_filepath = self.hdf_filepath
        if not hdf_filepath or not os.path.exists(hdf_filepath):
            raise FileNotFoundError(f"No valid HDF file found at {hdf_filepath}")
        # Open the file in read mode
        traces = {}
        with tb.open_file(hdf_filepath, mode="r") as f:
            # Navigate to the raw_traces group
            raw_traces = f.root.trace_data.raw_traces

            # List all traces
            trace_names = [node._v_name for node in raw_traces._f_list_nodes()]

            # Load each trace as a numpy array
            for name in trace_names:
                trace = raw_traces._f_get_child(name)
                traces[name] = trace.read()  # Load data as a numpy array
        return traces

    def load_processed_traces(self, load_filtered=False):
        """
        Loads the stretched_traces dataset from HDF5 and returns it as a NumPy array.
        Returns:
            np.ndarray: The stretched_traces array of shape (num_traces, threshold).

        Raises:
            FileNotFoundError: If hdf_filepath is not valid.
            ValueError: If stretched_traces does not exist in the file structure.
        """
        hdf_filepath = self.hdf_filepath
        if not hdf_filepath or not os.path.exists(hdf_filepath):
            raise FileNotFoundError(f"No valid HDF file found at {hdf_filepath}")

        with tb.open_file(hdf_filepath, mode="r") as f:
            # Safely navigate to the dataset
            if not hasattr(f.root, "trace_data"):
                raise ValueError("No 'trace_data' group found in HDF5.")

            trace_data_grp = f.root.trace_data
            if not hasattr(trace_data_grp, "processed_traces"):
                raise ValueError("No 'processed_traces' group found in HDF5.")

            proc_grp = trace_data_grp.processed_traces
            if not hasattr(proc_grp, "stretched_traces"):
                raise ValueError("No 'stretched_traces' dataset found in HDF5.")
            if load_filtered:
                arr = (
                    proc_grp.filtered_traces.read()
                )  # read the entire array into memory
            else:
                arr = (
                    proc_grp.stretched_traces.read()
                )  # read the entire array into memory
            return arr

    def load_metadata_df(self):
        """
        Utility to read /trace_metadata/trace_metadata_table from HDF
        and return it as a pandas DataFrame.
        """
        hf_path = self.hdf_filepath
        if not hf_path:
            return None
        try:
            store = pd.HDFStore(hf_path, mode="r")
            if "/trace_metadata/trace_metadata_table" not in store:
                store.close()
                return None
            df_ = store["/trace_metadata/trace_metadata_table"].copy()
            store.close()
            return df_
        except Exception as e:
            self.warning(f"Error loading DF from HDF: {e}")
            return None

    def get_categories(self, getlength=False):
        hf_path = self.hdf_filepath
        if not hf_path or not os.path.exists(hf_path):
            self.warning("No HDF to read category checkboxes from.")
            return
        cat_list = []
        with tb.open_file(hf_path, mode="r") as f:
            catgrp_path = "/program_attributes/active_categories"
            if not hasattr(f.root.program_attributes, "active_categories"):
                # fallback, create standard ones?
                # But user said to read from HDF...
                self.warning(
                    "No active_categories group found in HDF. Please repeat tab1 analysis."
                )
                # example defaults: cat_0_display=0:Unassigned(checked), cat_10_display=10:Removed(not checked) ...
                return
            catgrp = f.root.program_attributes.active_categories
            # Each sub-group cat_X with attributes display_name, active
            subgroups = catgrp._f_list_nodes()
            for sg in subgroups:
                # e.g. cat_0
                cat_id = int(sg._v_name.split("_")[-1])
                disp_name = getattr(sg._v_attrs, "display_name", f"{cat_id}")
                is_active = getattr(sg._v_attrs, "active", False)
                info = [cat_id, disp_name, is_active]
                if getlength:
                    length = getattr(sg._v_attrs, "length", 0)
                    info.append(length)  # add length to tuple
                cat_list.append(info)
            # sort by cat_id
        cat_list.sort(key=lambda x: x[0])
        return cat_list

    # -------------------------------
    # HDF5 Loading using PyTables
    # -------------------------------
    def load_hdf_file(self):
        """Loads an existing HDF5 file."""
        if self.current_tab != 0:
            self.warning("Please load the HDF5 file in the first tab.")
            return
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open HDF5 File", "", "HDF5 files (*.h5 *.hdf5)"
        )
        if not filename:
            return
        try:
            with tb.open_file(filename, mode="r") as f:
                print(f"Loaded HDF structure from: {filename}")

                if "/program_attributes" in f:
                    grp4 = f.root.program_attributes
                    creation_date = getattr(grp4._v_attrs, "CreationDate", "Unknown")
                    print(f"program_attributes -> CreationDate: {creation_date}")

            self.hdf_filepath = filename

        except Exception as e:
            self.warning(f"Failed to load file:\n{e}")
        self.plot1.import_hdf_data()
        # show warning when people try to load in later tab

    # -------------------------------
    # HDF5 Saving using PyTables
    # -------------------------------
    def save_hdf(self):
        """Saves/updates the current data into the HDF5 file."""
        if not self.hdf_filepath:
            self.warning("No HDF5 file exists yet.\nCreate or load a file first.")
            return

        try:
            with tb.open_file(self.hdf_filepath, mode="a") as f:
                grp4 = f.root.program_attributes
                grp4._v_attrs.processed = True

            print(f"Data saved to {self.hdf_filepath} successfully.")
        except Exception as e:
            self.warning(f"Failed to save data:\n{e}")

    # -------------------------------
    # Flip Traces Example
    # -------------------------------
    def flip_traces(self):
        """Flips traces in HDF5 if stored as an array."""
        if not self.hdf_filepath:
            self.warning("No HDF5 file loaded.")
            return

        try:
            with tb.open_file(self.hdf_filepath, mode="a") as f:
                if "/trace_data" in f:
                    trace_group = f.root.trace_data
                    if hasattr(trace_group, "traces_processed"):
                        trace_array = trace_group.traces_processed
                        trace_array[:] = -trace_array[:]
                        print("Traces flipped")
                        return

            self.warning("No processed traces found in HDF5.")

        except Exception as e:
            self.warning(f"Error flipping traces:\n{e}")

    # -------------------------------
    # Show Warning Helper
    # -------------------------------
    def warning(self, message):
        QMessageBox.warning(self, "Warning", message)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    ex = App()
    ex.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
    ex.setFocus()
    sys.exit(app.exec())
