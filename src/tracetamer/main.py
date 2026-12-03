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

import sys
import os
from contextlib import contextmanager, nullcontext
import numpy as np

# Set logging rules before importing PyQt6.
# Optionally, users can set QT_SCALE_FACTOR to adjust the scaling of the GUI for high-DPI displays.
# os.environ["QT_SCALE_FACTOR"] = "1.0"
os.environ["QT_LOGGING_RULES"] = "qt.qpa.window.*=false"
from datetime import datetime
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
    QInputDialog,
    QProgressDialog,
)
from PyQt6 import QtCore
import pandas as pd

# Import tab implementations:
# import tab1_load_preprocess
from . import tab0_pyqtgraph
from . import tab1_pyqtgraph

# Import both visualization options (matplotlib and pyqtgraph)
# import tab2_2Dvisualization
from . import tab2_pyqtgraph
from . import tab3_pyqtgraph

# import tab3_classvisualizer
from . import tab4_singletrace
from . import peaks
from . import misc
from .hdf_saving import WorkingHdf, staged_hdf_save


class App(QMainWindow):
    """Main application class for TraceTamer."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("TraceTamer")
        # Set initial size to screen dimensions
        screen = QApplication.primaryScreen()
        screen_geom = screen.geometry()
        self.setGeometry(0, 0, screen_geom.width(), screen_geom.height())
        self.showMaximized()
        self.base_title = "TraceTamer"

        self.hdf_filepath = None  # Track the currently open/created HDF5 file
        self.hdf_session = None

        # Keep track of which tabs are active
        self._active_tab = 0
        self.tab0active = True  # Tab 0 is always active
        self.tab1active = True  # Tab 1 is always active
        self.tab2active = False
        self.tab3active = False
        self.tab4active = False
        self.current_tab = 0
        self.selected = []

        # Use PyQtGraph for Tab 2&1 by default
        self.use_pyqtgraph = True

        # Initialize the GUI
        main_widget = QWidget(self)
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        button_layout = QHBoxLayout()
        layout.addLayout(button_layout)

        # Create Tab Widget
        self.tab_widget = QTabWidget()
        self.tab_widget.setDocumentMode(False)

        self.tab_widget.tabBar().setStyleSheet("""
            QTabBar::tab {
                background: #2f2f31;
                color: #c8c8c8;
                padding: 5px 11px;
                margin-right: 2px;
                border: 1px solid #454545;
                border-bottom: none;
            }

            QTabBar::tab:selected {
                background: #3b3b3f;
                color: #f2f2f2;
            }

            QTabBar::tab:hover:!selected:!disabled {
                background: #36363a;
                color: #e0e0e0;
            }

            QTabBar::tab:disabled {
                background: #2b2b2d;
                color: #7f7f7f;
            }
        """)
        layout.addWidget(self.tab_widget)

        # Create 5 tabs
        self.tab0 = QWidget()
        self.tab1 = QWidget()
        self.tab2 = QWidget()
        self.tab3 = QWidget()
        self.tab4 = QWidget()

        self.tab_widget.addTab(self.tab0, "Tab 0: Event extraction")
        self.tab_widget.addTab(self.tab1, "Tab 1: Histograms, HDF5 creation")
        self.tab_widget.addTab(self.tab2, "Tab 2: 2D Representation")
        self.tab_widget.addTab(self.tab3, "Tab 3: Class overview & Peak analysis")
        self.tab_widget.addTab(self.tab4, "Tab 4: Single event viewer")

        # Add tab0 content
        self.tab0_layout = QVBoxLayout(self.tab0)

        self.plot0 = tab0_pyqtgraph.EventExtractorPyQtGraph(parent=self)
        self.tab0_layout.addWidget(self.plot0)

        # Add tab1 content
        self.tab1_layout = QVBoxLayout(self.tab1)

        self.plot1 = tab1_pyqtgraph.LoadAndHistPyQtGraph(parent=self)
        self.tab1_layout.addWidget(self.plot1)

        # We'll init tab2 and tab3 on demand
        self.tab_widget.setTabEnabled(2, False)
        self.tab_widget.setTabEnabled(3, False)
        self.tab_widget.setTabEnabled(4, False)

        # Connect tab change event
        self.tab_widget.currentChanged.connect(self.on_tab_change)

        # Create buttons in the top layout
        self.load_button = QPushButton("Load HDF")
        self.load_button.clicked.connect(self.load_hdf_file)
        button_layout.addWidget(self.load_button)

        self.save_hdf_button = QPushButton("Save HDF5")
        self.save_hdf_button.clicked.connect(self.save_original_hdf)
        button_layout.addWidget(self.save_hdf_button)

        self.save_button = QPushButton("Save HDF as _ ")
        self.save_button.clicked.connect(lambda: self.save_hdf(saveas=True))
        button_layout.addWidget(self.save_button)

        self.show_attributes_button = QPushButton("Show Metadata")
        self.show_attributes_button.clicked.connect(self.show_attributes)
        button_layout.addWidget(self.show_attributes_button)

        self.reset_button = QPushButton("Reset/Restart Program")
        self.reset_button.clicked.connect(self.reset_program)
        button_layout.addWidget(self.reset_button)

        # self.flip_button = QPushButton("Flip Traces")
        # self.flip_button.clicked.connect(self.flip_traces)
        # button_layout.addWidget(self.flip_button)

        # # Add toggle button for matplotlib/pyqtgraph
        # self.toggle_viz_button = QPushButton(
        #     "Use PyQtGraph" if self.use_pyqtgraph else "Use Matplotlib"
        # )
        # self.toggle_viz_button.clicked.connect(self.toggle_visualization)
        # button_layout.addWidget(self.toggle_viz_button)

        self.show()

    @property
    def sample_rate_khz(self):
        """Acquisition rate of the loaded traces. Tab 1 owns and persists it."""
        return self.plot1.sample_rate_khz

    def on_tab_change(self, tabindex):
        """Handles tab change events."""
        if self.current_tab == 0:
            self.plot0.on_exit()
        saved = True
        if self.current_tab == 1:
            saved = self.save_hdf()
        elif self.current_tab in (2, 3, 4):
            saved = getattr(self, f"plot{self.current_tab}").on_exit()
        if saved is False:
            self.tab_widget.blockSignals(True)
            self.tab_widget.setCurrentIndex(self.current_tab)
            self.tab_widget.blockSignals(False)
            return

        if tabindex == 0:
            self.plot0.re_init()

        if tabindex == 1:
            if self.tab1active:
                self.plot1.import_hdf_data()
            # load the HDF file new

        if tabindex == 2:
            if not self.tab2active:
                self.init_tab2()
            else:
                self.plot2.re_init()

        elif tabindex == 3:
            if not self.tab3active:
                self.init_tab3()
            elif self.current_tab == 4:
                self.plot3.re_init(
                    peak_df_from_tab4=self.plot4.peak_df_name,
                    loadname=self.plot4.trace_source,
                )
            else:
                self.plot3.re_init()

        if tabindex == 4:
            trace_source = (
                getattr(self.plot3, "trace_source", "Raw traces")
                if self.current_tab == 3
                else getattr(getattr(self, "plot4", None), "trace_source", "Raw traces")
            )
            if self.current_tab == 2:
                comboindex = 1
            elif self.current_tab == 3:
                comboindex = 2
            else:
                comboindex = 0
            if not self.tab4active:
                self.init_tab4(init_combo=comboindex, trace_source=trace_source)
            else:
                if len(self.selected) == 1:
                    self.plot4.re_init(
                        initial_init=True,
                        init_combo=comboindex,
                        trace_idx=self.selected[0],
                        trace_source=trace_source,
                    )
                else:
                    self.plot4.re_init(
                        init_combo=comboindex,
                        initial_init=True,
                        trace_source=trace_source,
                    )
        self.current_tab = tabindex
        self.update_window_title()

    def init_tab2(self):
        """Initializes the second tab."""
        self.tab2_layout = QVBoxLayout(self.tab2)

        # Use PyQtGraph implementation if specified, otherwise use matplotlib
        self.plot2 = tab2_pyqtgraph.TraceVisualizerPyQtGraph(parent=self)

        self.tab2_layout.addWidget(self.plot2)
        self.tab2active = True

    def toggle_visualization(self):
        """Toggle between matplotlib and PyQtGraph for Tab 2"""
        self.use_pyqtgraph = not self.use_pyqtgraph
        self.toggle_viz_button.setText(
            "Use PyQtGraph" if self.use_pyqtgraph else "Use Matplotlib"
        )

        if self.tab2active:
            # Save current state
            current_df = None
            if hasattr(self, "plot2") and hasattr(self.plot2, "metadata_df"):
                current_df = self.plot2.metadata_df
                self.plot2.on_exit()

            # Remove old widget
            if self.plot2 is not None:
                self.plot2.deleteLater()

            # Clear layout
            while self.tab2_layout.count():
                item = self.tab2_layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()

            # Reinitialize with new implementation
            self.plot2 = tab2_pyqtgraph.TraceVisualizerPyQtGraph(parent=self)
            self.tab2_layout.addWidget(self.plot2)

            # Restore state if needed
            if current_df is not None:
                self.plot2.metadata_df = current_df

    def init_tab3(self):
        """Initializes the third tab."""
        self.tab3_layout = QVBoxLayout(self.tab3)
        self.plot3 = tab3_pyqtgraph.ClassVisualizer(parent=self)
        self.tab3_layout.addWidget(self.plot3)
        self.tab3active = True
        self.tab_widget.setTabEnabled(4, True)

    def init_tab4(self, trace_idx=0, init_combo=0, trace_source="Raw traces"):
        self.tab4_layout = QVBoxLayout(self.tab4)
        # add dimensionality dropdown
        self.plot4 = tab4_singletrace.SingleEventViewer(
            parent=self,
            trace_idx=trace_idx,
            init_combo=init_combo,
            trace_source=trace_source,
        )
        self.tab4_layout.addWidget(self.plot4)
        self.tab4active = True

    # -------------------------------
    # HDF5 Creation using PyTables
    # -------------------------------
    def create_hdf(self, folder=None, custom_path=None):
        """Creates a new HDF5 file with PyTables."""
        final_name = custom_path or self.new_hdf_path(folder)
        folder = os.path.dirname(final_name)
        with tb.open_file(final_name, mode="w") as f:
            f.create_group("/", "trace_data", "Trace Data")
            f.create_group("/", "trace_metadata", "Trace Metadata")
            f.create_group("/", "peak_data", "Peak Data")
            grp4 = f.create_group("/", "program_attributes", "Program Metadata")
            grp4._v_attrs.savepath = folder
            grp4._v_attrs.CreationDate = datetime.now().isoformat()
            grp4._v_attrs.processed = False

        self.hdf_filepath = final_name

    def new_hdf_path(self, folder=None):
        """Choose an unused analysis filename without creating a partial file."""
        date_str = datetime.now().strftime("%d%b%y")
        base_name = f"Analysis_{date_str}"
        final_name = os.path.join(folder or "", base_name + ".h5")
        suffix = 0
        while os.path.exists(final_name):
            suffix += 1
            final_name = os.path.join(folder or "", f"{base_name}_{suffix}.h5")
        return final_name

    def unlock_tabs(self):
        """Unlock tabs after creating a new HDF5 file."""
        self.tab_widget.setTabEnabled(2, True)
        self.tab_widget.setTabEnabled(3, True)

    def _iter_available_processed_trace_nodes(self, hdf_file):
        """Yield display labels and 2D array nodes from trace_data."""
        if not hasattr(hdf_file.root, "trace_data"):
            return

        trace_data_grp = hdf_file.root.trace_data
        list_of_nodes = []
        if hasattr(trace_data_grp, "processed_traces"):
            processed_grp = trace_data_grp.processed_traces
            for node in processed_grp._f_list_nodes():
                if getattr(node, "ndim", None) == 2 and hasattr(node, "read"):
                    list_of_nodes.append((node._v_name, node))

        if hasattr(trace_data_grp, "denoised_traces"):
            denoised_supergrp = trace_data_grp.denoised_traces
            for subgroup in denoised_supergrp._f_list_nodes():
                subgroup_name = subgroup._v_name
                for node in subgroup._f_list_nodes():
                    if getattr(node, "ndim", None) == 2 and hasattr(node, "read"):
                        print(
                            f"Found 2D array node: {node._v_name} in subgroup: {subgroup_name}"
                        )
                        list_of_nodes.append(
                            (f"{node._v_name} ({subgroup_name})", node)
                        )
        return list_of_nodes

    def get_processed_trace_options(self):
        """Return the available 2<D trace array labels."""
        hdf_filepath = self.hdf_filepath
        if not hdf_filepath or not os.path.exists(hdf_filepath):
            return []

        with tb.open_file(hdf_filepath, mode="r") as f:
            return [x[0] for x in self._iter_available_processed_trace_nodes(f)]

    def load_raw_traces(self, mode="all", ids=None, trace_source="Raw traces"):
        """Read all or selected event IDs from a raw or named denoised source.

        Returns a dictionary keyed by trace name, or one array in single mode.
        Missing IDs are omitted in selected mode, as with sparse denoised data.
        """
        hdf_filepath = self.hdf_filepath
        if not hdf_filepath or not os.path.exists(hdf_filepath):
            raise FileNotFoundError(f"No valid HDF file found at {hdf_filepath}")
        # Open the file in read mode
        if mode == "single":
            # check if ids is a list
            if isinstance(ids, list):
                if len(ids) > 1:
                    print(
                        "Warning: single mode selected but multiple IDs provided. Only the first ID will be loaded."
                    )
                    id = ids[0]  # Only keep the first ID
                if len(ids) == 1:
                    id = ids[0]
            else:
                try:
                    id = int(ids)
                except (ValueError, TypeError):
                    raise ValueError(f"Invalid ID format: {ids}")

        traces = {}
        with tb.open_file(hdf_filepath, mode="r") as f:
            # Navigate to the raw_traces group
            raw_traces = (
                f.root.trace_data.raw_traces
                if trace_source == "Raw traces"
                else f.root.trace_data.denoised_traces._f_get_child(trace_source)
            )
            # List all traces
            if mode == "all":
                trace_names = [node._v_name for node in raw_traces._f_list_nodes()
                               if node._v_name.startswith("trace_")]
                # PyTables lists children by node name, which puts trace_10
                # before trace_2.  Keep the dictionary in numeric trace order
                # because callers such as the denoiser convert its values to a
                # list and use the list position as the trace ID.
                trace_names.sort(key=lambda name: int(name.rsplit("_", 1)[1]))
            elif mode == "selected" and ids:
                trace_names = [f"trace_{id_}" for id_ in ids]
            elif mode == "single" and ids:
                trace_names = [f"trace_{id}"]
            else:
                trace_names = []
                print(
                    "No valid mode or IDs provided. Returning empty dictionary. (load_raw_traces function)"
                )
            # Load each trace as a numpy array
            for name in trace_names:
                if mode == "selected" and name not in raw_traces:
                    continue
                trace = raw_traces._f_get_child(name)
                traces[name] = trace.read()  # Load data as a numpy array
        if mode == "single" and traces:
            # Return only the first trace if in single mode
            return list(traces.values())[0]

        else:
            return traces

    def load_processed_traces(
        self,
        load_filtered=False,
        load_cut=False,
        trace_type=None,
    ):
        """Load one of the available 2D trace arrays by display label."""
        hdf_filepath = self.hdf_filepath
        if not hdf_filepath or not os.path.exists(hdf_filepath):
            raise FileNotFoundError(f"No valid HDF file found at {hdf_filepath}")

        with tb.open_file(hdf_filepath, mode="r") as f:
            available_traces = self._iter_available_processed_trace_nodes(f)

            if not available_traces:
                raise ValueError(
                    "No 2D trace arrays found under /trace_data/processed_traces or /trace_data/denoised_traces."
                )

            target_trace_type = trace_type
            if target_trace_type is None:
                if load_filtered:
                    target_trace_type = "filtered_traces"
                elif load_cut:
                    target_trace_type = "cut_traces"
                else:
                    target_trace_type = available_traces[0][0]

            for label, node in available_traces:
                if label == target_trace_type:
                    return node.read()

        available_labels = ", ".join(label for label, _ in available_traces)
        raise ValueError(
            f"Requested trace type not found: {target_trace_type}. Available trace types: {available_labels}"
        )

    def save_peak_df(self, object=None, name=None, _staged=False):
        """
        Saves the current DataFrame to the HDF5 file under /peak_data with the given name.
        If a table with the same name already exists, it will be overwritten.
        """
        hf_path = self.hdf_filepath
        if not hf_path or not os.path.exists(hf_path):
            self.warning("No HDF5 file found. Create or load a file first.")
            return False
        # Save the peak DataFrame from tab3 if it exist
        if self.current_tab == 3:
            if not hasattr(self.plot3, "peak_df") or self.plot3.peak_df is None:
                return True
            else:
                df = self.plot3.peak_df
        elif self.current_tab == 4:
            print("Saving peak_df from tab4")
            if not hasattr(self.plot4, "peak_df") or self.plot4.peak_df is None:
                return True
            else:
                df = self.plot4.peak_df
                print("Get peak_df from tab4")
        else:
            return
        # Prompt for a filename with a default value
        if object is None:
            object = self  # Use self as the parent if no object is provided
        if name == None:
            default_text = (
                "peak_df_1"  # Use self as the parent if no object is provided
            )
            text, ok = QInputDialog.getText(
                object, "Save peak DataFrame", "Enter a filename:", text=default_text
            )
            if not ok:
                self.warning("No filename provided. Peak DataFrame not saved.")
                return False
        elif name == "old":
            text = self.plot3.peak_df_name
        else:
            text = name
        text = text.replace(" ", "_")  # Remove spaces for compatibility
        # Define the full path in the HDF5 structure
        table_path = f"/peak_data/{text}"
        try:
            context = (
                nullcontext(hf_path)
                if _staged
                else self.hdf_update()
            )
            with context as working_path, pd.HDFStore(working_path, mode="r+") as store:
                source = self.plot3 if self.current_tab == 3 else self.plot4
                metadata = getattr(source, "metadata_df", None)
                metadata_key = "/trace_metadata/trace_metadata_table"
                if metadata is None and metadata_key in store:
                    metadata = store[metadata_key]
                hdf_peak_df = peaks.prepare_peak_df_for_hdf(
                    peaks.normalize_peak_df(df, metadata)
                )
                if hdf_peak_df.empty:
                    store.put(table_path, hdf_peak_df, format="fixed")
                else:
                    store.put(table_path, hdf_peak_df, format="table", data_columns=True)
                table_attrs = store.get_storer(table_path).attrs
                table_attrs.coordinate_system = peaks.PEAK_COORDINATE_SYSTEM
                table_attrs.plot_slope = bool(getattr(source, "peak_plot_slope", False))
                table_attrs.anchor_amplitude = bool(
                    getattr(source, "peak_anchor_amplitude", False)
                )
                fit_parameters = getattr(
                    source,
                    "peak_fit_parameters",
                    df.attrs.get("fit_parameters", peaks.bigaussian_parameters()),
                )
                table_attrs.fit_parameters = peaks.bigaussian_parameters(fit_parameters)
                fit_df = None
                if self.current_tab == 3:
                    fit_df = getattr(self.plot3, "peak_fit_df", None)
                elif self.current_tab == 4:
                    fit_df = getattr(self.plot4, "peak_fit_df", None)
                fit_key = peaks.peak_fit_key(text)
                if fit_df is not None and not fit_df.empty:
                    hdf_fit_df = peaks.prepare_peak_fit_df_for_hdf(fit_df)
                    store.put(fit_key, hdf_fit_df, format="table", data_columns=True)
                    store.get_storer(fit_key).attrs.coordinate_system = peaks.PEAK_COORDINATE_SYSTEM
                elif fit_key in store:
                    store.remove(fit_key)
            # Store the name for future reference
            self.plot3.peak_df_name = text
            if hasattr(self, "plot4"):
                self.plot4.peak_df_name = text
            if not _staged:
                print(f"DataFrame saved as {table_path} in {hf_path}")
            return True

        except Exception as e:
            self.warning(f"Error saving peak DF to HDF: {e}")
            return False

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
            # check if df_ has column "initialstart"
            if "cut_start" not in df_.columns:
                # copy values from "start" to "initialstart"
                df_["cut_start"] = df_["start"]
            metrics = ["Event duration (us)", "Mean event current (nA)",
                       "Peak current value (nA)", "Event charge deficit (fC)"]
            # Repair legacy missing metrics without rebuilding processed arrays
            # or writing to the user's file during a read.
            if all(column in df_ for column in metrics):
                fields = metrics + ["start", "stop", "fulllength"]
                missing = ~np.isfinite(df_.reindex(columns=fields).to_numpy(dtype=float)).all(axis=1)
                missing |= (df_["start"] < 0) | (df_["stop"] <= df_["start"])
                if "fulllength" in df_:
                    missing |= df_["stop"] > df_["fulllength"]
                if missing.any():
                    with tb.open_file(hf_path, mode="r") as hdf:
                        raw = hdf.root.trace_data.raw_traces
                        rate = getattr(hdf.root.program_attributes._v_attrs,
                                       "sample_rate_khz", self.sample_rate_khz)
                        for index in df_.index[missing]:
                            name = f"trace_{index}"
                            if name not in raw:
                                continue
                            trace = raw._f_get_child(name).read()
                            values = misc.event_metadata(trace, rate,
                                                         df_.at[index, "start"], df_.at[index, "stop"])
                            for column, value in values.items():
                                df_.loc[index, column] = value
                            if pd.isna(df_.at[index, "cut_start"]):
                                df_.at[index, "cut_start"] = values["start"]
            return df_

        except Exception as e:
            self.warning(f"Error loading DF from HDF: {e}")
            return None

    def create_category(self, label=None, n=None, returnlabel=True):
        """
        Create a checkbox for a category with integer code n.
        Stores it in self.checkboxes in ascending order of n.
        Then calls update_positions() to place them.

        We keep misc.increase_checkboxsize(box) for resizing the checkbox,
        but remove old step-by-step insertion logic and calls to resize_font/draw_idle.
        """
        # Build the label if not provided
        if n is None:
            self.warning("Category code not provided. Please provide a category code.")
        if label is None:
            label = "str(n)"

        # Check if label already has the proper format "n: ..."
        expected_prefix = f"{n}: "
        full_label = f"{n}: {label}" if not label.startswith(expected_prefix) else label

        # write to HDF as active category
        hf_path = self.hdf_filepath
        with self.hdf_update(protected=False), tb.open_file(hf_path, mode="r+") as f:
            catgrp = f.root.program_attributes.active_categories
            # check if the category already exists, raise warning
            if f"cat_{n}" not in catgrp:
                cat_subgroup = f.create_group(catgrp, f"cat_{n}", f"Category {n}")
                if n == 10:
                    cat_subgroup._v_attrs.active = False
                else:
                    cat_subgroup._v_attrs.active = True
                cat_subgroup._v_attrs.display_name = full_label
        if returnlabel:
            return full_label

    def delete_categories(self, category_ids, metadata_df):
        """Persist reassignment before removing the corresponding category definitions."""
        category_ids = set(category_ids)
        if category_ids & {11, 12}:
            raise ValueError("The combined event views cannot be deleted.")
        if metadata_df["category"].isin(category_ids).any():
            raise ValueError("Move the events out of a category before deleting it.")
        if not category_ids:
            return
        backups = {}
        with tb.open_file(self.hdf_filepath, mode="r") as hdf:
            root = hdf.root.program_attributes.active_categories
            for number in category_ids:
                node = root._f_get_child(f"cat_{number}")
                backups[number] = (
                    node._v_title,
                    {key: node._v_attrs[key] for key in node._v_attrs._f_list("user")},
                )
        key = "/trace_metadata/trace_metadata_table"
        with self.hdf_update(protected=False), pd.HDFStore(self.hdf_filepath, mode="a") as store:
            original = store[key]
            try:
                store.put(
                    key,
                    metadata_df.loc[:, original.columns],
                    format="table",
                    data_columns=True,
                )
            except Exception:
                store.put(key, original, format="table", data_columns=True)
                raise
        try:
            with self.hdf_update(protected=False), tb.open_file(self.hdf_filepath, mode="r+") as hdf:
                root = hdf.root.program_attributes.active_categories
                for number in category_ids:
                    hdf.remove_node(root, f"cat_{number}")
        except Exception:
            # Restore definitions and assignments together if deletion fails.
            with tb.open_file(self.hdf_filepath, mode="r+") as hdf:
                root = hdf.root.program_attributes.active_categories
                for number, (title, attributes) in backups.items():
                    if f"cat_{number}" not in root:
                        node = hdf.create_group(root, f"cat_{number}", title)
                        for name, value in attributes.items():
                            node._v_attrs[name] = value
            with pd.HDFStore(self.hdf_filepath, mode="a") as store:
                store.put(key, original, format="table", data_columns=True)
            raise

    def delete_empty_categories(self, metadata_df):
        """Remove unused numbered categories; preserve built-in category/view entries."""
        occupied = set(metadata_df["category"].dropna())
        empty = [
            number
            for number, *_ in (self.get_categories() or [])
            if 1 <= number <= 9 and number not in occupied
        ]
        self.delete_categories(empty, metadata_df)
        return empty

    def get_categories(self, getlength=False, onlygetactive=False):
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
                if not onlygetactive or (onlygetactive and is_active):
                    cat_list.append(info)
            # sort by cat_id
        cat_list.sort(key=lambda x: x[0])
        return cat_list

    # -------------------------------
    # HDF5 Loading using PyTables
    # -------------------------------
    def start_hdf_session(self, filename):
        """Route all tabs to one working copy, preserving the published file."""
        if self.hdf_session is not None:
            if os.path.normcase(os.path.abspath(filename)) in {
                os.path.normcase(self.hdf_session.path),
                os.path.normcase(str(self.hdf_session.destination)),
            }:
                return True
            self.warning("Finish the current analysis before opening another file.")
            return False
        try:
            self.hdf_session = WorkingHdf(filename)
        except (OSError, ValueError) as exc:
            self.warning(f"Could not create a working copy: {exc}")
            return False
        self.hdf_filepath = self.hdf_session.path
        self.update_window_title()
        return True

    @contextmanager
    def hdf_update(self, protected=True):
        """Routine session writes need no copy; legacy/bulk writes retain staging."""
        session = self.hdf_session
        working = session is not None and self.hdf_filepath == session.path
        context = (nullcontext(self.hdf_filepath) if working or not protected else
                   staged_hdf_save(self.hdf_filepath, source=self.hdf_filepath))
        try:
            with context as path:
                yield path
        except Exception:
            if working:
                session.uncertain = True
            raise

    def publish_hdf_session(self, destination=None, finish=False):
        """Preserve the session and offer a separate file if replacement is unsafe."""
        session = self.hdf_session
        if session is None:
            return True
        try:
            session.publish(destination, finish=finish)
        except (OSError, ValueError) as exc:
            self.warning(f"Could not save over the analysis: {exc}\n"
                         "Your working file is retained. Choose a separate file, or cancel to keep working.")
            filename, _ = QFileDialog.getSaveFileName(
                self, "Save analysis to a separate file",
                str(session.destination.with_stem(session.destination.stem + "_recovered")),
                "HDF5 files (*.h5 *.hdf5)",
            )
            if not filename or os.path.normcase(os.path.abspath(filename)) in {
                os.path.normcase(str(session.destination)),
                os.path.normcase(os.path.abspath(session.path)),
            }:
                return False
            try:
                session.publish(filename, finish=finish)
            except (OSError, ValueError) as retry_exc:
                self.warning(f"Save failed: {retry_exc}\nWorking file retained at {session.path}")
                return False
        if finish:
            self.hdf_filepath = str(session.destination)
            self.hdf_session = None
        self.update_window_title()
        return True

    def discard_hdf_session(self):
        if self.hdf_session is not None:
            self.hdf_session.discard()
            self.hdf_filepath = str(self.hdf_session.destination)
            self.hdf_session = None

    def load_hdf_file(self):
        """Loads an existing HDF5 file."""
        if self.current_tab not in (0, 1):
            self.warning(
                "Please load the HDF5 file in Event extraction or Load and Histogram."
            )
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

            if not self.start_hdf_session(filename):
                return

        except Exception as e:
            self.warning(f"Failed to load file:\n{e}")
            return
        self.plot0.block_sending()
        self.plot1.import_hdf_data()

        # show warning when people try to load in later tab

    def show_attributes(self):
        """Displays the attributes stored in the /program_attributes group of the HDF5 file."""
        if not self.hdf_filepath or not os.path.exists(self.hdf_filepath):
            self.warning("No HDF5 file loaded. Cannot display attributes.")
            return

        try:
            with tb.open_file(self.hdf_filepath, mode="r") as f:
                if not hasattr(f.root, "program_attributes"):
                    self.warning("No /program_attributes group found in HDF5 file.")
                    return

                attrs = f.root.program_attributes._v_attrs
                path = self.hdf_session.destination if self.hdf_session else self.hdf_filepath
                attr_text = f"File Path: {path}\n"
                attr_text += "\n--- HDF5 Attributes ---\n"
                for name in attrs._v_attrnamesuser:
                    val = getattr(attrs, name)
                    attr_text += f"{name}: {val}\n"
                if hasattr(
                    f.root.program_attributes, "eventfinder_analysis_parameters"
                ):
                    # Show additional attributes if they exist
                    attr_text += "\n--- Event finder parameters ---\n"
                    additional_attrs = (
                        f.root.program_attributes.eventfinder_analysis_parameters._v_attrs
                    )
                    for name in additional_attrs._v_attrnamesuser:
                        val = getattr(additional_attrs, name)
                        attr_text += f"{name}: {val}\n"

            # Show in a larger, selectable dialog
            from PyQt6.QtWidgets import QDialog, QTextEdit

            dialog = QDialog(self)
            dialog.setWindowTitle("File Metadata")
            dialog.setGeometry(100, 100, 600, 400)

            text_edit = QTextEdit(dialog)
            text_edit.setText(attr_text.strip())
            text_edit.setReadOnly(True)

            layout = QVBoxLayout(dialog)
            layout.addWidget(text_edit)
            dialog.exec()

        except Exception as e:
            self.warning(f"Error reading attributes: {e}")

    def update_window_title(self):
        """Show the input folder in Tab 0 and the analysis filename in later tabs."""
        folder = self.plot0.input_folder
        if folder and (self.current_tab == 0 or not self.hdf_filepath):
            self.setWindowTitle(f"{self.base_title} - {folder}")
        elif self.hdf_filepath:
            hdf_filename = os.path.basename(
                self.hdf_session.destination if self.hdf_session else self.hdf_filepath
            )
            self.setWindowTitle(f"{self.base_title} - {hdf_filename}")
        else:
            self.setWindowTitle(self.base_title)

    # -------------------------------
    # HDF5 Saving using PyTables
    # -------------------------------
    def save_original_hdf(self):
        """Publish current edits while retaining the working session."""
        if not self.hdf_filepath:
            self.warning("Load an HDF5 file or complete preprocessing before saving.")
            return False
        progress = QProgressDialog("Saving HDF5...", "", 0, 0, self)
        progress.setWindowTitle("Save HDF5")
        progress.setCancelButton(None)
        progress.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()
        QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        try:
            return self.save_hdf() and self.publish_hdf_session()
        finally:
            progress.close()
            progress.deleteLater()

    def save_hdf(self, saveas=False, include_peaks=None):
        """Write pending settings, peaks and metadata, preserving the published file."""
        original_path = self.hdf_filepath
        filename = original_path
        if saveas:
            filename, _ = QFileDialog.getSaveFileName(
                self, "Save HDF5 File", "", "HDF5 files (*.h5 *.hdf5)"
            )
            if not filename:
                return False

        # Before pre-processing there is no analysis file to update.
        if not filename:
            return True
        if include_peaks is None:
            include_peaks = self.current_tab in (3, 4)
            if self.current_tab == 4 and self.plot4.prepare_save() is False:
                return False
        peak_names = {
            number: getattr(getattr(self, f"plot{number}", None), "peak_df_name", None)
            for number in (3, 4)
        }
        try:
            context = (self.hdf_update() if self.hdf_session or not saveas else
                       staged_hdf_save(filename, source=original_path))
            with context as working_path:
                try:
                    if original_path is None:
                        self.create_hdf(custom_path=working_path)
                    self.hdf_filepath = working_path
                    self.plot1.persist_dna_level(raise_on_error=True)
                    self.plot1.write_settings_to_hdf(working_path)
                    if include_peaks:
                        source = getattr(self, f"plot{self.current_tab}")
                        peak_name = (
                            getattr(source, "peak_df_name", None)
                            or ("peak_df_tab4" if self.current_tab == 4 else "peak_df_1")
                        )
                        if self.save_peak_df(name=peak_name, _staged=True) is False:
                            raise OSError("Peak data could not be saved.")
                    with pd.HDFStore(working_path, mode="a") as store:
                        plot = getattr(self, f"plot{self.current_tab}", None)
                        df = (
                            getattr(plot, "metadata_df", None)
                            if self.current_tab
                            else None
                        )
                        if df is not None:
                            store.put(
                                "/trace_metadata/trace_metadata_table",
                                df,
                                format="table",
                                data_columns=True,
                            )
                finally:
                    self.hdf_filepath = original_path
        except Exception as e:
            if include_peaks:
                for number, name in peak_names.items():
                    plot = getattr(self, f"plot{number}", None)
                    if plot is not None:
                        plot.peak_df_name = name
            self.warning(f"Failed to save updated DF: {e}")
            return False
        if self.hdf_session:
            return self.publish_hdf_session(filename) if saveas else True
        self.hdf_filepath = filename
        self.update_window_title()
        return True

    def reset_program(self):
        """Save the analysis, or confirm discarding extraction progress, then restart."""
        plot2 = getattr(self, "plot2", None)
        if plot2 and (plot2.clustering_is_running() or plot2.embedding_is_running()):
            self.warning("Wait for the background analysis to finish before restarting.")
            return
        if not self.hdf_filepath:
            reply = QMessageBox.question(
                self,
                "Restart without an HDF5 file?",
                "An HDF5 file has not been created yet. Until you create one in Tab 1, "
                "all progress from event extraction may be discarded when restarting."
                "\n\nDo you want to continue and restart the program?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        elif not self.save_hdf():
            self.warning("Save failed. Reset cancelled.")
            return
        if not self.publish_hdf_session(finish=True):
            return
        self._restart_saved = True
        QtCore.QProcess.startDetached(sys.executable, sys.orig_argv[1:])
        self.close()

    def closeEvent(self, event):
        """
        Override the closeEvent to save the peak DataFrame before exiting.
        """
        plot2 = getattr(self, "plot2", None)
        if plot2 is not None and plot2.embedding_is_running():
            event.ignore()
            plot2.cancel_embedding()
            if not getattr(self, "_closing_after_embedding", False):
                self._closing_after_embedding = True
                plot2.embedding_thread.finished.connect(self._close_after_embedding)
            return
        if plot2 is not None and plot2.clustering_is_running():
            # Estimators cannot be interrupted inside fit_predict. Discard the
            # result and finish closing once their worker has stopped safely.
            event.ignore()
            if not getattr(self, "_closing_after_clustering", False):
                self._closing_after_clustering = True
                plot2.cancel_clustering()
                plot2.clustering_progress.setLabelText(
                    "Finishing clustering before closing..."
                )
                plot2.clustering_progress.setCancelButton(None)
                plot2.clustering_progress.show()
                plot2.clustering_thread.finished.connect(self._close_after_clustering)
            return
        if getattr(self, "_restart_saved", False):
            event.accept()
            return
        if self.hdf_filepath:
            reply = QMessageBox.question(
                self,
                "Exit Confirmation",
                "Do you want to save your changes to the HDF before exiting?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )

            if reply == QMessageBox.StandardButton.Yes:
                if self.current_tab == 4:
                    prepare = getattr(self.plot4, "prepare_save", self.plot4.update_df)
                    if prepare() is False:
                        event.ignore()
                        return
                    success = self.save_hdf(include_peaks=True)
                else:
                    success = self.save_hdf()
                # Call your custom save function
                if success and self.publish_hdf_session(finish=True):
                    print("Data saved successfully.")
                    event.accept()

                else:
                    print("Data was not saved. Try saving manually")
                    event.ignore()
            elif reply == QMessageBox.StandardButton.No:
                try:
                    self.discard_hdf_session()
                except OSError as exc:
                    self.warning(f"Could not remove the working file: {exc}")
                    event.ignore()
                    return
                event.accept()  # Close without saving
            else:
                event.ignore()  # Cancel the close event
        else:
            event.accept()

    def _close_after_clustering(self):
        self._closing_after_clustering = False
        self.close()

    def _close_after_embedding(self):
        self._closing_after_embedding = False
        self.close()

    # -------------------------------
    # Show Warning Helper
    # -------------------------------
    def warning(self, message):
        QMessageBox.warning(self, "Warning", message)


# Suppress specific warnings
def suppress_qt_warnings(msg_type, context, message):
    if isinstance(message, bytes):
        message = message.decode()
    if (
        message.startswith("QObject")
        or message.startswith("QBasicTimer")
        or message.startswith("qt.qpa.qwindow")
        or message.startswith("SetProcess")
    ):
        return
    print(message)  # Show other warnings


QtCore.qInstallMessageHandler(suppress_qt_warnings)

def main(argv=None):
    """Start the interface. The ``tracetamer`` command calls this.

    Returns the process exit status rather than calling sys.exit, so that it
    can also be called from a script or a test without ending the interpreter.
    """
    app = QApplication(argv if argv is not None else sys.argv)
    app.styleHints().setColorScheme(QtCore.Qt.ColorScheme.Dark)
    window = App()
    window.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
    window.setFocus()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
