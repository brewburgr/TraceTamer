import sys
import h5py
import pandas as pd
import numpy as np
import matplotlib

from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QToolBar,
    QFileDialog,
    QMessageBox,
    QHBoxLayout,
    QPushButton,
    QComboBox,
    QCheckBox,
    QLineEdit,
    QLabel,
    QDialog,
    QGroupBox,
)
from PyQt6.QtGui import QAction
from PyQt6.QtCore import Qt
import time
import misc
import peaks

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

    def mousePressEvent(self, ev):
        """
        Called for any mouse press in this ViewBox.
        We'll see it even if the user clicks empty space or a marker.
        """
        self.time = 0
        if time.time() - self.time < 0.2:
            return
        # 1) If we are already dragging a marker, stop it immediately
        if self.main_window.dragging:
            self.main_window.stop_dragging()

        elif self.main_window.delete_peak:
            # get click position
            pos = ev.scenePos()
            mouse_point = self.mapSceneToView(pos)  # Convert to data coordinates
            x_click, y_click = mouse_point.x(), mouse_point.y()
            for area in self.main_window.peak_areas:
                if area[0] <= x_click <= area[1]:
                    self.main_window.remove_peak(area[2])
                    break

            self.main_window.delete_peak = False
            # reset Button
            self.main_window.btn_remove_peak.setStyleSheet("background-color: None")
        # 2) Pass the event to the parent so that if the user clicked on a marker,
        #    the scatterPlotItem can handle it (possibly starting a new drag).
        else:
            super().mousePressEvent(ev)
        self.time = time.time()


class SingleEventViewer(QWidget):
    def __init__(self, parent=None, trace_idx=0, init_combo=0):
        super().__init__(parent)
        self.parent = parent
        # self.setWindowTitle("PyQt6 + pyqtgraph: Click-to-Start/Stop Marker Drag")
        self.trace_idx = trace_idx
        self.add_peak_left = False
        self.add_peak_right = False
        self.delete_peak = False
        self.peak_areas = []
        # ---------------------
        # 1) Load the Data
        # ---------------------
        # freeze combobox action
        self.load_dfs()
        self.init_gui()
        self.re_init(init_combo, initial_init=True)

    def re_init(self, trace_idx=None, init_combo=None, initial_init=False):
        if trace_idx is not None:
            self.trace_idx = trace_idx
        if initial_init:
            self.init_combo(init_combo)
            self.load_dfs()
        elif init_combo is not None:
            self.init_combo(init_combo)
        else:
            # Ensure we have the latest data from parent
            self._sync_with_parent()

        self.edit_goto.setPlaceholderText(f"Trace ID, currently  #{self.trace_idx}")
        self.load_data()
        self.plot_trace()
        self.peakaddeddeleted = False
        self.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

    def switch_trace(self, trace_idx):
        """Lightweight trace switching without reloading dataframes"""
        self.trace_idx = trace_idx
        self.edit_goto.setPlaceholderText(f"Trace ID, currently  #{self.trace_idx}")
        self.load_data()
        self.plot_trace()
        self.peakaddeddeleted = False
        self.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

    def init_combo(self, init_combo=None):
        # get active categories
        cats = self.parent.get_categories()
        cat_ids = [x[0] for x in cats]
        catnames = [x[1] for x in cats]
        # remove current items
        self.combo_select.clear()
        self.combo_select.addItems(["All traces", "Currently selected"] + catnames)
        if init_combo is not None:
            if init_combo < 2:
                self.combo_select.setCurrentIndex(init_combo)
            elif init_combo == 2:
                current_cat = self.parent.plot3.current_category
                # find the index of the category, separating string at ":"
                for i, cat_id in enumerate(cat_ids):
                    if cat_id == current_cat:
                        self.combo_select.setCurrentIndex(i + 2)
                        break

        else:  # default to all traces
            self.combo_select.setCurrentIndex(0)

    def init_gui(self):
        # Main vertical layout for everything
        self.layout = QVBoxLayout(self)
        #
        # --------------------------
        #  TOP ROW (Navigation)
        # --------------------------
        top_row = QHBoxLayout()
        self.layout.addLayout(top_row)

        # 1) Button: Previous trace
        self.btn_back = QPushButton("(<-/Q) Prev")
        self.btn_back.clicked.connect(self.on_prev_trace)
        top_row.addWidget(self.btn_back)

        # 2) Dropdown: "All traces", "Current category", "Currently selected"
        self.combo_select = QComboBox()
        self.combo_select.currentIndexChanged.connect(self.on_combo_change)
        top_row.addWidget(self.combo_select)
        # trigger selection once

        # 3) Textfield + "Go" button
        self.edit_goto = QLineEdit()
        self.edit_goto.setPlaceholderText(f"Trace ID, current {self.trace_idx}")
        top_row.addWidget(self.edit_goto)
        self.edit_goto.returnPressed.connect(self.on_goto_trace)

        self.btn_goto = QPushButton("Go (Enter)")
        self.btn_goto.clicked.connect(self.on_goto_trace)
        top_row.addWidget(self.btn_goto)

        ### add checkbutton for hiding shadowing of peaks etc
        self.check_hide = QCheckBox("Shadowing active")
        self.check_hide.setChecked(True)
        self.check_hide.stateChanged.connect(self.plot_trace)
        top_row.addWidget(self.check_hide)

        # 4) Button: Next trace
        self.btn_forward = QPushButton("Next (->/E)")
        self.btn_forward.clicked.connect(self.on_next_trace)
        top_row.addWidget(self.btn_forward)

        #
        # --------------------------
        #  PLOT AREA
        # --------------------------
        self.custom_vb = CustomViewBox(main_window=self)
        self.plot_item = pg.PlotItem(viewBox=self.custom_vb)
        self.plot_widget = pg.PlotWidget(plotItem=self.plot_item)
        self.plot_widget.setBackground("w")
        self.layout.addWidget(self.plot_widget)

        # Default marker colors, drag color, etc.
        self.default_colors = ["blue", "black", "green", "orange"]
        self.drag_color = "red"
        self.dragging = False
        self.selected_marker_index = None

        #
        # --------------------------
        #  BOTTOM ROW (Peak Editing)
        # --------------------------
        bottom_row = QHBoxLayout()
        self.layout.addLayout(bottom_row)

        # 1) "Reset positions" button
        self.btn_reset_positions = QPushButton("Reset positions")
        self.btn_reset_positions.clicked.connect(self.on_reset_positions)
        bottom_row.addWidget(self.btn_reset_positions)

        # 2) "Add peak" button
        self.btn_add_peak = QPushButton("Add peak (A)")
        self.btn_add_peak.clicked.connect(self.on_add_peak)
        bottom_row.addWidget(self.btn_add_peak)

        # 3) "Remove peak" button
        self.btn_remove_peak = QPushButton("Delete peak (D)")
        self.btn_remove_peak.clicked.connect(self.on_remove_peak)
        bottom_row.addWidget(self.btn_remove_peak)

        # text for explaining r and s commands
        self.label = QLabel("R: move right event limit\nW: move left event limit")
        bottom_row.addWidget(self.label)

        # recalculate start stop
        self.btn_recalc = QPushButton("Recalculate start/ \n end of trace (all)")
        self.btn_recalc.clicked.connect(self.recalc)
        bottom_row.addWidget(self.btn_recalc)

        # Update all peak positions
        self.btn_peak_positions = QPushButton(
            "Update peak minima (argmin) \n and integrals (all traces)"
        )
        self.btn_peak_positions.clicked.connect(self.update_all_peak_positions)
        bottom_row.addWidget(self.btn_peak_positions)

        # Reset view button
        self.btn_reset_view = QPushButton("Reset view (V)")
        self.btn_reset_view.clicked.connect(self.do_autorange)
        bottom_row.addWidget(self.btn_reset_view)

        # 4) Checkbox: "Auto-update on trace-switch" checked by default
        self.check_auto_update = QCheckBox("Auto-update on trace-/tab-switch")
        self.check_auto_update.setChecked(True)
        bottom_row.addWidget(self.check_auto_update)

        # 5) "Update DF" button (manual)
        self.btn_update_df = QPushButton("Update DF")
        self.btn_update_df.clicked.connect(self.manual_update_df)
        bottom_row.addWidget(self.btn_update_df)

    def load_dfs(self):
        # load peak_df if available
        """Load metadata DataFrame"""
        self.metadata_df = self.parent.load_metadata_df()
        # Pick a trace to plot
        """Load peak DataFrame"""
        self.peak_df_name = self.parent.plot3.peak_df_name
        if self.peak_df_name == "":
            # Try to automatically load peak data if available
            try:
                dialog = peaks.LoadPeaksDialog(self.parent.plot3)
                x = dialog.run(
                    peakbutton=False
                )  # Don't show button warning for missing peaks
                if x == "Load2":
                    # Multiple peak datasets available - show dialog
                    if dialog.exec():
                        self.peak_df_name = self.parent.plot3.peak_df_name
                        self.peak_df = self.parent.plot3.peak_df
                        print(f"Loaded peak DataFrame: {self.peak_df_name}")
                    else:
                        # User cancelled or no selection made - create dummy
                        self._create_dummy_peak_df()

                elif x == "Load1":
                    # Single peak dataset automatically loaded
                    self.peak_df_name = self.parent.plot3.peak_df_name
                    self.peak_df = self.parent.plot3.peak_df
                    print(f"Auto-loaded peak DataFrame: {self.peak_df_name}")
                elif x == "Load0":
                    # No peak data available - create dummy
                    self._create_dummy_peak_df()
                else:
                    # Any other case or None - create dummy
                    self._create_dummy_peak_df()
            except Exception as e:
                print(f"Error auto-loading peak data: {e}")
                self._create_dummy_peak_df()
        else:
            with pd.HDFStore(self.parent.hdf_filepath, mode="r") as store:
                df = store[f"/peak_data/{self.peak_df_name}"]
                self.peak_df = df
                # Ensure parent also has the same data
                self.parent.plot3.peak_df = df.copy()
                self.parent.plot3.peak_df_name = self.peak_df_name
                print(f"Loaded peak DataFrame: {self.peak_df_name}")

    def _create_dummy_peak_df(self):
        """Create a dummy peak dataframe when no peak data is available"""
        self.peak_df = pd.DataFrame(
            columns=[
                "trace_id",
                "peak_id",
                "peak_position",
                "peak_heights",
                "left_index",
                "right_index",
                "modified_tab4",
            ],
            dtype=object,
        )
        # dummy entry to avoid error
        self.peak_df.loc[0] = [-1, 0, 0, 0, 0, 0, "Dummy"]
        # Set the peak_df_name and save with specific name for tab4
        self.peak_df_name = "peak_df_tab4"
        self.parent.plot3.peak_df_name = "peak_df_tab4"
        self.parent.plot3.peak_df = self.peak_df.copy()

        # Save to HDF file
        try:
            self.parent.save_peak_df(name="peak_df_tab4")
            print("Created and saved dummy peak DataFrame: peak_df_tab4")
        except Exception as e:
            self.warning(f"Error saving dummy peak_df: {e}")
        self.warning("No peak data available. Created peak DataFrame: peak_df_tab4")

    def load_data(self):
        self.trace = self.parent.load_raw_traces(mode="single", ids=[self.trace_idx])
        self.x = list(range(len(self.trace)))
        self.y = self.trace
        # Identify peak boundaries for the chosen trace (just an example)
        offsetval = self.metadata_df.at[self.trace_idx, "cut_start"]
        startval = self.metadata_df.at[self.trace_idx, "start"]
        try:
            self.offset = int(offsetval) if pd.notna(offsetval) else int(startval)
        except (TypeError, ValueError):
            self.offset = 0
        self.offset = min(max(self.offset, 0), max(len(self.trace) - 1, 0))
        self.metadata_df.at[self.trace_idx, "cut_start"] = self.offset

        try:
            self.start = int(startval) if pd.notna(startval) else 0
        except (TypeError, ValueError):
            self.start = 0
        self.start = min(max(self.start, 0), max(len(self.trace) - 1, 0))
        self.metadata_df.at[self.trace_idx, "start"] = self.start
        stopval = self.metadata_df.at[self.trace_idx, "stop"]
        if isinstance(stopval, (int, float)) and not np.isnan(stopval):
            self.event_end = int(stopval)
        else:
            self.event_end = len(self.trace) - 1
            self.metadata_df.at[self.trace_idx, "stop"] = self.event_end
        self.event_end = min(
            max(self.event_end, self.start + 1), max(len(self.trace) - 1, 0)
        )
        self.metadata_df.at[self.trace_idx, "stop"] = self.event_end
        indices = [self.start, self.event_end]
        labels = ["start", "stop"]
        self.peak_indices = self.peak_df[
            self.peak_df["trace_id"] == self.trace_idx
        ].index
        for peak in self.peak_indices:
            left_index = int(self.peak_df.at[peak, "left_index"] + self.offset)
            right_index = int(self.peak_df.at[peak, "right_index"] + self.offset)
            left_index = min(max(left_index, 0), len(self.trace) - 1)
            right_index = min(max(right_index, 0), len(self.trace) - 1)
            if right_index <= left_index:
                continue
            indices.append(left_index)
            indices.append(right_index)
            labels.append(f"peak_{peak}_left")
            labels.append(f"peak_{peak}_right")

        self.data_list = []
        for i, idx in enumerate(indices):
            if i < 2:
                color = self.default_colors[i % 2]
            else:
                color = self.default_colors[i % 2 + 2]
            self.data_list.append(
                {
                    "data": {
                        "index": i,
                        "old_location": (self.x[idx], self.y[idx]),
                        "label": labels[i],
                        "added": False,
                        "modified": False,
                    },
                    "pos": (self.x[idx], self.y[idx]),
                    "pen": pg.mkPen(color),
                    "brush": pg.mkBrush(color),
                }
            )

    def update_df(self, metadata_only=False):
        start = self.data_list[0]["pos"][0]
        end = self.data_list[1]["pos"][0]
        rate = self.parent.sample_rate_khz
        self.metadata_df.at[self.trace_idx, "start"] = start
        self.metadata_df.at[self.trace_idx, "stop"] = end
        self.metadata_df.at[self.trace_idx, "Event duration (us)"] = misc.samples_to_us(
            end - start, rate
        )
        cut_trace = self.trace[start:end]
        mean_ = cut_trace.mean()
        peak_ = cut_trace.min()
        ECD = misc.charge_deficit_fC(mean_, end - start, rate)
        self.metadata_df.at[self.trace_idx, "Mean event current (nA)"] = mean_
        self.metadata_df.at[self.trace_idx, "Peak current value (nA)"] = peak_
        self.metadata_df.at[self.trace_idx, "Event charge deficit (fC)"] = ECD
        if metadata_only:
            return
        if len(self.data_list) > 2:
            cut_list = self.data_list[2:]
            numpeaks = len(cut_list) // 2
            """
            if not self.peakaddeddeleted:
                for i in range(numpeaks):
                    peak_id = i
                    left = cut_list[2 * i]
                    right = cut_list[2 * i + 1]

                    left_pos = left["pos"][0]
                    right_pos = right["pos"][0]
                    id = (self.peak_df["trace_id"] == self.trace_idx) & (
                        self.peak_df["peak_id"] == int(peak_id)
                    )
                    self.peak_df.loc[id, "left_index"] = left_pos - self.offset
                    self.peak_df.loc[id, "right_index"] = right_pos - self.offset
                    maxheight = min(self.y[int(left_pos) : int(right_pos)])
                    self.peak_df.loc[id, "peak_heights"] = maxheight

                    modified_ = left["data"]["modified"] or right["data"]["modified"]
                    if modified_:
                        self.peak_df.loc[id, "modified_tab4"] = "Shifted"
            """

            mini_data = []
            all_columns = self.peak_df.columns
            peak_id = 0
            peak_id_internal = 0
            for i in range(numpeaks):
                left = cut_list[2 * i]
                right = cut_list[2 * i + 1]
                # Skip peaks marked as deleted (assuming pos[0] as NaN indicates deletion)

                left_pos = left["pos"][0]
                right_pos = right["pos"][0]
                if np.isnan(left_pos) or np.isnan(right_pos):
                    peak_id_internal += 1
                    continue
                # Extract peak_id if available; assign None if it's non-numeric
                if left["data"]["added"]:
                    modlabel = "Added"
                    base_dict = {col: np.nan for col in all_columns}
                    update = True

                else:
                    # Handle potential NaN values in trace_id column
                    try:
                        # More robust filtering that handles NaN values
                        mask = (self.peak_df["trace_id"] == self.trace_idx) & (
                            self.peak_df["peak_id"] == int(peak_id_internal)
                        )
                        # Ensure we handle NaN values properly
                        mask = mask.fillna(False) if hasattr(mask, "fillna") else mask
                        dfslice = self.peak_df.loc[mask]

                        if len(dfslice) == 1:
                            base_dict = dfslice.iloc[0].to_dict()
                        elif len(dfslice) > 1:
                            # If multiple matches, take the first one and warn
                            print(
                                f"Warning: Multiple peaks found for trace_id {self.trace_idx}, peak_id {peak_id_internal}. Taking first match."
                            )
                            base_dict = dfslice.iloc[0].to_dict()
                        else:
                            print(
                                f"Debug: Looking for trace_id={self.trace_idx}, peak_id={peak_id_internal}"
                            )
                            print(
                                f"Debug: Available trace_ids in peak_df: {sorted(self.peak_df['trace_id'].dropna().unique())}"
                            )
                            print(
                                f"Debug: Peak counts for trace {self.trace_idx}: {len(self.peak_df[self.peak_df['trace_id'] == self.trace_idx])}"
                            )
                            self.warning(
                                f"Peak {peak_id_internal} not found in peak_df for trace {self.trace_idx}"
                            )
                            continue
                    except Exception as e:
                        print(
                            f"Error filtering peak_df for trace {self.trace_idx}, peak {peak_id_internal}: {e}"
                        )
                        continue
                    if left["data"]["modified"] or right["data"]["modified"]:
                        modlabel = "Shifted"
                        update = True
                    else:
                        update = False
                # Create a base dictionary with default values for all columns.
                ycut = self.y[left_pos:right_pos]
                maxheight = -min(ycut)
                # print(left_pos, right_pos, maxheight)
                peak_pos = np.argmin(ycut)
                # print(peak_pos)
                integral = misc.calc_integral(
                    ycut, misc.us_per_sample(self.parent.sample_rate_khz)
                )
                # Set the values we know
                if update:
                    # get minimum value of trace in peak region
                    base_dict.update(
                        {
                            "trace_id": self.trace_idx,
                            "peak_id": peak_id,
                            "peak_position": peak_pos + left_pos - self.offset,
                            "peak_heights": maxheight,
                            "left_index": left_pos - self.offset,
                            "right_index": right_pos - self.offset,
                            "modified_tab4": modlabel,
                            "integral (fC)": integral,
                        }
                    )
                mini_data.append(base_dict)
                peak_id += 1
                peak_id_internal += 1
            if len(mini_data) == 0:
                # remove all peaks for this trace
                self.peak_df = self.peak_df[
                    self.peak_df["trace_id"] != self.trace_idx
                ].copy()
            else:
                # Create mini_df with the same columns as peak_df
                mini_df = pd.DataFrame(mini_data, columns=all_columns)
                mini_df.sort_values(["left_index"], inplace=True, ignore_index=True)
                # adapt peak_ids to index
                mini_df["peak_id"] = range(len(mini_df))
                # Remove existing peaks for the current trace from peak_df and merge
                # Handle NaN values in trace_id column properly
                try:
                    mask = self.peak_df["trace_id"] != self.trace_idx
                    # Ensure NaN values are handled - keep rows where trace_id is NaN
                    mask = mask | self.peak_df["trace_id"].isna()
                    peak_df2 = self.peak_df[mask].copy()

                    print(
                        f"Debug: Updating trace {self.trace_idx} - removing {len(self.peak_df) - len(peak_df2)} existing peaks"
                    )
                    print(f"Debug: Adding {len(mini_df)} new/updated peaks")

                    self.peak_df = pd.concat([peak_df2, mini_df], ignore_index=True)
                    self.peak_df.sort_values(
                        ["trace_id", "peak_id"],
                        inplace=True,
                        ignore_index=True,
                        na_position="last",
                    )

                    print(f"Debug: Final peak_df has {len(self.peak_df)} total peaks")

                except Exception as e:
                    print(f"Error updating peak_df: {e}")
                    print(f"Debug: peak_df columns: {self.peak_df.columns.tolist()}")
                    print(f"Debug: peak_df dtypes: {self.peak_df.dtypes}")
                    # Fallback to original method if there's an error
                    peak_df2 = self.peak_df[
                        self.peak_df["trace_id"] != self.trace_idx
                    ].copy()
                    self.peak_df = pd.concat([peak_df2, mini_df], ignore_index=True)

        # Ensure the parent's peak_df is also updated
        self.parent.plot3.peak_df = self.peak_df.copy()

        # Save metadata changes to parent (but don't save to HDF yet for performance)
        self.parent.plot3.metadata_df = self.metadata_df.copy()

        # Only print debug info, don't save to HDF during regular updates
        print(f"Updated metadata for trace {self.trace_idx} (will save on tab exit)")

    def plot_trace(self, autorange=True):
        #
        # ---------------------
        #  Create PlotWidget
        # ---------------------
        # clear plot_items
        self.plot_item.clear()
        self.dragging = False

        # put ID of trace in title
        self.plot_item.setTitle(f"Trace {self.trace_idx}")

        # Create the scatter item
        self.scatter_plot = pg.ScatterPlotItem()
        self.scatter_plot.setSymbol("o")
        self.scatter_plot.setSize(10)
        # We'll set color individually in update_marker_positions
        self.plot_item.addItem(self.scatter_plot)
        if hasattr(self, "data_list"):
            self.scatter_plot.setData(self.data_list)
        else:
            self.warning("No data_list found")
        self.peak_areas = []
        for n in range(len(self.data_list) // 2):
            # check for nans
            start_idx = self.data_list[2 * n]["pos"][0]
            end_idx = self.data_list[2 * n + 1]["pos"][0]
            if np.isnan(start_idx) or np.isnan(end_idx):
                continue
            start_idx = int(start_idx)
            end_idx = int(end_idx)
            if start_idx > end_idx:
                start_idx, end_idx = end_idx, start_idx
                self.warning(
                    "Start index is larger than end index - improperly defined:"
                )
                # switch data

                print(self.data_list[n]["data"])
                print(self.data_list[n + 1]["data"])

            xvals = np.arange(start_idx, end_idx + 1)
            # "Bottom" boundary is the trace portion; "Top" boundary is zero.
            y_bottom = self.y[start_idx : end_idx + 1]
            curve_bottom = pg.PlotDataItem(xvals, y_bottom)
            if n == 0:
                y_top = np.zeros_like(y_bottom)
                # Create two hidden PlotDataItems to define the boundaries
                # Use a semi‐transparent gray brush (RGBA). Example below: alpha=40
                curve_top = pg.PlotDataItem(xvals, y_top)
                fill_item = pg.FillBetweenItem(
                    curve_bottom, curve_top, brush=pg.mkBrush(128, 128, 128, 60)
                )
            else:
                val = n / (len(self.data_list) // 2)
                color = matplotlib.cm.rainbow(val)  # RGBA in [0..1]
                color_255 = [int(255 * c) for c in color[:3]] + [120]
                # linear interpolation between the two peaks
                y_top = np.interp(
                    xvals, [start_idx, end_idx], [y_bottom[0], y_bottom[-1]]
                )
                curve_top = pg.PlotDataItem(xvals, y_top)
                fill_item = pg.FillBetweenItem(
                    curve_bottom, curve_top, brush=pg.mkBrush(color_255)
                )
                self.peak_areas.append([start_idx, end_idx, 2 * n, 2 * n + 1])
            # self.plot_item.addItem(curve_bottom)
            # self.plot_item.addItem(curve_top)
            if self.check_hide.isChecked():
                self.plot_item.addItem(fill_item)
        self.plot_item.plot(self.x, self.y, pen="k")
        # self.plot_widget.scene().sigMouseClicked.connect(self.on_screen_clicked)
        # Connect for clicks
        self.scatter_plot.sigClicked.connect(self.on_marker_clicked)
        # connect for general clicking
        # Let the plot auto-range
        if autorange:
            self.do_autorange()

    # --------------------------------------------------------------------------
    #  Toolbar Setup
    # --------------------------------------------------------------------------
    def setup_toolbar(self):
        toolbar = QToolBar("Plot Tools", self)
        self.layout.addWidget(toolbar)

        # Pan action (checkable)
        self.action_pan = QAction("Pan", self)
        self.action_pan.setCheckable(True)
        self.action_pan.triggered.connect(self.set_pan_mode)
        toolbar.addAction(self.action_pan)

        # Zoom action (checkable)
        self.action_zoom = QAction("Zoom", self)
        self.action_zoom.setCheckable(True)
        self.action_zoom.triggered.connect(self.set_zoom_mode)
        toolbar.addAction(self.action_zoom)

        # Auto-Range action
        self.action_autorange = QAction("Auto-Range", self)
        self.action_autorange.triggered.connect(self.do_autorange)
        toolbar.addAction(self.action_autorange)

        # Export action
        # self.action_export = QAction("Export", self)
        # self.action_export.triggered.connect(self.export_plot)
        # toolbar.addAction(self.action_export)

    def set_pan_mode(self, checked: bool):
        """
        Enable panning if checked, disable otherwise.
        Also disable zoom if turning pan on.
        """
        if checked:
            if self.action_zoom.isChecked():
                self.action_zoom.setChecked(False)

            self.action_pan.setChecked(True)
            vb = self.plot_item.vb
            vb.setMouseMode(pg.ViewBox.PanMode)
            vb.setMouseEnabled(x=True, y=True)
            # If you want to forcibly stop marker-drag if it's happening:
            if self.dragging:
                self.stop_dragging()

        else:
            if not self.action_pan.isChecked():
                self.action_pan.setChecked(True)
            self.action_pan.setChecked(False)
            self.plot_item.vb.setMouseMode(pg.ViewBox.RectMode)

    def set_zoom_mode(self, checked: bool):
        """
        Enable rubber-band zoom if checked, disable otherwise.
        Also disable pan if turning zoom on.
        """
        if checked:
            if self.action_pan.isChecked():
                self.action_pan.setChecked(False)
            self.action_zoom.setChecked(True)
            vb = self.plot_item.vb
            vb.setMouseMode(pg.ViewBox.RectMode)
            vb.setMouseEnabled(x=True, y=True)
            # If we want to forcibly stop marker-drag here:
            if self.dragging:
                self.stop_dragging()
        else:
            if not self.action_pan.isChecked():
                self.action_pan.setChecked(True)
            self.action_zoom.setChecked(False)
            self.plot_item.vb.setMouseMode(pg.ViewBox.RectMode)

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

    # --------------------------------------------------------------------------
    #  Marker Movement
    # --------------------------------------------------------------------------
    def update_marker_positions(self, marker_idx=None, new_x=None, modified=None):
        """
        Called whenever we need to re-draw the markers in their current positions.
        Each marker is either in its default color or in the drag color if it is selected.
        """
        if self.dragging:
            color = self.drag_color
        else:
            if marker_idx < 2:
                color = self.default_colors[marker_idx % 2]
            else:
                color = self.default_colors[marker_idx % 2 + 2]
        if marker_idx is not None:
            self.data_list[marker_idx]["pen"] = pg.mkPen(color)
            self.data_list[marker_idx]["brush"] = pg.mkBrush(color)
            if new_x is not None:
                self.data_list[marker_idx]["pos"] = (new_x, self.y[new_x])
            if modified is not None:
                self.data_list[marker_idx]["data"]["modified"] = modified
        self.scatter_plot.setData(self.data_list)

    def keyPressEvent(self, event):
        # If user presses ESC while dragging
        if event.key() == Qt.Key.Key_D:
            if not self.dragging:
                self.on_remove_peak()
            else:
                self.warning("Finish dragging first.")
            event.accept()
        elif event.key() == Qt.Key.Key_A:
            if not self.dragging:
                self.on_add_peak()
            else:
                self.warning("Finish dragging first.")
            event.accept()
        elif event.key() == Qt.Key.Key_R:
            self.start_dragging(1)
            event.accept()
        elif event.key() == Qt.Key.Key_W:
            self.start_dragging(0)
            event.accept()
        elif event.key() == Qt.Key.Key_P:
            self.on_reset_positions()
            event.accept()
        elif event.key() == Qt.Key.Key_Right or event.key() == Qt.Key.Key_E:
            self.on_next_trace()
            event.accept()
        elif event.key() == Qt.Key.Key_Left or event.key() == Qt.Key.Key_Q:
            self.on_prev_trace()
            event.accept()
        elif event.key() == Qt.Key.Key_V:
            self.do_autorange()
            event.accept()
        # chck if digit is pressed
        # get string ofevent key
        elif event.key() >= Qt.Key.Key_0 and event.key() <= Qt.Key.Key_9:
            trace_currentcat = self.metadata_df.at[self.trace_idx, "category"]
            cat_code = event.key() - Qt.Key.Key_0
            if not cat_code == trace_currentcat:
                # update the category button labels
                # If cat_code not in known categories, open a creation dialog if you want
                known_cat_ids = [c[0] for c in self.parent.get_categories()]  # from HDF
                if cat_code not in known_cat_ids:
                    if cat_code == 10:
                        self.parent.create_category(label="Deleted", n=cat_code)
                    else:
                        dialog = misc.CategoryDialog()  # your custom logic
                        dialog.category_submitted.connect(
                            lambda label: self.parent.create_category(
                                label=label, n=cat_code
                            )
                        )
                        dialog.exec()
                        self.init_combo(2)
                known_cat_ids = [c[0] for c in self.parent.get_categories()]  # from HDF
                if cat_code in known_cat_ids:
                    self.metadata_df.at[self.trace_idx, "category"] = cat_code
                    # get current index of combobox
                    i = self.combo_select.currentIndex()
                    if i < 2:
                        self.init_combo(i)
                    else:
                        if len(self.trace_indices) == 1:
                            self.parent.plot3.current_category = cat_code
                            self.init_combo(2)
                            self.on_combo_change()
                        else:
                            pos = self.trace_indices.index(self.trace_idx)
                            if pos == len(self.trace_indices) - 1:
                                self.trace_idx = self.trace_indices[0]
                            else:
                                self.trace_idx = self.trace_indices[pos + 1]
                            self.trace_indices.pop(pos)
                            self.re_init(self.trace_idx)
                            #

        else:
            super().keyPressEvent(event)

    def on_marker_clicked(self, scatter_plot_item, points):
        """
        Single click on a marker:
         - If not dragging: start dragging that marker
         - If already dragging:
             - If user clicked a different marker, we stop dragging the old one,
               and start dragging the newly clicked marker
             - If user clicked the same marker, we just stop dragging
        """
        if len(points) != 1:
            return  # Nothing or multiple? Unlikely, but just in case.
        self.original_point = points[0]
        clicked_marker_idx = points[0].data()["index"]

        if not self.dragging:
            # We are not dragging anything yet => start
            self.start_dragging(clicked_marker_idx)
            # activate line to drag along with the marker
            # self.line = pg.InfiniteLine(
            #    pos=self.x[self.data_list[clicked_marker_idx]["pos"][0]],
            #    angle=0,
            #    movable=True,
            # )
            # self.plot_item.addItem(self.line)
        else:
            # Clicked the same marker => stop dragging
            self.stop_dragging()
            # remove line when marker is clicked again
            # if self.line is not None:
            #    self.plot_item.removeItem(self.line)
            #    self.line = None

    def start_dragging(self, marker_idx):
        """Begin dragging the marker at marker_idx, color it red, track mouse moves."""
        self.dragging = True
        self.selected_marker_index = marker_idx

        # 1) Create a vertical line at the current x-position
        current_x = self.x[self.data_list[marker_idx]["pos"][0]]
        self.drag_line = pg.InfiniteLine(
            pos=current_x, angle=90, pen="g"
        )  # 'g' for green
        self.drag_line.setMovable(
            False
        )  # if you don't want the user to directly drag the line
        self.plot_item.addItem(self.drag_line)
        self.update_marker_positions(self.selected_marker_index)

        # Connect sigMouseMoved so the marker can follow the mouse
        self.plot_widget.scene().sigMouseMoved.connect(self.on_mouse_moved)

    def stop_dragging(self):
        """Stop dragging any marker, revert color, disconnect signals."""
        if self.add_peak_right:
            if time.time() - self.start_time_dragging > 0.2:
                self.check_right_order()
                self.btn_add_peak.setStyleSheet("background-color: None")
                self.peakaddeddeleted = True
            else:
                return

        if self.drag_line is not None:
            self.plot_item.removeItem(self.drag_line)
            self.drag_line = None
        # If signals are still connected, disconnect them
        try:
            self.plot_widget.scene().sigMouseMoved.disconnect(self.on_mouse_moved)
        except TypeError:
            pass
        self.dragging = False
        old_idx = self.selected_marker_index
        self.selected_marker_index = None
        if self.add_peak_right:
            self.update_marker_positions(old_idx, modified=True)
            # self.calc_peak_position(old_idx)
            self.add_peak_right = False
            self.update_marker_positions(old_idx - 1, modified=True)
        else:
            if self.add_peak_left:
                self.start_time_dragging = time.time()
                self.add_peak_left = False
                self.add_right_marker()
            else:
                self.update_marker_positions(old_idx, modified=True)
        if not self.add_peak_left and not self.add_peak_right:
            self.plot_trace(autorange=False)

        """       item_left = {
            "pos": (new_x_index, self.y[new_x_index]),
            "pen": pg.mkPen("purple"),
            "brush": pg.mkBrush("purple"),
            "data": {
                "index": len(self.data_list),
                "old_location": new_x_index,
                "label": f"peak_new_left",
                "added": True,
                "modified": True,
            },
        }"""

    def update_all_peak_positions(self):
        """Recalculate peak positions/heights/integrals for ALL traces robustly."""

        # 1) Work over actual trace_ids that have peaks
        trace_ids = sorted(self.peak_df["trace_id"].unique())
        if hasattr(self.parent.plot3, "traces"):
            self.traces = self.parent.plot3.traces
        else:
            self.traces = self.parent.load_raw_traces(mode="all")
        for trace_id in trace_ids:
            # 2) Ensure the raw trace exists
            key = f"trace_{trace_id}"
            if key not in self.traces:
                # No raw signal for this trace_id; skip
                continue
            trace = self.traces[key]

            # 3) Skip if missing in metadata or filtered category
            if trace_id not in self.metadata_df.index:
                continue

            category = self.metadata_df.at[trace_id, "category"]
            if category in (11, 12):
                continue

            # 4) Read cut_start safely (don't cast to int until it's validated)
            cut_start = self.metadata_df.at[trace_id, "cut_start"]
            # If you also have 'start', you might want: offset = cut_start - start
            # For now, keep your current convention: indices are in raw frame, add cut_start to slice, subtract it back for position.
            if pd.isna(cut_start):
                offset = 0
            else:
                # cast at the end to avoid NaN -> ValueError
                offset = int(cut_start)

            # 5) Select peaks for this trace
            #    Use .loc on index ids (peak rows) to avoid chained assignment traps
            peak_idx = self.peak_df.index[self.peak_df["trace_id"] == trace_id]

            for pid in peak_idx:
                left_index = int(self.peak_df.at[pid, "left_index"])
                right_index = int(self.peak_df.at[pid, "right_index"])

                # Defensive: ensure left <= right
                if right_index < left_index:
                    left_index, right_index = right_index, left_index

                # Apply offset to slice the *cut* segment from the raw trace
                li = left_index + offset
                ri = right_index + offset

                # Clip to valid bounds to avoid empty slices/out-of-range
                li = max(0, min(li, len(trace)))
                ri = max(0, min(ri, len(trace)))
                if ri <= li:
                    # Nothing to measure; zero-out safely
                    self.peak_df.at[pid, "peak_heights"] = np.nan
                    self.peak_df.at[pid, "peak_position"] = np.nan
                    self.peak_df.at[pid, "integral (fC)"] = np.nan
                    continue

                # Extract segment and compute
                ycut = trace[li:ri]
                # Your convention: peaks are negative dips
                # maxheight = -min(ycut), position at argmin
                local_min_idx = int(np.argmin(ycut))
                maxheight = -float(np.min(ycut))

                # Integral as provided by your helper
                integral = misc.calc_integral(
                    ycut, misc.us_per_sample(self.parent.sample_rate_khz)
                )

                # Write results:
                # - peak_position in ORIGINAL frame (your previous behaviour): local_min in cut + li - offset
                peak_pos_orig = local_min_idx + li - offset

                self.peak_df.at[pid, "peak_heights"] = abs(maxheight)
                self.peak_df.at[pid, "peak_position"] = peak_pos_orig
                self.peak_df.at[pid, "integral (fC)"] = abs(integral)

                # (Optional but recommended) also store the updated/cut-frame position
                self.peak_df.at[pid, "peak_position_updated"] = (
                    local_min_idx + li
                )  # == original + offset

        print("Updated peak positions/heights/integrals for all traces.")

    def on_mouse_moved(self, pos):
        """
        Update the selected marker's x-position to follow the mouse pointer
        (while dragging). This code does not require the user to hold the mouse button.
        """
        if not self.dragging or self.selected_marker_index is None:
            return

        vb = self.plot_item.vb
        mouse_point = vb.mapSceneToView(pos)
        new_x = int(mouse_point.x())

        # Keep it in range
        if 0 <= new_x < len(self.x):
            self.update_marker_positions(self.selected_marker_index, new_x)
            # 2) Move the vertical line to match the new marker x
            if self.drag_line is not None:
                self.drag_line.setPos(new_x)

    def on_combo_change(self, skipchange=True):
        """
        Called when the user changes the combo_select dropdown.
        You may want to update the trace_idx based on the new choice.
        """
        choice = self.combo_select.currentText()
        if choice == "All traces":
            # load number of traces from
            self.trace_indices = list(range(len(self.metadata_df)))
        elif choice == "Currently selected":
            self.trace_indices = self.parent.selected
        else:
            cats = self.parent.get_categories()
            for cat in cats:
                if choice == cat[1]:
                    self.trace_indices = list(
                        self.metadata_df[self.metadata_df["category"] == cat[0]].index
                    )
                    self.parent.plot3.current_category = cat[0]
                    break
        if len(self.trace_indices) == 0:
            self.combo_select.setCurrentIndex(0)
            self.warning("No traces found in this category.")
            return
        if self.trace_idx not in self.trace_indices:
            self.trace_idx = self.trace_indices[0]
        self.switch_trace(self.trace_idx)

    def on_prev_trace(self):
        """
        Decrease trace_idx based on self.combo_select choice.
        If "All traces": just do trace_idx -= 1
        If "Current category": use some logic to find the previous ID in that category
        If "Currently selected": possibly do nothing or show a warning
        Then call re_init(new_idx) to load the new trace.
        If check_auto_update is checked, call on_update_df() first (or after).
        """
        if not self.check_update():
            return
        # find the previous trace index based on where it is in self.trace_indices
        if self.trace_idx in self.trace_indices:
            pos = self.trace_indices.index(self.trace_idx)
            if pos > 0:
                self.trace_idx = self.trace_indices[pos - 1]
            else:
                self.trace_idx = self.trace_indices[-1]
        else:
            self.trace_idx = self.trace_indices[0]
        self.switch_trace(self.trace_idx)

    def on_next_trace(self):
        """
        Increase trace_idx similarly, check combo_select, etc.
        """
        if not self.check_update():
            return
        # find the previous trace index based on where it is in self.trace_indices
        if self.trace_idx in self.trace_indices:
            pos = self.trace_indices.index(self.trace_idx)
            if pos == len(self.trace_indices) - 1:
                self.trace_idx = self.trace_indices[0]
            else:
                self.trace_idx = self.trace_indices[pos + 1]

        else:
            self.trace_idx = self.trace_indices[0]
        self.switch_trace(self.trace_idx)

    def check_update(self):
        if self.add_peak_left or self.add_peak_right or self.delete_peak:
            self.warning("Finish adding or deleting peaks first.")
            return False

        if self.check_auto_update.isChecked():
            # Just update the dataframes locally, don't save to HDF for performance
            self.update_df()
            print("Auto-update: Updated local dataframes (will save on tab exit)")
        else:
            # ask simple dialog if changes should be saved
            reply = QMessageBox.question(
                None,
                "Switching trace",
                "Would you like to save your changes?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                # Update locally but don't save to HDF yet
                self.update_df()
                print("Manual save: Updated local dataframes (will save on tab exit)")
        return True

    def on_goto_trace(self):
        """
        Reads the text from self.edit_goto, tries to parse an int,
        sets self.trace_idx, calls re_init().
        If auto-update is checked, call on_update_df() first.
        """
        if not self.check_update():
            return
        entered = self.edit_goto.text().strip()
        if not entered.isdigit():
            self.warning("Please enter a valid integer trace ID.")
            return
        new_idx = int(entered)
        # optional guard checks
        max_traces = len(self.metadata_df)
        if new_idx < 0 or new_idx >= max_traces:
            self.warning(f"Trace index out of range (0 to {max_traces-1}).")
            return
        self.trace_idx = new_idx
        # update text field

        self.switch_trace(self.trace_idx)

    def on_reset_positions(self):
        """
        Resets all positions to 'old_location' from your data_list (or however you store it).
        Also remove added peaks, re-add deleted ones. Then refresh the plot.
        """
        self.re_init(self.trace_idx)
        # also reset all flags
        self.add_peak_left = False
        self.add_peak_right = False
        self.delete_peak = False
        self.peakaddeddeleted = False
        self.dragging = False

    def on_add_peak(self):
        """
        Creates a new peak and appends it to data_list.
        Mark item['data']['added'] = True, so you can handle it in update_df, etc.
        Then re-plot or refresh scatter.
        """
        # Example:
        # toggle button color
        self.btn_add_peak.setStyleSheet("background-color: green")
        new_x_index = 100  # or find from user input / current cursor
        item_left = {
            "pos": (new_x_index, self.y[new_x_index]),
            "pen": pg.mkPen("purple"),
            "brush": pg.mkBrush("purple"),
            "data": {
                "index": len(self.data_list),
                "old_location": new_x_index,
                "label": f"peak_new_left",
                "added": True,
                "modified": True,
            },
        }
        self.data_list.append(item_left)
        self.start_dragging(len(self.data_list) - 1)
        self.add_peak_left = True

    def add_right_marker(self):
        # get pos from left marker
        new_x_index = int(self.data_list[-1]["pos"][0]) + 20
        item_right = {
            "pos": (new_x_index, self.y[new_x_index]),
            "pen": pg.mkPen("purple"),
            "brush": pg.mkBrush("purple"),
            "data": {
                "index": len(self.data_list),
                "old_location": new_x_index,
                "label": f"peak_new_right",
                "added": True,
                "modified": True,
            },
        }
        self.data_list.append(item_right)
        self.start_dragging(len(self.data_list) - 1)
        self.add_peak_right = True

    def check_right_order(self):
        # get last two peaks
        left = self.data_list[-2]
        right = self.data_list[-1]
        leftx = left["pos"][0]
        rightx = right["pos"][0]
        if leftx > rightx:
            lefty = left["pos"][1]
            righty = right["pos"][1]
            left["pos"] = (rightx, righty)
            right["pos"] = (leftx, lefty)

    def on_remove_peak(self):
        if self.dragging:
            self.warning("Finish dragging first.")
            return
        if len(self.data_list) < 2:
            self.warning("No peaks to remove.")
            return
        self.delete_peak = True
        # toggle button color
        self.btn_remove_peak.setStyleSheet("background-color: red")

    def remove_peak(self, idx):
        """
        Removes a peak. Typically you want to know which peak the user wants removed.
        Possibly remove whichever is currently selected/dragging? Or prompt user.
        Then set pos to None or do your remove logic, e.g. if even index is removed,
        remove the next one as well.
        """
        if idx % 2 == 0:
            other_idx = idx + 1
        else:
            other_idx = idx - 1

        self.data_list[idx]["pos"] = (np.nan, np.nan)
        self.data_list[other_idx]["pos"] = (np.nan, np.nan)
        self.data_list[idx]["data"]["modified"] = True
        self.data_list[other_idx]["data"]["modified"] = True
        self.peakaddeddeleted = True
        # self.stop_dragging()
        self.plot_trace(autorange=False)

    def recalc(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Recalculate Start/Stop")

        layout = QVBoxLayout(dialog)

        # Explanation button
        btn_explain = QPushButton("Explanation")
        btn_explain.clicked.connect(
            lambda: QMessageBox.information(
                dialog,
                "Explanation",
                "Start: From index X walk backward until value > Y.\n"
                "Optional: Enforce a minimum index (Xmin).\n"
                "Stop: From -X (from end) walk forward until value < Y.",
            )
        )
        layout.addWidget(btn_explain)

        # Current category only checkbox
        chk_current_only = QCheckBox("Apply to current category only")
        chk_current_only.setChecked(True)
        layout.addWidget(chk_current_only)

        # --- Start groupbox ---
        group_start = QGroupBox("Start recalculation")
        layout_start = QVBoxLayout()
        self.start_x = QLineEdit("275")
        self.start_y = QLineEdit("-0.005")
        self.start_xmin = QLineEdit("None")
        layout_start.addWidget(QLabel("Start from index X:"))
        layout_start.addWidget(self.start_x)
        layout_start.addWidget(QLabel("Stop if value > Y:"))
        layout_start.addWidget(self.start_y)
        layout_start.addWidget(QLabel("Minimum X override (optional):"))
        layout_start.addWidget(self.start_xmin)
        group_start.setLayout(layout_start)
        layout.addWidget(group_start)

        # --- Stop groupbox ---
        group_stop = QGroupBox("Stop recalculation")
        layout_stop = QVBoxLayout()
        self.stop_x = QLineEdit("0")
        self.stop_y = QLineEdit("-0.12")
        layout_stop.addWidget(QLabel("Start from index -X:"))
        layout_stop.addWidget(self.stop_x)
        layout_stop.addWidget(QLabel("Stop if value < Y:"))
        layout_stop.addWidget(self.stop_y)
        group_stop.setLayout(layout_stop)
        layout.addWidget(group_stop)

        # Trial button
        btn_trial = QPushButton("Trial on current trace")
        btn_trial.clicked.connect(
            lambda: self._apply_recalc(
                trial_only=True, current_only=False, dialog=None  # no close
            )
        )
        layout.addWidget(btn_trial)

        # Final apply and close button
        btn_apply = QPushButton("Apply and close")
        btn_apply.clicked.connect(
            lambda: self._apply_recalc(
                trial_only=False,
                current_only=chk_current_only.isChecked(),
                dialog=dialog,
            )
        )
        layout.addWidget(btn_apply)

        dialog.exec()

    def _apply_recalc(self, trial_only=False, current_only=False, dialog=None):
        try:
            x_start = int(self.start_x.text())
            y_thresh_start = float(self.start_y.text())
            x_min = (
                None
                if self.start_xmin.text() == "None"
                else int(self.start_xmin.text())
            )
            x_stop = int(self.stop_x.text())
            y_thresh_stop = float(self.stop_y.text())
        except ValueError:
            self.warning("Invalid numeric input.")
            return

        if trial_only:
            trace_ids = [self.trace_idx]
        else:
            trace_ids = (
                self.trace_indices if current_only else range(len(self.metadata_df))
            )
        for tid in trace_ids:
            if not hasattr(self, "traces") or self.traces is None:
                if hasattr(self.parent.plot3, "traces"):
                    self.traces = self.parent.plot3.traces
                else:
                    self.traces = self.parent.load_raw_traces(mode="all")

            if isinstance(self.traces, dict):
                trace_key = f"trace_{tid}"
                if trace_key not in self.traces:
                    continue
                y = self.traces[trace_key]
            else:
                if tid < 0 or tid >= len(self.traces):
                    continue
                y = self.traces[tid]

            # START: walk backward from x_start to 0
            i = x_start
            while i >= 0 and i < len(y):
                if y[i] > y_thresh_start:
                    if x_min is not None and i < x_min:
                        i = x_min
                    break
                i -= 1
            new_start = max(i, 0)

            # STOP: walk backward from len - x_stop - 1
            i = len(y) - x_stop - 1
            while i >= 0:
                if y[i] < y_thresh_stop:
                    break
                i -= 1
            new_stop = max(i, new_start + 1)
            if trial_only:
                self.data_list[0]["pos"] = (new_start, self.y[new_start])
                self.data_list[1]["pos"] = (new_stop, self.y[new_stop])
                self.update_marker_positions(0, new_x=new_start)
                self.update_marker_positions(1, new_x=new_stop)
                if hasattr(self, "trial_lines"):
                    for line in self.trial_lines:
                        self.plot_item.removeItem(line)
                self.trial_lines = []
                # Draw new trial lines for start_Y and stop_Y
                length = len(y)
                start_line = pg.PlotDataItem(
                    x=[0, length / 2],
                    y=[y_thresh_stop, y_thresh_stop],
                    pen=pg.mkPen("g", width=2),
                )
                stop_line = pg.PlotDataItem(
                    x=[length / 2, length],
                    y=[self.y[new_stop], y_thresh_stop],
                    pen=pg.mkPen("r", width=2),
                )
                self.plot_item.addItem(start_line)
                self.plot_item.addItem(stop_line)
                self.trial_lines = [start_line, stop_line]

            else:
                self.metadata_df.at[tid, "start"] = new_start
                self.metadata_df.at[tid, "stop"] = new_stop
                self.metadata_df.at[tid, "Event duration (us)"] = misc.samples_to_us(
                    new_stop - new_start, self.parent.sample_rate_khz
                )

        if dialog:
            dialog.accept()

    def _save_peak_df_to_hdf(self, save_to_hdf=True):
        """Helper method to save peak_df to HDF file and update parent references"""
        try:
            # Always ensure parent references are updated
            self.parent.plot3.peak_df = self.peak_df.copy()
            self.parent.plot3.peak_df_name = self.peak_df_name

            if save_to_hdf:
                # Save to HDF file (only when explicitly requested)
                if self.peak_df_name and self.peak_df_name != "":
                    self.parent.save_peak_df(name=self.peak_df_name)
                else:
                    # If no name set, use default tab4 name
                    self.peak_df_name = "peak_df_tab4"
                    self.parent.plot3.peak_df_name = "peak_df_tab4"
                    self.parent.save_peak_df(name="peak_df_tab4")

                print(f"Successfully saved peak_df to HDF: {self.peak_df_name}")
            else:
                print(
                    f"Updated parent peak_df reference: {self.peak_df_name} (not saved to HDF yet)"
                )

        except Exception as e:
            self.warning(f"Error updating peak_df: {e}")

    def on_exit(self):
        """Called when exiting tab4 - ensure all changes are saved"""
        # First save any pending changes if auto-update is enabled
        if self.check_auto_update.isChecked():
            self.update_df()
            self._save_peak_df_to_hdf()
        else:
            # Ask user if they want to save changes
            reply = QMessageBox.question(
                None,
                "Save changes",
                "Would you like to save your changes before exiting?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.update_df()
                self._save_peak_df_to_hdf()

        # Always save metadata changes to parent
        self.parent.plot3.metadata_df = self.metadata_df.copy()

        # Save the complete HDF file (includes both metadata and peak data)
        try:
            self.parent.save_hdf()
            print("Tab4 exit: Saved complete HDF file (metadata + peak data)")
        except Exception as e:
            self.warning(f"Error saving HDF file on exit: {e}")

        print("Tab4 exit: All changes saved successfully")

    def warning(self, msg):
        print("Warning:", msg)
        QMessageBox.warning(None, "Warning", msg)

    def manual_update_df(self):
        """Manual update triggered by user button click - updates data and saves to HDF"""
        try:
            # Update the dataframes
            self.update_df()

            # Save peak_df to HDF file and sync with parent
            self._save_peak_df_to_hdf()

            # Also save metadata by calling parent's save method
            try:
                # Save the complete HDF file which includes metadata
                self.parent.save_hdf()
                print("Manual update: Saved complete HDF file including metadata")
            except Exception as e:
                print(f"Warning: Could not save HDF file during manual update: {e}")

            # Show success message to user
            QMessageBox.information(
                None,
                "Update Complete",
                "Data successfully updated and saved to HDF file (both peak and metadata).",
            )

            print("Manual update completed successfully")

        except Exception as e:
            error_msg = f"Error during manual update: {e}"
            print(error_msg)
            QMessageBox.critical(None, "Update Error", error_msg)

    def _sync_with_parent(self):
        """Synchronize with parent's peak_df and metadata_df to ensure we have latest data"""
        try:
            # Update metadata from parent - always get fresh data from HDF
            self.metadata_df = self.parent.load_metadata_df()

            # Ensure parent also has the same metadata reference
            self.parent.plot3.metadata_df = self.metadata_df.copy()

            print(f"Synced metadata_df with parent (trace {self.trace_idx})")

            # Update peak_df from parent if it exists and is newer
            if hasattr(self.parent.plot3, "peak_df") and hasattr(
                self.parent.plot3, "peak_df_name"
            ):
                parent_peak_df_name = self.parent.plot3.peak_df_name
                if parent_peak_df_name and parent_peak_df_name != "":
                    self.peak_df_name = parent_peak_df_name
                    self.peak_df = self.parent.plot3.peak_df.copy()
                    print(f"Synced with parent peak_df: {self.peak_df_name}")

        except Exception as e:
            print(f"Warning: Could not sync with parent data: {e}")
