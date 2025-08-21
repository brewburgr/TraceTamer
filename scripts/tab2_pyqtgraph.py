import sys
import os
import datetime
import numpy as np
import pandas as pd
import tables as tb
from scipy.optimize import curve_fit
from sklearn.manifold import TSNE
from PyQt6.QtWidgets import (
    QInputDialog,
    QFileDialog,
    QComboBox,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
    QDialog,
    QLineEdit,
    QLabel,
    QPushButton,
    QMessageBox,
    QCheckBox,
    QGroupBox,
    QGridLayout,
    QSplitter,
)
from PyQt6.QtGui import QFont, QColor, QPen, QBrush
from PyQt6.QtCore import Qt, pyqtSignal, QPointF, QRectF, QPoint
import time
import pyqtgraph as pg
import threading

import misc
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import Point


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


class LassoSelector:
    """
    Custom implementation of Lasso selection for PyQtGraph
    """

    def __init__(self, plot_item, callback):
        self.plot_item = plot_item
        self.callback = callback
        self.points = []
        self.region_item = None
        self.is_active = True
        self.is_selecting = False

    def set_active(self, active):
        self.is_active = active

    def start_selection(self, pos):
        if not self.is_active:
            return

        self.is_selecting = True
        self.points = [pos]

        # Create a new region item if it doesn't exist
        if self.region_item is not None:
            self.plot_item.removeItem(self.region_item)

        # Create an empty polygon region
        self.region_item = pg.PlotDataItem(
            x=[pos.x()], y=[pos.y()], pen=pg.mkPen(color=(0, 0, 0, 180), width=2)
        )
        self.plot_item.addItem(self.region_item)

    def update_selection(self, pos):
        if not self.is_selecting or not self.is_active:
            return

        self.points.append(pos)

        # Update the polygon region
        x_points = [p.x() for p in self.points]
        y_points = [p.y() for p in self.points]

        self.region_item.setData(x=x_points, y=y_points)

    def end_selection(self):
        if not self.is_selecting or not self.is_active:
            return

        self.is_selecting = False

        # Convert points to vertices format expected by the callback
        if len(self.points) > 2:  # Need at least 3 points for a polygon
            vertices = [(p.x(), p.y()) for p in self.points]
            self.callback(vertices)

        # Clean up
        if self.region_item is not None:
            self.plot_item.removeItem(self.region_item)
            self.region_item = None

        self.points = []


class RectangleSelector:
    """
    Custom implementation of Rectangle selection for PyQtGraph
    """

    def __init__(self, plot_item, callback):
        self.plot_item = plot_item
        self.callback = callback
        self.start_point = None
        self.current_point = None
        self.region_item = None
        self.is_active = False
        self.is_selecting = False

    def set_active(self, active):
        self.is_active = active

    def start_selection(self, pos):
        if not self.is_active:
            return

        self.is_selecting = True
        self.start_point = pos
        self.current_point = pos

        # Create a new region item if it doesn't exist
        if self.region_item is not None:
            self.plot_item.removeItem(self.region_item)

        # Create an empty rectangle region
        self.region_item = pg.PlotDataItem(
            x=[pos.x(), pos.x(), pos.x(), pos.x(), pos.x()],
            y=[pos.y(), pos.y(), pos.y(), pos.y(), pos.y()],
            pen=pg.mkPen(color=(0, 0, 0, 180), width=2),
        )
        self.plot_item.addItem(self.region_item)

    def update_selection(self, pos):
        if not self.is_selecting or not self.is_active or self.start_point is None:
            return

        self.current_point = pos

        # Update the rectangle region
        x0, y0 = self.start_point.x(), self.start_point.y()
        x1, y1 = pos.x(), pos.y()

        self.region_item.setData(x=[x0, x1, x1, x0, x0], y=[y0, y0, y1, y1, y0])

    def end_selection(self):
        if not self.is_selecting or not self.is_active or self.start_point is None:
            return

        self.is_selecting = False

        # Convert points to the format expected by the callback
        # Only proceed if we have a current point
        if self.start_point is not None and self.current_point is not None:
            self.callback(self.start_point, self.current_point)

        # Clean up
        if self.region_item is not None:
            self.plot_item.removeItem(self.region_item)
            self.region_item = None

        self.start_point = None
        self.current_point = None


class SelectionRegion(pg.PlotDataItem):
    """
    A specialized PlotDataItem to represent selection regions
    """

    def __init__(self, vertices=None, **kwargs):
        super().__init__(**kwargs)
        self.vertices = vertices if vertices is not None else []
        self.update_data()

    def set_vertices(self, vertices):
        self.vertices = vertices
        self.update_data()

    def update_data(self):
        if not self.vertices:
            return

        # Close the polygon by adding the first point at the end
        closed_vertices = self.vertices + [self.vertices[0]]
        x = [v[0] for v in closed_vertices]
        y = [v[1] for v in closed_vertices]
        self.setData(x=x, y=y)


class CustomComboBox(QComboBox):
    """
    A customized QComboBox that can be expanded when clicked
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.collapsed_width = 100
        self.expanded_width = 200
        self.setFixedWidth(self.collapsed_width)

    def showPopup(self):
        self.setFixedWidth(self.expanded_width)
        super().showPopup()

    def hidePopup(self):
        self.setFixedWidth(self.collapsed_width)
        super().hidePopup()


class TraceVisualizerPyQtGraph(QWidget):
    """
    PyQtGraph implementation of TraceVisualizer with the same functionality
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.initialized = False
        self.parent = parent
        self.ctrl_is_pressed = False
        self.shift_is_pressed = False

        # Colors and symbols for different categories
        self.colors = [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
            "cyan",
            "#bcbd22",
            "black",
            "white",
            "white",
        ]
        self.symbols = ["o", "^", "s", "o", "v", "D", "*", "^", "p", "o", "h", "o", "o"]
        self.symbol_map = {
            "o": "o",  # circle
            "^": "t",  # triangle_up
            "s": "s",  # square
            "v": "t1",  # triangle_down
            "D": "d",  # diamond
            "*": "star",  # star
            "p": "p",  # pentagon
            "h": "h",  # hexagon
        }

        # Default axes and properties
        self.labeldim2 = "Mean event current (nA)"
        self.labeldim1 = "Event duration (us)"
        self.nonremovable_categories = []
        self.checkboxes = []
        self.selection_regions = []
        self.zoomactive = False
        self.textbox_active = False
        self.markersize = 5
        self.scatterplots = []

        # Mouse interaction modes: 0=Normal, 1=Lasso, 2=Click single points
        self.interaction_mode = 0

        # Create the main layout
        self.main_layout = QVBoxLayout(self)
        self.setup_ui()

        # Keyboard focus
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFocus()

        # Check if data is processed and initialize
        if self.parent.hdf_filepath and self.is_data_processed():
            self.initial_init()
        else:
            self.warning("Please process data first")
            self.initialized = False

    def is_data_processed(self):
        """
        Check HDF5 for 'program_attributes.processed' or the presence of
        a DataFrame in /trace_metadata/trace_metadata_table.
        """
        hf_path = self.parent.hdf_filepath
        if not hf_path or not os.path.exists(hf_path):
            return False
        try:
            with tb.open_file(hf_path, mode="r") as f:
                if not hasattr(f.root, "program_attributes"):
                    return False
                if not hasattr(f.root, "trace_metadata"):
                    return False
                # read the attribute
                processed_val = getattr(
                    f.root.program_attributes._v_attrs, "processed", False
                )
                if not processed_val:
                    return False

            store = pd.HDFStore(hf_path, "r")
            if "/trace_metadata/trace_metadata_table" not in store:
                store.close()
                return False
            # we have the DF
            store.close()
            return True
        except:
            return False

    def setup_ui(self):
        """
        Set up the UI components for the main window (PyQt6 version):
        - Left side: large scatter plot + dimension selectors
        - Right side: top row with categories, controls, and t-SNE parameters
                    bottom row for trace plot + max traces text field + Reset View button
        """

        # Create a splitter for left (scatter plot) and right (controls + trace)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setStretchFactor(0, 15)  # left side - make wider
        self.splitter.setStretchFactor(1, 0)  # right side
        self.main_layout.addWidget(self.splitter)

        # =========================================================================
        # LEFT PANEL - Scatter Plot + Dimension Selectors
        # =========================================================================
        self.left_widget = QWidget()
        self.left_layout = QVBoxLayout(self.left_widget)

        # Dimension selector row (X-axis, Y-axis)
        dim_selector_layout = QHBoxLayout()
        self.dim1_label = QLabel("X-Axis:")
        dim_selector_layout.addWidget(self.dim1_label)

        self.dim1_combo = QComboBox()
        self.dim1_combo.currentIndexChanged.connect(self.on_combobox1_changed)
        dim_selector_layout.addWidget(self.dim1_combo)

        self.dim2_label = QLabel("Y-Axis:")
        dim_selector_layout.addWidget(self.dim2_label)

        self.dim2_combo = QComboBox()
        self.dim2_combo.currentIndexChanged.connect(self.on_combobox2_changed)
        dim_selector_layout.addWidget(self.dim2_combo)

        self.left_layout.addLayout(dim_selector_layout)

        # Scatter Plot Widget (pyqtgraph)
        # self.custom_vb = CustomViewBox(main_window=self)
        # self.plot_item = pg.PlotItem(viewBox=self.custom_vb)
        # self.scatter_plot_widget = pg.PlotWidget(plotItem=self.plot_item)
        self.scatter_plot_widget = pg.PlotWidget()
        self.scatter_plot_widget.setBackground("w")
        self.scatter_plot_item = self.scatter_plot_widget.getPlotItem()

        # Configure axes for black text and inside ticks
        self.scatter_plot_item.getAxis("left").setPen("k")
        self.scatter_plot_item.getAxis("bottom").setPen("k")
        self.scatter_plot_item.getAxis("left").setTextPen("k")
        self.scatter_plot_item.getAxis("bottom").setTextPen("k")

        self.left_layout.addWidget(self.scatter_plot_widget)

        # Put the left widget in the splitter
        self.splitter.addWidget(self.left_widget)

        # =========================================================================
        # RIGHT PANEL - Top (Categories + Controls + t-SNE) + Bottom (Trace Plot)
        # =========================================================================
        self.right_widget = QWidget()
        self.right_layout = QVBoxLayout(self.right_widget)

        # -------------------------------------------------------------------------
        # TOP ROW: Horizontal layout (Categories, Controls, t-SNE)
        # -------------------------------------------------------------------------
        self.top_right_layout = QHBoxLayout()

        # ~~~~~~ Categories Group ~~~~~~
        self.categories_group = QGroupBox("Categories")
        self.categories_layout = QVBoxLayout(self.categories_group)

        self.categories_scroll = QWidget()
        self.categories_scroll_layout = QVBoxLayout(self.categories_scroll)
        self.categories_scroll_layout.setContentsMargins(0, 0, 0, 0)
        self.categories_scroll_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # Category checkboxes get added dynamically to categories_scroll_layout
        self.categories_layout.addWidget(self.categories_scroll)
        # Add Categories group to the top row
        self.top_right_layout.addWidget(self.categories_group)

        # ~~~~~~ Controls Group ~~~~~~
        self.controls_group = QGroupBox("Controls")
        self.controls_group.setMaximumWidth(160)
        controls_layout = QVBoxLayout(self.controls_group)

        # Selection mode label
        self.lasso_mode_label = QLabel(
            "Cycle between Normal/\nLasso-multi-select/\nClick-single-select\n(press F):"
        )
        self.lasso_mode_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        controls_layout.addWidget(self.lasso_mode_label)

        # Mode selection button (cycles through Normal/Lasso/Click)
        self.btn_lasso = QPushButton("Normal")
        self.btn_lasso.setCheckable(False)  # Not checkable anymore
        self.btn_lasso.setStyleSheet(
            "background-color: lightblue; color: black;"
        )  # Different color for normal mode with black text

        # self.btn_lasso.setToolTip(
        #    "Toggle between Normal navigation, Lasso selection and Point selection modes"
        # )
        self.btn_lasso.clicked.connect(self.toggle_interaction_mode)
        controls_layout.addWidget(self.btn_lasso)

        # Zoom/Pan sub-group
        self.zoom_group = QGroupBox("Zoom/Pan")
        zoom_layout = QGridLayout(self.zoom_group)

        self.btn_pan_up = QPushButton("↑")
        self.btn_pan_up.clicked.connect(self.pan_up)
        zoom_layout.addWidget(self.btn_pan_up, 0, 1)

        self.btn_pan_down = QPushButton("↓")
        self.btn_pan_down.clicked.connect(self.pan_down)
        zoom_layout.addWidget(self.btn_pan_down, 1, 1)

        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.clicked.connect(self.zoom_in_both)
        zoom_layout.addWidget(self.btn_zoom_in, 0, 2)

        self.btn_zoom_out = QPushButton("-")
        self.btn_zoom_out.clicked.connect(self.zoom_out_both)
        zoom_layout.addWidget(self.btn_zoom_out, 0, 0)

        self.btn_pan_left = QPushButton("←")
        self.btn_pan_left.clicked.connect(self.pan_left)
        zoom_layout.addWidget(self.btn_pan_left, 1, 0)

        self.btn_pan_right = QPushButton("→")
        self.btn_pan_right.clicked.connect(self.pan_right)
        zoom_layout.addWidget(self.btn_pan_right, 1, 2)

        # REMOVE reset_view button here; we place it at bottom instead

        controls_layout.addWidget(self.zoom_group)

        self.btn_show_additional_controls = QPushButton("Show Additional Controls")
        self.btn_show_additional_controls.clicked.connect(self.show_additional_controls)
        controls_layout.addWidget(self.btn_show_additional_controls)

        # (3) Reset view button at the bottom
        self.btn_reset_view = QPushButton("Reset view (r)")
        self.btn_reset_view.clicked.connect(self.set_axes)
        # Add with optional alignment (e.g. center):
        controls_layout.addWidget(self.btn_reset_view, 0, Qt.AlignmentFlag.AlignLeft)
        self.top_right_layout.addWidget(self.controls_group)

        # ~~~~~~ t-SNE Group ~~~~~~
        # Create a box where both t-SNE and marker box can be added
        self.col_3_layout = QVBoxLayout()

        self.tsne_group = QGroupBox("t-SNE")
        self.tsne_group.setMaximumWidth(160)
        tsne_layout = QVBoxLayout(self.tsne_group)

        # t-SNE parameter grid
        tsne_params_layout = QGridLayout()
        self.lrtext_label = QLabel("Learning rate:")
        tsne_params_layout.addWidget(self.lrtext_label, 0, 0)
        self.lrbox = QLineEdit("10")
        tsne_params_layout.addWidget(self.lrbox, 0, 1)

        self.eetext_label = QLabel("Early exaggeration:")
        tsne_params_layout.addWidget(self.eetext_label, 1, 0)
        self.eebox = QLineEdit("10")
        tsne_params_layout.addWidget(self.eebox, 1, 1)

        self.pertext_label = QLabel("Perplexity:")
        tsne_params_layout.addWidget(self.pertext_label, 2, 0)
        self.perbox = QLineEdit("30")
        tsne_params_layout.addWidget(self.perbox, 2, 1)
        tsne_layout.addLayout(tsne_params_layout)

        # t-SNE (only selected) checkbox
        self.selected_only_check = QCheckBox("only selected\ncategories")
        self.parent.selected_only = self.selected_only_check  # Store reference
        tsne_layout.addWidget(self.selected_only_check)

        # Run t-SNE button
        self.btn_run_tsne = QPushButton("Run t-SNE")
        self.btn_run_tsne.clicked.connect(self.run_tsne)
        tsne_layout.addWidget(self.btn_run_tsne)

        self.tsne_group.setLayout(tsne_layout)
        self.col_3_layout.addWidget(self.tsne_group)

        # Marker size controls
        marker_size_box = QGroupBox("Marker Size")
        marker_size_layout = QHBoxLayout(marker_size_box)
        self.btn_marker_decrease = QPushButton("-")
        self.btn_marker_decrease.clicked.connect(self.decrease_marker_size)
        marker_size_layout.addWidget(self.btn_marker_decrease)

        self.btn_marker_increase = QPushButton("+")
        self.btn_marker_increase.clicked.connect(self.increase_marker_size)
        marker_size_layout.addWidget(self.btn_marker_increase)
        self.col_3_layout.addWidget(marker_size_box)

        self.top_right_layout.addLayout(self.col_3_layout)
        # Add the top layout (Categories + Controls + t-SNE) to the right panel
        self.right_layout.addLayout(self.top_right_layout)

        # -------------------------------------------------------------------------
        # BOTTOM AREA: (1) Max-Traces row, (2) PlotWidget, (3) Reset View button
        # -------------------------------------------------------------------------
        bottom_layout = QVBoxLayout()

        # (1) Horizontal layout for max-traces label/field
        max_traces_layout = QHBoxLayout()
        self.max_traces_label = QLabel(
            "Number of maximum plotted traces\n(increasing slows selection):"
        )
        max_traces_layout.addWidget(self.max_traces_label)
        self.max_traces_box = QLineEdit("100")
        max_traces_layout.addWidget(self.max_traces_box)
        # Trace-speedup controls
        plot_speedup_layout = QHBoxLayout()
        self.plotspeeduptext_label = QLabel("Trace speedup:")
        max_traces_layout.addWidget(self.plotspeeduptext_label)
        self.plotspeedupbox = QLineEdit("10")
        max_traces_layout.addWidget(self.plotspeedupbox)

        # Trace type dropdown
        self.trace_type_label = QLabel("Trace type:")
        max_traces_layout.addWidget(self.trace_type_label)
        self.trace_type_combo = QComboBox()
        self.trace_type_combo.addItems(["length-filtered", "cut", "cut_stretched"])
        self.trace_type_combo.setCurrentText("length-filtered")  # Default selection
        self.trace_type_combo.currentTextChanged.connect(self.on_trace_type_changed)
        max_traces_layout.addWidget(self.trace_type_combo)

        # Length cutoff for trace plot
        self.length_cutoff_label = QLabel("Length cutoff plot:")
        max_traces_layout.addWidget(self.length_cutoff_label)
        # Default to 0.5 * threshold (assume threshold around 1000, so default 500)
        default_cutoff = int(getattr(self.parent.plot1, "threshold", 1500) * 0.6)
        self.length_cutoff_box = QLineEdit(str(default_cutoff))
        self.length_cutoff_box.textChanged.connect(self.on_length_cutoff_changed)
        max_traces_layout.addWidget(self.length_cutoff_box)

        controls_layout.addLayout(plot_speedup_layout)

        bottom_layout.addLayout(max_traces_layout)

        # (2) Trace Plot
        self.trace_view_widget = pg.PlotWidget()
        self.trace_view_widget.setBackground("w")
        self.trace_view_widget.setAntialiasing(True)
        self.trace_view_item = self.trace_view_widget.getPlotItem()
        self.trace_view_item.setTitle("Selected Traces")

        # Configure trace plot axes for black text and inside ticks
        self.trace_view_item.getAxis("left").setPen("k")
        self.trace_view_item.getAxis("right").setPen("k")
        self.trace_view_item.getAxis("bottom").setPen("k")
        self.trace_view_item.getAxis("left").setTextPen("k")
        self.trace_view_item.getAxis("right").setTextPen("k")
        self.trace_view_item.getAxis("bottom").setTextPen("k")

        # show tick labels inside the plot area instead of outside
        self.trace_view_item.getAxis("left").setStyle(showValues=True)
        self.trace_view_item.getAxis("bottom").setStyle(showValues=True)

        bottom_layout.addWidget(self.trace_view_widget, 1)

        self.right_layout.addLayout(bottom_layout)

        # Put the right widget in the splitter
        self.splitter.addWidget(self.right_widget)

        # =========================================================================
        # LASSO & INTERACTIONS
        # =========================================================================
        self.lasso = LassoSelector(self.scatter_plot_item, self.onselect)
        self.lasso.set_active(True)
        self.selection_regions = []

        # Initialize point highlight tracking
        self.point_highlights = []
        self.point_labels = []

        # Mouse interactions with pyqtgraph scene
        # self.scatter_plot_widget.scene().sigMouseClicked.connect(self.on_mouse_clicked)
        self.scatter_plot_widget.scene().sigMouseMoved.connect(self.on_mouse_moved)

        # Replace default mousePress/Release to handle custom logic
        self.scatter_plot_widget.mousePressEvent = self.on_press
        self.scatter_plot_widget.mouseReleaseEvent = self.on_release

        # Start in normal mode (not lasso mode), enable standard panning/zooming
        self.scatter_plot_item.getViewBox().setMouseMode(pg.ViewBox.PanMode)
        self.scatter_plot_item.getViewBox().setMouseEnabled(x=True, y=True)

        # Initialize lasso as inactive
        self.lasso.set_active(False)

        # Enable right-click context menu in scatter plot
        self.scatter_plot_widget.setContextMenuPolicy(
            Qt.ContextMenuPolicy.DefaultContextMenu
        )

        # If the ViewBox has no menu, create one
        vb = self.scatter_plot_item.getViewBox()
        if not hasattr(vb, "menu") or not vb.menu:
            vb.menu = pg.ViewBoxMenu(vb)
            vb.menu.setEnabled(True)

    def initial_init(self):
        """
        Previously called 'init2()'.
        Loads the DataFrame, sets up the checkboxes from program_attributes/active_categories,
        initializes any default axes (like 'Event duration (us)' and 'Mean event current (nA)'),
        calls update_scatterface().
        """
        try:
            # 1) Load the DataFrame from HDF
            self.metadata_df = self.parent.load_metadata_df()
            self.traces = self.parent.load_processed_traces(
                load_filtered=True
            )  # Default to length-filtered

            # Exit early if no data
            if self.metadata_df is None or len(self.metadata_df) == 0:
                self.warning("No valid metadata found; cannot initialize Tab2.")
                self.initialized = False
                return

            # 2) Prepare data for plotting
            if (
                self.labeldim1 in self.metadata_df.columns
                and self.labeldim2 in self.metadata_df.columns
            ):
                self.dataset_lowdim1 = self.metadata_df[self.labeldim1].values
                self.dataset_lowdim2 = self.metadata_df[self.labeldim2].values
            else:
                print(
                    f"Warning: Default dimensions {self.labeldim1} or {self.labeldim2} not found in DataFrame. Using fallback."
                )
                # Try to find some numeric columns to use as fallback
                numeric_cols = self.metadata_df.select_dtypes(
                    include=[np.number]
                ).columns
                if len(numeric_cols) >= 2:
                    self.dataset_lowdim1 = self.metadata_df[numeric_cols[0]].values
                    self.dataset_lowdim2 = self.metadata_df[numeric_cols[1]].values
                    self.labeldim1 = numeric_cols[0]
                    self.labeldim2 = numeric_cols[1]
                else:
                    # Last resort - create zeroed arrays
                    self.dataset_lowdim1 = np.zeros(len(self.metadata_df))
                    self.dataset_lowdim2 = np.zeros(len(self.metadata_df))

            # Initialize the parent.selected array if it doesn't exist
            if not hasattr(self.parent, "selected"):
                self.parent.selected = []

            # 3) Initialize UI with data
            self.init_comboboxes()
            self.init_checkboxes()

            # 4) Setup the scatter plots, etc.
            self.update_scatterface(setaxes=True)
            self.scatter_plot_item.setTitle(
                f"2D Representation of All Traces (n={len(self.traces)})"
            )
            self.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
            self.initialized = True
            print("PyQtGraph Tab2 initialized successfully")

        except Exception as e:
            import traceback

            print(f"Error in initial_init: {e}")
            traceback.print_exc()
            self.warning(f"Error initializing Tab2: {e}")
            self.initialized = False

    def re_init(self):
        """
        Called each time we switch BACK to tab2.
        Re-load the DataFrame from HDF, re-check active categories,
        re-plot accordingly.
        """
        if not self.parent.hdf_filepath or not os.path.exists(self.parent.hdf_filepath):
            self.warning("No HDF found for re_init.")
            return
        self.metadata_df = self.parent.load_metadata_df()
        if self.metadata_df is None:
            self.warning("No DF found in re_init.")
            return
        self.traces = self.parent.load_processed_traces(
            load_filtered=True
        )  # Default to length-filtered
        print(self.labeldim1, self.labeldim2)
        self.init_checkboxes()
        self.init_comboboxes()
        print(self.labeldim1, self.labeldim2)
        # re-draw with the current labeldim1/2
        if (
            self.labeldim1 in self.metadata_df.columns
            and self.labeldim2 in self.metadata_df.columns
        ):
            self.dataset_lowdim1 = self.metadata_df[self.labeldim1].values
            self.dataset_lowdim2 = self.metadata_df[self.labeldim2].values
        else:
            self.warning("Default dims not found in DF for re_init.")
            # fallback or just skip

        # update scatter with new DF
        self.update_scatterface(setaxes=True)
        print("re_init done for Tab2.")
        self.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

    def init_comboboxes(self, post_tsne=False):
        """
        Gathers numeric columns from self.metadata_df for low-dimensional plotting axes,
        excluding 'start', 'stop', and 'fulllength' columns. Other numeric
        columns like 'category' remain, so they can be plotted if desired.
        """
        if not hasattr(self, "metadata_df") or self.metadata_df is None:
            self.warning("No DataFrame loaded. Cannot initialize lowdims list.")
            return
        # Columns to exclude from the numeric list
        exclude_cols = {"start", "stop", "end", "fulllength"}  # can adjust if needed
        # Find numeric columns
        numeric_cols = self.metadata_df.select_dtypes(include=[np.number]).columns
        # Clear the old list and repopulate
        lowdims = []
        for col in numeric_cols:
            # Compare lowercased col name to exclude set
            if col.lower() not in exclude_cols:
                lowdims.append(col)
        # append current t-SNE
        if post_tsne:
            lowdims.append("current t-SNE dim1")
            lowdims.append("current t-SNE dim2")
        # flag to avoid re-triggering the comboboxes
        self.initialized = False
        self.dim1_combo.clear()
        self.dim2_combo.clear()
        self.dim1_combo.addItems(lowdims)
        self.dim2_combo.addItems(lowdims)

        # Set current index to match labeldim1/2
        try:
            self.dim1_combo.setCurrentIndex(lowdims.index(self.labeldim1))
            self.dim2_combo.setCurrentIndex(lowdims.index(self.labeldim2))
        except ValueError:
            # If labeldim1/2 are not in lowdims, set to first item
            if len(lowdims) > 0:
                self.dim1_combo.setCurrentIndex(0)
                self.dim2_combo.setCurrentIndex(min(1, len(lowdims) - 1))

        self.initialized = True

    def init_checkboxes(self):
        """
        Create checkboxes for each category from HDF attributes
        Arrange them in a 2-column layout
        """
        # Clear existing checkboxes
        for i in reversed(range(self.categories_scroll_layout.count())):
            self.categories_scroll_layout.itemAt(i).widget().deleteLater()

        self.checkboxes = []

        # Get categories from parent
        cat_list = self.parent.get_categories()
        if cat_list is None:
            self.warning("No categories found in HDF.")
            return

        # Create a grid layout for 2-column arrangement
        category_grid = QGridLayout()
        category_grid.setHorizontalSpacing(10)
        category_grid.setVerticalSpacing(5)

        # Create a checkbox for each category
        for idx, [cat_id, disp_name, is_active] in enumerate(cat_list):
            # Create checkbox
            checkbox = QCheckBox(disp_name)
            checkbox.setChecked(is_active)
            checkbox.stateChanged.connect(
                lambda state, c=cat_id: self.checkbox_handler(c, state)
            )

            # Create category indicator (color and symbol)
            indicator_layout = QHBoxLayout()
            indicator_layout.setContentsMargins(0, 0, 0, 0)
            indicator_layout.addWidget(checkbox)

            # Add colored symbol indicator using the correct symbol for each category
            symbol = self.symbols[cat_id]

            # Map symbol character to display character
            symbol_map = {
                "o": "●",  # Circle
                "^": "▲",  # Triangle up
                "s": "■",  # Square
                "v": "▼",  # Triangle down
                "D": "◆",  # Diamond
                "*": "✱",  # Star
                "p": "⬟",  # Pentagon
                "h": "⬢",  # Hexagon
            }

            display_symbol = symbol_map.get(
                symbol, "●"
            )  # Default to circle if not found

            color_indicator = QLabel(display_symbol)
            color_indicator.setStyleSheet(f"color: {self.colors[cat_id]}")
            color_indicator.setFont(QFont("Arial", 16))  # Larger font size
            indicator_layout.addWidget(color_indicator)

            # Add to layout container
            container = QWidget()
            container.setLayout(indicator_layout)

            # Calculate grid position (2 columns)
            row = idx
            category_grid.addWidget(container, row, 1)

            # Store checkbox
            self.checkboxes.append((cat_id, checkbox))

        # Add the grid to the scroll area
        grid_container = QWidget()
        grid_container.setLayout(category_grid)
        self.categories_scroll_layout.addWidget(grid_container)

        # Update category counts
        self.update_category_counts()

    def update_category_counts(self):
        """Update the category checkboxes to show counts"""
        if not hasattr(self, "metadata_df") or self.metadata_df is None:
            return

        for cat_id, checkbox in self.checkboxes:
            # Count how many events are in that category
            cat_count = (self.metadata_df["category"] == cat_id).sum()

            # Update checkbox text
            current_text = checkbox.text()
            if " (n=" in current_text:
                base_text = current_text.split(" (n=")[0]
            else:
                base_text = current_text
            if len(base_text) > 10:
                base_text = base_text[:10] + ".."
            checkbox.setText(f"{base_text} (n={cat_count})")

    def checkbox_handler(self, cat_id, state):
        """
        Handle checkbox state changes for category visibility
        """
        # Update the category active state in HDF
        hf_path = self.parent.hdf_filepath
        with tb.open_file(hf_path, mode="r+") as f:
            catgrp = f.root.program_attributes.active_categories
            cat_subgroup = catgrp._f_get_child(f"cat_{cat_id}")
            cat_subgroup._v_attrs.active = state == Qt.CheckState.Checked.value

        # Update the scatter plot
        self.update_scatterface()

    def on_combobox1_changed(self):
        """
        Called when user picks a new item in dim1_combo (X-axis).
        """
        if not self.initialized:
            return
        dim = self.dim1_combo.currentText()
        if dim in self.metadata_df.columns:
            self.dataset_lowdim1 = self.metadata_df[dim].values
            self.labeldim1 = dim
            self.update_scatterface(setaxes=True)
        elif dim == "current t-SNE dim1":
            self.dataset_lowdim1 = self.tsne_dim1
            self.labeldim1 = "current t-SNE dim1"
            self.update_scatterface(setaxes=True)
        elif dim == "current t-SNE dim2":
            self.dataset_lowdim1 = self.tsne_dim2
            self.labeldim1 = "current t-SNE dim2"
            self.update_scatterface(setaxes=True)
        else:
            self.warning(f"Dimension {dim} not found.")

    def on_combobox2_changed(self):
        """
        Called when user picks a new item in dim2_combo (Y-axis).
        """
        if not self.initialized:
            return
        dim = self.dim2_combo.currentText()
        if dim in self.metadata_df.columns:
            self.dataset_lowdim2 = self.metadata_df[dim].values
            self.labeldim2 = dim
            self.update_scatterface(setaxes=True)
        elif dim == "current t-SNE dim1":
            self.dataset_lowdim2 = self.tsne_dim1
            self.labeldim2 = "current t-SNE dim1"
            self.update_scatterface(setaxes=True)
        elif dim == "current t-SNE dim2":
            self.dataset_lowdim2 = self.tsne_dim2
            self.labeldim2 = "current t-SNE dim2"
            self.update_scatterface(setaxes=True)
        else:
            self.warning(f"Dimension {dim} not found.")

    def increase_marker_size(self):
        """Increase the marker size and update the plot"""
        self.markersize *= 1.2
        # self.marker_size_label.setText(f"Marker Size: {self.markersize:.1f}")
        self.update_scatterface()

    def decrease_marker_size(self):
        """Decrease the marker size and update the plot"""
        self.markersize = max(1.5, self.markersize / 1.2)  # Don't go below 3
        # self.marker_size_label.setText(f"Marker Size: {self.markersize:.1f}")
        self.update_scatterface()

    def toggle_interaction_mode(self):
        """
        Cycle through three interaction modes:
        0 = Normal (pan/zoom/right-click menu)
        1 = Lasso selection
        2 = Click single points
        """
        # Clear selected points and regions when switching modes
        self.parent.selected = []
        for point in self.point_highlights:
            self.scatter_plot_item.removeItem(point)
        self.point_highlights = []

        # Clear any existing selection regions
        for region in self.selection_regions:
            try:
                self.scatter_plot_item.removeItem(region)
            except:
                pass
        self.selection_regions = []

        # Cycle to next mode
        self.interaction_mode = (self.interaction_mode + 1) % 3

        if self.interaction_mode == 0:
            # Normal mode - standard navigation
            self.lasso.set_active(False)
            self.lasso.is_selecting = False
            self.btn_lasso.setText("Normal")
            self.btn_lasso.setStyleSheet("background-color: lightblue; color: black;")

            # Restore default cursor
            self.scatter_plot_widget.setCursor(Qt.CursorShape.ArrowCursor)

            # Enable normal mouse interaction for panning/zooming
            self.scatter_plot_item.getViewBox().setMouseEnabled(x=True, y=True)
            self.scatter_plot_item.getViewBox().setMouseMode(pg.ViewBox.PanMode)

            # Make scatterplots non-clickable to avoid conflicts with panning
            for scatter in self.scatterplots:
                scatter.opts["clickable"] = False

        elif self.interaction_mode == 1:
            # Lasso selection mode
            self.lasso.set_active(True)
            self.btn_lasso.setText("Lasso")
            self.btn_lasso.setStyleSheet("background-color: lightgreen; color: black;")

            # Change cursor to indicate drawing mode
            self.scatter_plot_widget.setCursor(Qt.CursorShape.CrossCursor)

            # Disable mouse interaction for ViewBox to avoid conflicts with lasso
            self.scatter_plot_item.getViewBox().setMouseEnabled(x=False, y=False)

            # Make scatterplots non-clickable
            for scatter in self.scatterplots:
                scatter.opts["clickable"] = False

        elif self.interaction_mode == 2:
            # Click single points mode
            self.lasso.set_active(False)
            self.lasso.is_selecting = False
            self.btn_lasso.setText("Click single points")
            self.btn_lasso.setStyleSheet("background-color: lightyellow; color: black;")

            # Restore default cursor
            self.scatter_plot_widget.setCursor(Qt.CursorShape.ArrowCursor)

            # Enable mouse interaction but in click mode (not pan mode)
            self.scatter_plot_item.getViewBox().setMouseEnabled(x=False, y=False)

            # Make sure all scatterplots are set to clickable
            for scatter in self.scatterplots:
                scatter.opts["clickable"] = True

    def update_scatterface(self, setaxes=False):
        """
        Update scatter plot based on the DataFrame and which categories are active.
        """
        try:
            # Clear all items from the scatter plot
            for scatter in self.scatterplots:
                try:
                    self.scatter_plot_item.removeItem(scatter)
                except Exception as e:
                    print(f"Error removing scatter item: {e}")
            self.scatterplots = []

            # Make sure we have data
            if not hasattr(self, "dataset_lowdim1") or not hasattr(
                self, "dataset_lowdim2"
            ):
                print("No dataset dimensions available")
                return

            # Get the data to plot
            arrX = self.dataset_lowdim1
            arrY = self.dataset_lowdim2
            if arrX is None or arrY is None:
                print("Dataset dimensions are None")
                return

            # Make sure we have valid metadata_df
            if not hasattr(self, "metadata_df") or self.metadata_df is None:
                print("No metadata DataFrame available")
                return

            # Get the list of active categories
            try:
                cat_list = self.parent.get_categories()
                if cat_list is None or len(cat_list) == 0:
                    print("No categories found")
                    return
            except Exception as e:
                print(f"Error getting categories: {e}")
                return

            # Plot each active category
            for [cat_code, disp_name, is_active] in cat_list:
                try:
                    if not is_active:
                        continue  # skip inactive categories

                    # Make sure cat_code is in range of our color/symbol lists
                    if cat_code >= len(self.colors) or cat_code >= len(self.symbols):
                        print(f"Category code {cat_code} out of range")
                        continue

                    # Get the indices for this category
                    subset_idx = self.metadata_df.index[
                        self.metadata_df["category"] == cat_code
                    ].tolist()
                    if len(subset_idx) == 0:
                        continue

                    # Get the data points for this category
                    x = [arrX[i] for i in subset_idx]
                    y = [arrY[i] for i in subset_idx]

                    # Skip if there are NaN values
                    if any(np.isnan(x)) or any(np.isnan(y)):
                        x = [val for val in x if not np.isnan(val)]
                        y = [val for val in y if not np.isnan(val)]
                        if len(x) == 0 or len(y) == 0:
                            continue

                    # Create a scatter plot for this category
                    symbol = self.symbols[cat_code]
                    if symbol in self.symbol_map:
                        pg_symbol = self.symbol_map[symbol]
                    else:
                        pg_symbol = "o"  # default to circle

                    # Create a ScatterPlotItem for this category
                    scatter = pg.ScatterPlotItem(
                        x=x,
                        y=y,
                        symbol=pg_symbol,
                        size=self.markersize,
                        pen=pg.mkPen(self.colors[cat_code]),
                        brush=pg.mkBrush(self.colors[cat_code]),
                        alpha=0.8,
                        data=subset_idx,  # Store indices for selection
                        clickable=True,  # Ensure points are always clickable
                    )

                    # Connect signals for interaction
                    # scatter.sigClicked.connect(self.on_scatter_clicked)

                    # Add to plot
                    self.scatter_plot_item.addItem(scatter)
                    self.scatterplots.append(scatter)
                except Exception as e:
                    print(f"Error plotting category {cat_code}: {e}")

            # Update axis labels
            self.scatter_plot_item.setLabel("bottom", self.labeldim1)
            self.scatter_plot_item.setLabel("left", self.labeldim2)

            # We no longer highlight selected points with red circles
            # Selection regions are managed in onselect()

            # Update axes limits if requested
            if setaxes:
                self.set_axes()

        except Exception as e:
            import traceback

            print(f"Error in update_scatterface: {e}")
            traceback.print_exc()

    def update_trace(self):
        """
        Update the trace plot for all selected indices.
        Optimized for performance with large numbers of selected traces.
        """
        try:
            # Clear the trace view
            self.trace_view_item.clear()

            # Set speedup factor - use higher value for large selections
            try:
                base_speedup = int(self.plotspeedupbox.text())
            except ValueError:
                base_speedup = 10

            # If no traces selected, exit early
            if not hasattr(self.parent, "selected") or not self.parent.selected:
                self.trace_view_item.setTitle("Selected traces (n=0)")
                return

            # Convert to integer array once for efficiency
            try:
                valid_indices = np.array(
                    [
                        int(idx)
                        for idx in self.parent.selected
                        if isinstance(idx, (int, float, str, np.integer))
                    ]
                )
            except (TypeError, ValueError) as e:
                print(f"Warning: Error converting indices: {e}")
                valid_indices = np.array([])

            # Filter out invalid indices
            valid_indices = valid_indices[
                (valid_indices >= 0) & (valid_indices < len(self.traces))
            ]

            # Exit early if no valid indices
            if len(valid_indices) == 0:
                self.trace_view_item.setTitle("Selected traces (n=0)")
                return

            # Display all traces
            display_indices = valid_indices
            if len(display_indices) == 1:
                trace_title = f"Selected trace (n={len(valid_indices)}), index={display_indices[0]}"
            else:
                trace_title = f"Selected traces (n={len(valid_indices)})"

            # Calculate line width once
            line_width = 1

            # Pre-create pen object for reuse
            pen = pg.mkPen(
                color=(0, 0, 0, 100),
                width=line_width,
                cosmetic=True,
            )

            # Batch add traces for better performance
            plot_items = []
            # get value from the text box and convert to int
            try:
                number_plotted_traces = int(self.max_traces_box.text())
            except:
                number_plotted_traces = 100
            # Dynamic speedup factor based on selection size and if single-select is enabled
            if len(self.parent.selected) < 101:
                speedupfactor = 1
            else:
                speedupfactor = base_speedup

            for idx in display_indices[:number_plotted_traces]:
                trace_data = self.traces[idx]
                x = np.arange(0, len(trace_data), speedupfactor)
                y = trace_data[::speedupfactor]
                trace_curve = pg.PlotCurveItem(x=x, y=y, pen=pen)
                plot_items.append(trace_curve)
            # set y limit to cutoff value
            try:
                length_cutoff = float(self.length_cutoff_box.text())
            except ValueError:
                length_cutoff = 1000
            if len(plot_items) > 0:
                self.trace_view_item.setXRange(0, length_cutoff)

            # Add all traces at once for better performance
            for item in plot_items:
                self.trace_view_item.addItem(item)

            # Update title
            self.trace_view_item.setTitle(trace_title)

        except Exception as e:
            import traceback

            traceback.print_exc()
            print(f"Error in update_trace: {e}")

    def on_press(self, event):
        """Handle mouse press events for QMouseEvent"""
        # Get view position using the event position
        # Handle different Qt versions (position() in Qt6, pos() in Qt5)
        if hasattr(event, "position"):
            pos_point = event.position().toPoint()
        else:
            pos_point = event.pos()

        pos = self.scatter_plot_widget.mapToScene(pos_point)
        view_pos = self.scatter_plot_item.vb.mapSceneToView(pos)
        self.start_point = view_pos

        # Mode 0: Normal - let the default ViewBox handle everything
        if self.interaction_mode == 0:
            # Call the original widget's mouse press event for normal panning/zooming
            pg.PlotWidget.mousePressEvent(self.scatter_plot_widget, event)
            return

        # Mode 1: Lasso selection mode
        elif self.interaction_mode == 1 and event.button() == Qt.MouseButton.LeftButton:
            # Disable normal mouse interaction for the plot during lasso selection
            self.scatter_plot_item.getViewBox().setMouseEnabled(x=False, y=False)
            self.lasso.start_selection(view_pos)
            # Prevent event from propagating to avoid conflicts
            event.accept()
            return

        # Mode 2: Click single points mode
        elif self.interaction_mode == 2 and event.button() == Qt.MouseButton.LeftButton:
            # Let the event propagate for point selection via sigClicked
            # The actual point selection will be handled by on_scatter_clicked
            pass

        # For other cases (like right clicks), let the event propagate normally
        if self.interaction_mode == 0:
            pg.PlotWidget.mousePressEvent(self.scatter_plot_widget, event)

    def on_mouse_moved(self, pos):
        """Handle mouse move events"""
        if self.scatter_plot_widget.sceneBoundingRect().contains(pos):
            view_pos = self.scatter_plot_item.vb.mapSceneToView(pos)
            # Update the lasso selection if active and selecting
            if self.lasso.is_active and self.lasso.is_selecting:
                self.lasso.update_selection(view_pos)

    def on_release(self, event):
        """Handle mouse release events for QMouseEvent"""
        # Get view position using the event position
        # Handle different Qt versions (position() in Qt6, pos() in Qt5)
        if hasattr(event, "position"):
            pos_point = event.position().toPoint()
        else:
            pos_point = event.pos()

        pos = self.scatter_plot_widget.mapToScene(pos_point)
        view_pos = self.scatter_plot_item.vb.mapSceneToView(pos)

        # Mode 0: Normal - let the default ViewBox handle everything
        if self.interaction_mode == 0:
            # Call the original widget's mouse release event for normal panning/zooming
            pg.PlotWidget.mouseReleaseEvent(self.scatter_plot_widget, event)
            return

        # Mode 1: Lasso selection mode
        elif self.interaction_mode == 1 and event.button() == Qt.MouseButton.LeftButton:
            if self.lasso.is_active and self.lasso.is_selecting:
                self.lasso.end_selection()
                event.accept()  # Prevent event from propagating
            return

        # Mode 2: Click single points mode
        elif self.interaction_mode == 2 and event.button() == Qt.MouseButton.LeftButton:
            # check if movement has occurred from the start point
            if self.start_point is not None:
                x, y = view_pos.x(), view_pos.y()
                x_old, y_old = self.start_point.x(), self.start_point.y()
                if np.linalg.norm([x - x_old, y - y_old]) < 1e-3:
                    self.handle_point_selection(view_pos)
                    event.accept()

    def on_mouse_clicked(self, event):
        """
        Handle mouse click events
        Handles right-clicks for context menu and point selection
        """
        print(f"Mouse clicked at {event.scenePos()}")
        # If right-click, let the context menu handle it
        if event.button() == Qt.MouseButton.RightButton:
            return

        # If in Lasso mode and left-clicking, handle lasso selection
        if self.btn_lasso.isChecked() and event.button() == Qt.MouseButton.LeftButton:
            # Lasso selection is handled in on_press and on_release
            event.accept()
            return

    def handle_point_selection(self, pos):
        """Handle selection of the closest point to a click"""
        if not hasattr(self, "dataset_lowdim1") or self.dataset_lowdim1 is None:
            return

        # Get active categories
        cats = self.parent.get_categories(onlygetactive=True)
        active_cats = [x[0] for x in cats]

        # Create mask for active categories
        active_mask = self.metadata_df["category"].isin(active_cats)

        # Find closest point within active categories
        x, y = pos.x(), pos.y()

        rangex = np.nanmax(self.dataset_lowdim1) - np.nanmin(self.dataset_lowdim1)
        rangey = np.nanmax(self.dataset_lowdim2) - np.nanmin(self.dataset_lowdim2)

        # Calculate distances to all points
        distances = np.ma.masked_where(
            ~active_mask,
            ((self.dataset_lowdim1 - x) / rangex) ** 2
            + ((self.dataset_lowdim2 - y) / rangey) ** 2,
        )

        # Find the closest point, ignoring masked values
        i = np.nanargmin(distances)

        # check if ctrl is pressed to clear/add selection
        if self.ctrl_is_pressed:
            if i in self.parent.selected:
                self.parent.selected.remove(i)
            else:
                self.parent.selected.append(i)
        else:
            if i in self.parent.selected and len(self.parent.selected) == 1:
                self.parent.selected = []
            else:
                self.parent.selected = [i]

        for highlight in self.point_highlights:
            self.scatter_plot_item.removeItem(highlight)
        self.point_highlights = []
        for idx in self.parent.selected:
            # Add red circle highlight for individually selected points
            x_val = float(self.dataset_lowdim1[idx])
            y_val = float(self.dataset_lowdim2[idx])

            # Create a visible highlight - larger size for better visibility
            highlight = pg.ScatterPlotItem(
                x=[x_val],
                y=[y_val],
                symbol="o",
                size=self.markersize * 5.0,  # Much larger for better visibility
                pen=pg.mkPen("r", width=3),  # Thicker outline
                brush=pg.mkBrush(None),  # Transparent fill
                clickable=False,  # Don't make highlights clickable
            )

            highlight.setZValue(100)  # Make highlight appear on top
            self.scatter_plot_item.addItem(highlight)
            self.point_highlights.append(highlight)
        # Only update trace display
        self.update_trace()

    def onselect(self, verts):
        """
        Handle selection of points using the lasso tool.
        Optimized for performance with large datasets.
        """
        # time1 = time.time()
        if not hasattr(self, "dataset_lowdim1") or self.dataset_lowdim1 is None:
            return

        # Check if no vertices or modifier keys conflict
        if not verts or (self.ctrl_is_pressed and self.shift_is_pressed):
            return

        # If neither SHIFT nor CTRL is pressed, clear the selection and polygons
        if not self.ctrl_is_pressed and not self.shift_is_pressed:
            self.parent.selected = []
            # Clear all visual regions
            for region in self.selection_regions:
                self.scatter_plot_item.removeItem(region)
            self.selection_regions = []
        # Create a selection region with red outline and light red fill

        region = SelectionRegion(
            vertices=verts,
            pen=pg.mkPen(color=(255, 0, 0), width=2),  # Red outline
            brush=pg.mkBrush(color=(255, 0, 0, 140)),  # Light red fill with alpha=0.3
        )

        self.scatter_plot_item.addItem(region)
        self.selection_regions.append(region)
        # time2 = time.time(

        # Get active categories
        cats = self.parent.get_categories(onlygetactive=True)
        active_cats = [x[0] for x in cats]

        # Create mask for active categories
        active_mask = self.metadata_df["category"].isin(active_cats)

        # Create polygon from vertices
        polygon = ShapelyPolygon(verts)

        # Use numpy for faster containment testing
        # Get all valid points in active categories
        active_ids = np.array(self.metadata_df[active_mask].index)
        x_values = self.dataset_lowdim1[active_ids]
        y_values = self.dataset_lowdim2[active_ids]

        # Filter out NaN values
        valid_mask = ~(np.isnan(x_values) | np.isnan(y_values))
        valid_ids = active_ids[valid_mask]
        valid_x = x_values[valid_mask]
        valid_y = y_values[valid_mask]

        # Prepare arrays for batch processing
        # Instead of creating individual Point objects and checking each one,
        # we'll prepare the points as arrays and use batch containment testing
        contained_indices = []
        # time3 = time.time()
        # Process in batches of 1000 for better performance
        batch_size = 1000
        for i in range(0, len(valid_ids), batch_size):
            batch_ids = valid_ids[i : i + batch_size]
            batch_x = valid_x[i : i + batch_size]
            batch_y = valid_y[i : i + batch_size]

            # Process batch with vectorized operations where possible
            # For each point, check if it's in the polygon
            batch_contained = []
            for j in range(len(batch_ids)):
                if polygon.contains(Point(batch_x[j], batch_y[j])):
                    batch_contained.append(batch_ids[j])

            contained_indices.extend(batch_contained)
        # time4 = time.time()
        # Ensure parent.selected is a list
        if not hasattr(self.parent, "selected") or not isinstance(
            self.parent.selected, list
        ):
            self.parent.selected = []

        # Apply selection logic - but with fewer iterations
        if self.shift_is_pressed:
            # Toggle selection (more efficient)
            current_set = set(self.parent.selected)
            contained_set = set(contained_indices)

            # Find points to remove (in both sets)
            to_remove = current_set.intersection(contained_set)
            # Find points to add (in contained but not current)
            to_add = contained_set - current_set

            # Update selection efficiently
            self.parent.selected = list(current_set - to_remove)
            self.parent.selected.extend(to_add)
        else:
            # Add to selection (existing + new contained points)
            current_set = set(self.parent.selected)
            self.parent.selected = list(current_set.union(contained_indices))
        # time5 = time.time()
        # Update the trace plot with higher threshold for speedup
        self.update_trace()
        # time6 = time.time()

    def on_select_rect(self, e_click, e_release):
        """
        Handle rectangle selection for zooming or selection.
        """
        # If zoom mode is active, zoom to the selected region
        if self.zoomactive:
            # Get rectangle coordinates
            x0, y0 = e_click.x(), e_click.y()
            x1, y1 = e_release.x(), e_release.y()

            # Ensure rectangle has meaningful size
            if abs(x1 - x0) > 0.001 and abs(y1 - y0) > 0.001:
                # Set axis limits to selected region
                self.scatter_plot_item.setXRange(min(x0, x1), max(x0, x1))
                self.scatter_plot_item.setYRange(min(y0, y1), max(y0, y1))
        else:
            # In selection mode, use rectangle to select points
            verts = [
                (e_click.x(), e_click.y()),
                (e_release.x(), e_click.y()),
                (e_release.x(), e_release.y()),
                (e_click.x(), e_release.y()),
            ]
            self.onselect(verts)

    def set_axes(self, event=None, custom_xlim=None, custom_ylim=None):
        """
        Set the axes limits based on the data or custom ranges.
        """
        # Get active categories
        cats = self.parent.get_categories(onlygetactive=True)
        active_cats = [x[0] for x in cats]

        # Create mask for active categories
        active_mask = self.metadata_df["category"].isin(active_cats)

        # Set X limits
        if custom_xlim is None:
            try:
                minx = np.nanmin(self.dataset_lowdim1[active_mask])
                maxx = np.nanmax(self.dataset_lowdim1[active_mask])

                # Add padding
                diffx = maxx - minx if maxx != minx else 0.1
                padding = diffx * 0.2
                self.scatter_plot_item.setXRange(minx - padding, maxx + padding)
            except (ValueError, IndexError):
                # Fall back to autoscale if there's an error
                self.scatter_plot_item.autoRange()
        else:
            self.scatter_plot_item.setXRange(custom_xlim[0], custom_xlim[1])

        # Set Y limits
        if custom_ylim is None:
            try:
                miny = np.nanmin(self.dataset_lowdim2[active_mask])
                maxy = np.nanmax(self.dataset_lowdim2[active_mask])

                # Add padding
                diffy = maxy - miny if maxy != miny else 0.1
                padding = diffy * 0.2
                self.scatter_plot_item.setYRange(miny - padding, maxy + padding)
            except (ValueError, IndexError):
                # Fall back to autoscale if there's an error
                self.scatter_plot_item.autoRange()
        else:
            self.scatter_plot_item.setYRange(custom_ylim[0], custom_ylim[1])

    def keyPressEvent(self, event):
        """Handle key press events"""
        # Skip if no data loaded
        if not hasattr(self, "metadata_df") or self.metadata_df is None:
            super().keyPressEvent(event)
            return

        # Track modifier keys
        if event.key() == Qt.Key.Key_Control:
            self.ctrl_is_pressed = True
        elif event.key() == Qt.Key.Key_Shift:
            self.shift_is_pressed = True

        # Handle navigation keys
        key = event.key()

        # Clear all selection polygons with Escape key
        if key == Qt.Key.Key_Escape:
            # Clear all selection regions
            for region in self.selection_regions:
                self.scatter_plot_item.removeItem(region)
            self.selection_regions = []
            # Clear individual point highlights if they exist
            if hasattr(self, "point_highlights"):
                for highlight in self.point_highlights:
                    self.scatter_plot_item.removeItem(highlight)
                self.point_highlights = []
            if hasattr(self, "point_labels"):
                for label in self.point_labels:
                    self.scatter_plot_item.removeItem(label)
                self.point_labels = []

        # Toggle interaction mode with 'f' key (cycles through Normal/Lasso/Click)
        elif key == Qt.Key.Key_F:
            self.toggle_interaction_mode()

        # Keep 't' key for backward compatibility (cycles through modes)
        elif key == Qt.Key.Key_T:
            self.toggle_interaction_mode()

        # Zoom and pan controls
        elif key == Qt.Key.Key_R:
            self.set_axes()
        elif key == Qt.Key.Key_Plus:
            self.zoom_in_both()
        elif key == Qt.Key.Key_Minus:
            self.zoom_out_both()
        elif key == Qt.Key.Key_W:
            self.zoom_in_y()
        elif key == Qt.Key.Key_S:
            self.zoom_out_y()
        elif key == Qt.Key.Key_D:
            self.zoom_in_x()
        elif key == Qt.Key.Key_A:
            self.zoom_out_x()
        elif key == Qt.Key.Key_Right:
            self.pan_right()
        elif key == Qt.Key.Key_Left:
            self.pan_left()
        elif key == Qt.Key.Key_Up:
            self.pan_up()
        elif key == Qt.Key.Key_Down:
            self.pan_down()

        # Debugging keys
        elif key == Qt.Key.Key_P:
            if hasattr(self.parent, "selected"):
                print("Selected indices:", self.parent.selected)

        # Category assignment
        elif key >= Qt.Key.Key_0 and key <= Qt.Key.Key_9:
            # Convert Qt key to digit
            n = key - Qt.Key.Key_0
            self.assign_category(n)

        # Delete (set to category 10)
        elif key == Qt.Key.Key_Delete:
            self.assign_category(10)
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        """Handle key release events"""
        # Track modifier keys
        if event.key() == Qt.Key.Key_Control:
            self.ctrl_is_pressed = False
        elif event.key() == Qt.Key.Key_Shift:
            self.shift_is_pressed = False

        super().keyReleaseEvent(event)

    def assign_category(self, cat_code):
        """Assign the selected points to the given category"""
        # Check if we have selected points
        if not hasattr(self.parent, "selected") or len(self.parent.selected) == 0:
            return

        # Check if category exists, create if not
        cat_ids = [c[0] for c in self.parent.get_categories()]
        if cat_code not in cat_ids:
            if cat_code == 10:
                self.parent.create_category(label="Deleted", n=cat_code)
            else:
                # Open dialog to create category
                self.open_category_dialog(cat_code)
                return

        # If we get here, the category exists (or was just created), so assign points
        for idx in self.parent.selected:
            self.metadata_df.at[idx, "category"] = cat_code

        # Update the scatter plot
        self.update_scatterface()
        self.update_category_counts()

    def open_category_dialog(self, cat_code):
        """Open a dialog to create a new category"""
        dialog = misc.CategoryDialog()
        dialog.category_submitted.connect(
            lambda label: self.create_category_and_assign(label, cat_code)
        )
        dialog.exec()

    def create_category_and_assign(self, label, cat_code):
        """Create a new category and assign selected points to it"""
        self.parent.create_category(label=label, n=cat_code)
        self.init_checkboxes()
        self.assign_category(cat_code)

    def zoom_in_x(self):
        """Zoom in on the X axis"""
        xmin, xmax = self.scatter_plot_item.getViewBox().viewRange()[0]
        diff = xmax - xmin
        self.scatter_plot_item.setXRange(xmin + diff * 0.2, xmax - diff * 0.2)

    def zoom_out_x(self):
        """Zoom out on the X axis"""
        xmin, xmax = self.scatter_plot_item.getViewBox().viewRange()[0]
        diff = xmax - xmin
        self.scatter_plot_item.setXRange(xmin - diff * 0.2, xmax + diff * 0.2)

    def zoom_in_y(self):
        """Zoom in on the Y axis"""
        ymin, ymax = self.scatter_plot_item.getViewBox().viewRange()[1]
        diff = ymax - ymin
        self.scatter_plot_item.setYRange(ymin + diff * 0.2, ymax - diff * 0.2)

    def zoom_out_y(self):
        """Zoom out on the Y axis"""
        ymin, ymax = self.scatter_plot_item.getViewBox().viewRange()[1]
        diff = ymax - ymin
        self.scatter_plot_item.setYRange(ymin - diff * 0.2, ymax + diff * 0.2)

    def pan_left(self):
        """Pan left"""
        xmin, xmax = self.scatter_plot_item.getViewBox().viewRange()[0]
        diff = xmax - xmin
        self.scatter_plot_item.setXRange(xmin - diff * 0.2, xmax - diff * 0.2)

    def pan_right(self):
        """Pan right"""
        xmin, xmax = self.scatter_plot_item.getViewBox().viewRange()[0]
        diff = xmax - xmin
        self.scatter_plot_item.setXRange(xmin + diff * 0.2, xmax + diff * 0.2)

    def pan_up(self):
        """Pan up"""
        ymin, ymax = self.scatter_plot_item.getViewBox().viewRange()[1]
        diff = ymax - ymin
        self.scatter_plot_item.setYRange(ymin + diff * 0.2, ymax + diff * 0.2)

    def pan_down(self):
        """Pan down"""
        ymin, ymax = self.scatter_plot_item.getViewBox().viewRange()[1]
        diff = ymax - ymin
        self.scatter_plot_item.setYRange(ymin - diff * 0.2, ymax - diff * 0.2)

    def zoom_in_both(self):
        """Zoom in on both axes"""
        self.zoom_in_x()
        self.zoom_in_y()

    def zoom_out_both(self):
        """Zoom out on both axes"""
        self.zoom_out_x()
        self.zoom_out_y()

    def run_tsne(self):
        """Run t-SNE on the trace data"""
        if hasattr(self, "tsne_dim1"):
            self.prompt_keep_tsne()

        # Get t-SNE parameters
        try:
            learning_rate = float(self.lrbox.text())
            early_exaggeration = int(self.eebox.text())
            perplexity = int(self.perbox.text())
        except ValueError:
            self.warning("Invalid t-SNE parameters. Using defaults.")
            learning_rate = 10.0
            early_exaggeration = 10
            perplexity = 30

        # Create t-SNE object
        embed = TSNE(
            n_components=2,
            learning_rate=learning_rate,
            early_exaggeration=early_exaggeration,
            perplexity=perplexity,
            init="random",
            verbose=0,
        )

        # Show progress dialog
        self.progress_dialog = QDialog(self)
        self.progress_dialog.setWindowTitle("Running t-SNE...")
        self.progress_layout = QVBoxLayout(self.progress_dialog)
        self.progress_label = QLabel("Running t-SNE. This may take a while...")
        self.progress_layout.addWidget(self.progress_label)

        self.progress_dialog.setMinimumWidth(300)
        self.progress_dialog.show()

        self.compute_tsne(embed)

    def compute_tsne(self, embed):
        """Compute t-SNE on the selected data"""
        # Get selected categories if needed
        mask = np.ones((len(self.traces), 2), dtype=bool)

        if self.selected_only_check.isChecked():
            cats = []
            for cat_id, checkbox in self.checkboxes:
                if checkbox.isChecked():
                    cats.append(cat_id)
        else:
            cats = [n for n in range(10)]

        # Create mask for selected categories
        for i in range(len(self.traces)):
            if self.metadata_df["category"][i] in cats:
                mask[i] = np.array([False, False])

        # Get the data
        data = self.traces

        # Invert mask to get selected traces
        mask_inv = np.invert(mask[:, 0])
        data_filtered = data[mask_inv]

        # Run t-SNE
        tsne_new = embed.fit_transform(data_filtered)

        # Create masked array for results
        tsne_mask = np.ma.masked_array(np.zeros((len(data), 2)), mask=mask, dtype=float)

        # Fill in results
        counter = 0
        for i in range(len(data)):
            if not mask[i, 0]:
                tsne_mask[i] = tsne_new[counter]
                counter += 1
            else:
                tsne_mask[i] = np.NaN

        # Verify all data was used
        if counter != len(data_filtered):
            print(f"Length of counter: {counter}; Length of data: {len(data_filtered)}")
            self.warning("Error: counter is not equal to the number of unmasked traces")
            return

        # Store results
        self.tsne_dim1 = tsne_mask[:, 0]
        self.tsne_dim2 = tsne_mask[:, 1]
        self.dataset_lowdim1 = self.tsne_dim1
        self.dataset_lowdim2 = self.tsne_dim2
        self.labeldim1 = "current t-SNE dim1"
        self.labeldim2 = "current t-SNE dim2"

        # Update UI
        self.init_comboboxes(post_tsne=True)
        self.stop_event = True
        self.update_scatterface(setaxes=True)
        self.progress_dialog.close()

    def prompt_keep_tsne(self, on_exit=False):
        """
        Ask the user if they want to keep the current t-SNE results
        """
        reply = QMessageBox.question(
            self,
            "Starting new t-SNE",
            "Would you like to keep the old t-SNE?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )

        if reply == QMessageBox.StandardButton.No:
            if on_exit:
                # Revert to standard dimensions
                self.labeldim2 = "Mean event current (nA)"
                self.labeldim1 = "Event duration (us)"
            return

        # Get a name for the t-SNE
        name, ok = QInputDialog.getText(
            self, "Name your T-SNE", "Enter t-SNE name:", text="t-SNE_1"
        )

        if not ok or not name:
            if on_exit:
                # Revert to standard dimensions
                self.labeldim2 = "Mean event current (nA)"
                self.labeldim1 = "Event duration (us)"
            return

        # Create new columns in the metadata DataFrame
        col1 = f"{name} dim1"
        col2 = f"{name} dim2"

        # Store t-SNE results
        self.metadata_df[col1] = self.tsne_dim1
        self.metadata_df[col2] = self.tsne_dim2

        # Update axis labels if needed
        if self.labeldim1 == "current t-SNE dim1":
            self.labeldim1 = col1
        if self.labeldim2 == "current t-SNE dim1":
            self.labeldim2 = col1
        if self.labeldim2 == "current t-SNE dim2":
            self.labeldim2 = col2
        if self.labeldim1 == "current t-SNE dim2":
            self.labeldim1 = col2

        # Clean up temporary t-SNE data
        delattr(self, "tsne_dim1")
        delattr(self, "tsne_dim2")

        # Update combo boxes and plot
        self.init_comboboxes()
        self.update_scatterface()

    def on_exit(self):
        """
        Called when the user switches away from Tab2.
        Save changes and clean up.
        """
        # Check if there's an unsaved t-SNE
        if hasattr(self, "tsne_dim1"):
            self.prompt_keep_tsne(on_exit=True)

        # Save the metadata DataFrame
        hf_path = self.parent.hdf_filepath
        if hf_path:
            self.parent.save_hdf()

    def show_additional_controls(self, event=None):
        text = "Additional controls: \n p: print all selected indices. \n Esc: clear highlighted areas \n w: zoom in y \n s: zoom out y \n d: zoom in x \n a: zoom out x"

        self.warning(text)

    def warning(self, msg):
        """Display a warning message"""
        print("Warning:", msg)
        QMessageBox.warning(self, "Warning", msg)

    def on_trace_type_changed(self, trace_type):
        """
        Called when user changes the trace type dropdown.
        Reloads traces with the appropriate parameters.
        """
        try:
            if trace_type == "length-filtered":
                self.traces = self.parent.load_processed_traces(load_filtered=True)
                print("Loaded length-filtered traces")
            elif trace_type == "cut":
                self.traces = self.parent.load_processed_traces(load_cut=True)
                print("Loaded cut traces")
            elif trace_type == "cut_stretched":
                self.traces = self.parent.load_processed_traces()
                print("Loaded cut_stretched traces")
            else:
                self.warning(f"Unknown trace type: {trace_type}")
                return

            # Update the trace plot if there are selected points
            self.update_trace()

        except Exception as e:
            self.warning(f"Error loading {trace_type} traces: {e}")
            print(f"Error in on_trace_type_changed: {e}")

    def on_length_cutoff_changed(self, text):
        """
        Called when user changes the length cutoff value.
        Updates the trace plot to show traces only up to the specified length.
        """
        try:
            cutoff_value = int(text)
            if cutoff_value > 0:
                # Update the trace plot with the new cutoff
                self.update_trace()
        except ValueError:
            # Invalid input, ignore
            pass

    # ...existing code...
