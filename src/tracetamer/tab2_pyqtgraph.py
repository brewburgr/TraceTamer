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
import datetime
import importlib.util
import json
import numpy as np
import pandas as pd
import tables as tb
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap, TSNE
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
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
    QProgressDialog,
    QSpinBox,
    QSizePolicy,
    QScrollArea,
)
from PyQt6.QtGui import QFont, QColor, QPen, QBrush
from PyQt6.QtCore import (
    Qt,
    pyqtSignal,
    pyqtSlot,
    QObject,
    QThread,
    QTimer,
    QPointF,
    QRectF,
    QPoint,
)
import time
import pyqtgraph as pg

from . import misc
from .flow_layout import FlowLayout
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import Point


def available_embedding_methods():
    """Return embedding methods in preferred order for installed packages."""
    methods = ["t-SNE", "UMAP", "Isomap", "PCA"]
    if importlib.util.find_spec("phate") is not None:
        methods.insert(0, "PHATE")
    return methods


# Stack reserved for the worker threads below, matching what CPython asks for
# its own threads. QThread instead takes the platform default, which is 512 KB
# on macOS and 1 MB on Windows, and numba's LLVM back end needs more than that
# to compile UMAP's kernels the first time one runs: it walks off the end of
# the stack and the process dies on the guard page, with no Python traceback.
# The reservation is address space, committed only as it is used, so asking for
# it costs nothing when the estimator does not compile anything.
WORKER_STACK_BYTES = 16 * 1024 * 1024


class EmbeddingWorker(QObject):
    """Run an estimator outside the GUI thread and allow its result to be ignored."""

    finished = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, estimator, data):
        super().__init__()
        self.estimator = estimator
        self.data = data
        self.cancelled = False

    @pyqtSlot()
    def run(self):
        try:
            result = self.estimator.fit_transform(self.data)
            self.finished.emit(None if self.cancelled else result)
        except Exception as exc:
            if self.cancelled:
                self.finished.emit(None)
            else:
                self.failed.emit(str(exc))


class ClusteringWorker(QObject):
    """Fit the displayed coordinates without blocking event review."""

    finished = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, estimator, data):
        super().__init__()
        self.estimator = estimator
        self.data = data
        self.cancelled = False

    @pyqtSlot()
    def run(self):
        try:
            labels = self.estimator.fit_predict(self.data)
            self.finished.emit(None if self.cancelled else labels)
        except Exception as exc:
            if self.cancelled:
                self.finished.emit(None)
            else:
                self.failed.emit(str(exc))


def clustering_category_plan(labels, method, slots, category_cap):
    """Map clusters to available category numbers, reserving the last for noise."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Clustering must return one integer label per event.")
    if not 1 <= category_cap <= len(slots):
        raise ValueError("The category limit exceeds the available category slots.")
    clusters, counts = np.unique(labels[labels >= 0], return_counts=True)
    names = {}
    prefix = method.lower()
    if method in ("DBSCAN", "HDBSCAN"):
        # Retain the largest groups, with deterministic ordering for equal sizes.
        order = np.lexsort((clusters, -counts))
        clusters = clusters[order][:category_cap - 1]
        assigned = np.full(len(labels), slots[-1], dtype=int)
        names[slots[-1]] = f"{prefix}_trash"
    elif method == "KMeans":
        if (labels < 0).any() or len(clusters) > category_cap:
            raise ValueError("KMeans returned more clusters than the category limit.")
        assigned = np.empty(len(labels), dtype=int)
    else:
        raise ValueError(f"Unknown clustering method: {method}")
    for number, (cluster, category) in enumerate(zip(clusters, slots), 1):
        assigned[labels == cluster] = category
        names[category] = f"{prefix}_{number}"
    return assigned, names


def normalize_clustering_coordinates(coordinates):
    """Scale each included axis to 0–1, mapping constant axes to zero."""
    coordinates = np.asarray(coordinates, dtype=float)
    minimum = coordinates.min(axis=0)
    span = coordinates.max(axis=0) - minimum
    return np.divide(coordinates - minimum, span,
                     out=np.zeros_like(coordinates), where=span > 0)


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
            "#808080",
            "#d81b60",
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

        # Mouse modes: 0=navigation, 1=multi-event, 2=single-event selection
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
        - Right side: controls, categories, and dimensionality reduction
                    bottom row for trace plot + max traces text field + Reset View button
        """

        # Create a splitter for left (scatter plot) and right (controls + trace)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 1)
        self.main_layout.addWidget(self.splitter)

        # =========================================================================
        # LEFT PANEL - Scatter Plot + Dimension Selectors
        # =========================================================================
        self.left_widget = QWidget()
        self.left_layout = QVBoxLayout(self.left_widget)

        # Dimension selector row (X-axis, Y-axis)
        dim_selector_layout = QHBoxLayout()

        self.dim2_label = QLabel("Y-Axis:")
        dim_selector_layout.addWidget(self.dim2_label)

        self.dim2_combo = QComboBox()
        self.dim2_combo.currentIndexChanged.connect(self.on_combobox2_changed)
        dim_selector_layout.addWidget(self.dim2_combo)

        self.dim1_label = QLabel("X-Axis:")
        dim_selector_layout.addWidget(self.dim1_label)

        self.dim1_combo = QComboBox()
        self.dim1_combo.currentIndexChanged.connect(self.on_combobox1_changed)
        dim_selector_layout.addWidget(self.dim1_combo)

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
        self.right_splitter = QSplitter(Qt.Orientation.Vertical)
        self.right_splitter.setChildrenCollapsible(False)
        self.right_layout.addWidget(self.right_splitter)

        # -------------------------------------------------------------------------
        # TOP ROW: Controls, Categories, Dimensionality Reduction
        # -------------------------------------------------------------------------
        # Share the available width and row height, wrapping whole panels when
        # they no longer fit. The scroll area keeps wrapped controls accessible
        # when the user gives more of the vertical splitter to the trace plot.
        self.controls_widget = QWidget()
        self.top_right_layout = FlowLayout(self.controls_widget, spacing=8)
        self.controls_scroll = QScrollArea()
        self.controls_scroll.setWidgetResizable(True)
        self.controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.controls_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.controls_scroll.setMinimumSize(0, 0)
        self.right_splitter.addWidget(self.controls_scroll)

        # ~~~~~~ Categories Group ~~~~~~
        self.categories_group = QGroupBox("Categories")
        self.categories_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.categories_layout = QVBoxLayout(self.categories_group)

        self.categories_scroll = QWidget()
        self.categories_scroll_layout = QVBoxLayout(self.categories_scroll)
        self.categories_scroll_layout.setContentsMargins(0, 0, 0, 0)
        self.categories_scroll_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # Category checkboxes get added dynamically to categories_scroll_layout
        self.categories_layout.addWidget(self.categories_scroll)

        # ~~~~~~ Controls Group ~~~~~~
        self.controls_group = QGroupBox("Controls")
        self.controls_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        controls_layout = QVBoxLayout(self.controls_group)
        controls_layout.setSpacing(6)
        controls_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # Interaction mode label
        self.lasso_mode_label = QLabel(
            "Interaction mode (F):"
        )
        self.lasso_mode_label.setToolTip(
            "Press F to cycle through navigation, multi-event selection and single-event selection."
        )
        self.lasso_mode_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        controls_layout.addWidget(self.lasso_mode_label)

        # Mode selection button (cycles through navigation/multi/single selection)
        self.btn_lasso = QPushButton("Navigation")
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
        zoom_layout.setContentsMargins(6, 6, 6, 6)
        zoom_layout.setSpacing(4)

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

        self.btn_show_additional_controls = QPushButton("Show key controls")
        self.btn_show_additional_controls.clicked.connect(self.show_additional_controls)
        self.btn_reset_view = QPushButton("Fit plot to trace (V)")
        self.btn_reset_view.clicked.connect(self.set_axes)
        view_buttons_layout = QHBoxLayout()
        view_buttons_layout.setSpacing(4)
        view_buttons_layout.addWidget(self.btn_reset_view)
        view_buttons_layout.addWidget(self.btn_show_additional_controls)
        self.top_right_layout.add(self.controls_group, stretch=1)
        self.top_right_layout.add(self.categories_group, stretch=1)

        # ~~~~~~ Dimensionality reduction + clustering dialog button ~~~~~~
        self.embedding_controls_widget = QWidget()
        self.col_3_layout = QVBoxLayout(self.embedding_controls_widget)
        self.col_3_layout.setContentsMargins(0, 0, 0, 0)

        self.tsne_group = QGroupBox("Dimensionality Reduction")
        self.tsne_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        tsne_layout = QVBoxLayout(self.tsne_group)
        tsne_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.embedding_method_combo = QComboBox()
        self.embedding_method_combo.addItems(available_embedding_methods())
        self.embedding_method_combo.setCurrentText("t-SNE")
        tsne_layout.addWidget(self.embedding_method_combo)

        dimensions_layout = QHBoxLayout()
        dimensions_layout.addWidget(QLabel("Number of dimensions:"))
        self.embedding_dimensions_box = QLineEdit("2")
        self.embedding_dimensions_box.setMaximumWidth(70)
        dimensions_layout.addWidget(self.embedding_dimensions_box)
        tsne_layout.addLayout(dimensions_layout)

        # Three parameter rows are reused for the selected method.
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

        self.embedding_parameter_labels = [
            self.lrtext_label,
            self.eetext_label,
            self.pertext_label,
        ]
        self.embedding_parameter_boxes = [self.lrbox, self.eebox, self.perbox]
        for box in self.embedding_parameter_boxes:
            box.setMaximumWidth(70)

        # Category filtering applies to every method.
        self.selected_only_check = QCheckBox("only selected categories")
        # checkboc true
        self.selected_only_check.setChecked(True)
        self.parent.selected_only = self.selected_only_check  # Store reference
        tsne_layout.addWidget(self.selected_only_check)

        self.custom_weighting_check = QCheckBox(
            "custom weighting matrix\n(useful for folding)"
        )
        self.custom_weighting_check.setChecked(False)
        self.custom_weighting_check.toggled.connect(self.on_custom_weighting_changed)
        tsne_layout.addWidget(self.custom_weighting_check)

        self.weighting_params_widget = QWidget()
        weighting_params_layout = QGridLayout(self.weighting_params_widget)
        weighting_params_layout.setContentsMargins(0, 0, 0, 0)
        self.weighting_start_label = QLabel("Weighting region start:")
        self.weighting_start_box = QLineEdit()
        weighting_params_layout.addWidget(self.weighting_start_label, 0, 0)
        weighting_params_layout.addWidget(self.weighting_start_box, 0, 1)
        self.weighting_width_label = QLabel("Weighting region width:")
        self.weighting_width_box = QLineEdit()
        weighting_params_layout.addWidget(self.weighting_width_label, 1, 0)
        weighting_params_layout.addWidget(self.weighting_width_box, 1, 1)
        self.weighting_factor_label = QLabel("Weighting factor:")
        self.weighting_factor_box = QLineEdit("3")
        weighting_params_layout.addWidget(self.weighting_factor_label, 2, 0)
        weighting_params_layout.addWidget(self.weighting_factor_box, 2, 1)
        self.weighting_params_widget.setVisible(False)
        tsne_layout.addWidget(self.weighting_params_widget)

        self.btn_parameter_explanation = QPushButton("Parameter explanation")
        self.btn_parameter_explanation.clicked.connect(
            self.show_embedding_parameter_explanation
        )
        tsne_layout.addWidget(self.btn_parameter_explanation)

        self.btn_run_method = QPushButton("Run t-SNE")
        self.btn_run_method.clicked.connect(self.run_embedding)
        tsne_layout.addWidget(self.btn_run_method)
        self.btn_save_embedding = QPushButton("Save embedding")
        self.btn_save_embedding.setEnabled(False)
        self.btn_save_embedding.clicked.connect(self.save_current_embedding)
        tsne_layout.addWidget(self.btn_save_embedding)
        self.embedding_method_combo.currentTextChanged.connect(
            self.on_embedding_method_changed
        )

        self.tsne_group.setLayout(tsne_layout)
        self.col_3_layout.addWidget(self.tsne_group, 1)

        # Marker size controls
        marker_size_layout = QHBoxLayout()
        marker_size_layout.setSpacing(3)
        self.btn_marker_decrease = QPushButton("-")
        self.btn_marker_decrease.setMaximumWidth(45)
        self.btn_marker_decrease.clicked.connect(self.decrease_marker_size)
        marker_size_layout.addWidget(self.btn_marker_decrease)
        marker_size_layout.addWidget(QLabel("Marker size"), 0, Qt.AlignmentFlag.AlignCenter)

        self.btn_marker_increase = QPushButton("+")
        self.btn_marker_increase.setMaximumWidth(45)
        self.btn_marker_increase.clicked.connect(self.increase_marker_size)
        marker_size_layout.addWidget(self.btn_marker_increase)
        controls_layout.addLayout(marker_size_layout)
        controls_layout.addLayout(view_buttons_layout)
        controls_layout.addWidget(self.zoom_group)

        self.top_right_layout.add(self.embedding_controls_widget, stretch=1)
        self.setup_clustering_controls()
        self.btn_open_clustering = QPushButton("Clustering")
        self.btn_open_clustering.clicked.connect(self.open_clustering_dialog)
        self.col_3_layout.addWidget(self.btn_open_clustering)
        self.controls_scroll.setWidget(self.controls_widget)

        # -------------------------------------------------------------------------
        # BOTTOM AREA: (1) Max-Traces row, (2) PlotWidget, (3) Reset View button
        # -------------------------------------------------------------------------
        self.trace_panel = QWidget()
        bottom_layout = QVBoxLayout(self.trace_panel)
        bottom_layout.setContentsMargins(0, 0, 0, 0)

        # (1) Horizontal layout for max-traces label/field
        max_traces_layout = QGridLayout()
        self.max_traces_label = QLabel(
            "Number of maximum plotted events\n(increasing slows selection):"
        )
        max_traces_layout.addWidget(self.max_traces_label, 0, 0)
        self.max_traces_box = QLineEdit("100")
        self.max_traces_box.setMaximumWidth(70)
        max_traces_layout.addWidget(self.max_traces_box, 0, 1)
        # Trace-speedup controls
        self.plotspeeduptext_label = QLabel("Event plot speedup:")
        max_traces_layout.addWidget(self.plotspeeduptext_label, 0, 2)
        self.plotspeedupbox = QLineEdit("10")
        self.plotspeedupbox.setMaximumWidth(70)
        max_traces_layout.addWidget(self.plotspeedupbox, 0, 3)

        # Trace type dropdown
        self.trace_type_label = QLabel("Event data:")
        max_traces_layout.addWidget(self.trace_type_label, 1, 0)
        self.trace_type_combo = QComboBox()
        self.trace_type_combo.addItem("No processed events available")
        self.trace_type_combo.currentTextChanged.connect(self.on_trace_type_changed)
        self.trace_type_combo.setMinimumContentsLength(15)
        self.trace_type_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        max_traces_layout.addWidget(self.trace_type_combo, 1, 1)

        # Length cutoff for trace plot
        self.length_cutoff_label = QLabel("Length cutoff plot:")
        max_traces_layout.addWidget(self.length_cutoff_label, 1, 2)
        # Default to 0.5 * threshold (assume threshold around 1000, so default 500)
        default_cutoff = int(getattr(self.parent.plot1, "threshold", 1500) * 0.6)
        self.length_cutoff_box = QLineEdit(str(default_cutoff))
        self.length_cutoff_box.textChanged.connect(self.on_length_cutoff_changed)
        self.length_cutoff_box.setMaximumWidth(70)
        max_traces_layout.addWidget(self.length_cutoff_box, 1, 3)

        bottom_layout.addLayout(max_traces_layout)

        # (2) Trace Plot
        self.trace_view_widget = pg.PlotWidget()
        self.trace_view_widget.setBackground("w")
        self.trace_view_widget.setAntialiasing(True)
        self.trace_view_item = self.trace_view_widget.getPlotItem()
        self.trace_view_item.setTitle("Selected Events")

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

        self.right_splitter.addWidget(self.trace_panel)
        self.right_splitter.setStretchFactor(0, 0)
        self.right_splitter.setStretchFactor(1, 1)
        self.right_splitter.setSizes([500, 350])

        # Put the right widget in the splitter
        self.splitter.addWidget(self.right_widget)
        self.left_widget.setMinimumWidth(250)
        self.right_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.splitter.setSizes([1000, 1000])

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

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_initial_split_applied", False):
            self._initial_split_applied = True
            QTimer.singleShot(0, self._set_initial_split)

    def _set_initial_split(self):
        half = max(1, (self.splitter.width() - self.splitter.handleWidth()) // 2)
        self.splitter.setSizes([half, half])

    def initial_init(self):
        """
        Loads the DataFrame, sets up the checkboxes from program_attributes/active_categories,
        initializes any default axes (like 'Event duration (us)' and 'Mean event current (nA)'),
        calls update_scatterface().
        """
        try:
            # 1) Load the DataFrame from HDF
            self.metadata_df = self.parent.load_metadata_df()

            # Exit early if no data
            if self.metadata_df is None or len(self.metadata_df) == 0:
                self.warning("No valid metadata found; cannot initialize Tab2.")
                self.initialized = False
                return

            self.refresh_trace_type_combo(initialize=True)
            selected_trace_type = self.trace_type_combo.currentText()
            if selected_trace_type == "No processed events available":
                self.warning("No 2D event arrays found in the HDF file.")
                self.initialized = False
                return
            self.traces = self.parent.load_processed_traces(
                trace_type=selected_trace_type
            )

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
                f"2D Representation of All Events (n={len(self.traces)})"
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
        self.refresh_trace_type_combo()
        selected_trace_type = self.trace_type_combo.currentText()
        if selected_trace_type == "No processed events available":
            self.warning("No 2D event arrays found in the HDF file.")
            return
        self.traces = self.parent.load_processed_traces(trace_type=selected_trace_type)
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

    def init_comboboxes(self, post_tsne=False, post_embedding=False):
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
        # Append the current unsaved embedding. post_tsne remains supported for
        # compatibility with older callers.
        if post_tsne or post_embedding:
            dimension_count = self.embedding_result.shape[1]
            lowdims.extend(
                self.current_embedding_label(dimension)
                for dimension in range(1, dimension_count + 1)
            )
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
        Arrange them in one column with readable names.
        """
        # Clear existing checkboxes
        while self.categories_scroll_layout.count():
            item = self.categories_scroll_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()

        self.checkboxes = []

        # Get categories from parent
        cat_list = self.parent.get_categories()
        if cat_list is None:
            self.warning("No categories found in HDF.")
            return

        # One category per row, with its colour indicator beside its name.
        category_grid = QGridLayout()
        category_grid.setHorizontalSpacing(10)
        category_grid.setVerticalSpacing(5)

        # Create a checkbox for each category
        for idx, [cat_id, disp_name, is_active] in enumerate(cat_list):
            # Create checkbox
            checkbox = QCheckBox(disp_name)
            checkbox.setProperty("category_name", disp_name)
            checkbox.setToolTip(disp_name)
            checkbox.setChecked(bool(is_active))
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

            # Keep every category in the same column.
            row = idx
            category_grid.addWidget(container, row, 0)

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
            base_text = checkbox.property("category_name") or checkbox.text().split(" (n=")[0]
            if len(base_text) > 20:
                base_text = base_text[:20] + "…"
            checkbox.setText(f"{base_text} (n={cat_count})")
        self.update_clustering_capacity()

    def checkbox_handler(self, cat_id, state):
        """
        Handle checkbox state changes for category visibility
        """
        # Update the category active state in HDF
        hf_path = self.parent.hdf_filepath
        with self.parent.hdf_update(protected=False), tb.open_file(hf_path, mode="r+") as f:
            catgrp = f.root.program_attributes.active_categories
            cat_subgroup = catgrp._f_get_child(f"cat_{cat_id}")
            cat_subgroup._v_attrs.active = state == Qt.CheckState.Checked.value

        # Update the scatter plot
        self.update_scatterface()
        if (
            hasattr(self, "custom_weighting_check")
            and self.custom_weighting_check.isChecked()
        ):
            self.set_weighting_parameter_defaults()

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
        elif self.current_embedding_dimension(dim) is not None:
            dimension = self.current_embedding_dimension(dim)
            self.dataset_lowdim1 = self.embedding_result[:, dimension]
            self.labeldim1 = dim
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
        elif self.current_embedding_dimension(dim) is not None:
            dimension = self.current_embedding_dimension(dim)
            self.dataset_lowdim2 = self.embedding_result[:, dimension]
            self.labeldim2 = dim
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
        0 = Navigation (pan/zoom/right-click menu)
        1 = Multi-event selection
        2 = Single-event selection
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
            self.btn_lasso.setText("Navigation")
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
            self.btn_lasso.setText("Multi-event selection")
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
            self.btn_lasso.setText("Single-event selection")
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
                    category_mask = self.metadata_df["category"].to_numpy() == cat_code
                    subset_positions = np.flatnonzero(category_mask)
                    subset_idx = self.metadata_df.index[category_mask].tolist()
                    if len(subset_idx) == 0:
                        continue

                    # Get the data points for this category
                    x = np.asarray(arrX, dtype=float)[subset_positions]
                    y = np.asarray(arrY, dtype=float)[subset_positions]

                    # Filter coordinates and their source indices together. This
                    # preserves click/selection mapping for events excluded from
                    # an embedding because their trace contained NaN values.
                    finite_points = np.isfinite(x) & np.isfinite(y)
                    x = x[finite_points]
                    y = y[finite_points]
                    subset_idx = np.asarray(subset_idx)[finite_points].tolist()
                    if len(x) == 0:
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
                self.trace_view_item.setTitle("Selected events (n=0)")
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
                self.trace_view_item.setTitle("Selected events (n=0)")
                return

            # Availability follows the selected representation, not category:
            # reassigning an event does not rebuild its processed row.
            available = np.isfinite(self.traces[valid_indices]).all(axis=1)
            display_indices = valid_indices[available]
            if len(valid_indices) == 1:
                trace_title = f"Selected event (n={len(valid_indices)}), index={valid_indices[0]}"
            else:
                trace_title = f"Selected events (n={len(valid_indices)})"
            if not available.all():
                trace_title += (
                    '<br><span style="color: red;">one or more of the selected events are not in'
                    '<br>the 2D array used here for plotting</span>'
                )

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
            # PlotItem reserves 30 px even for multi-line titles by default.
            title_height = max(30, self.trace_view_item.titleLabel.itemRect().height())
            self.trace_view_item.titleLabel.setMaximumHeight(title_height)
            self.trace_view_item.layout.setRowFixedHeight(0, title_height)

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

        active_mask = self.metadata_df["category"].isin(active_cats).to_numpy()

        # Find closest point within active categories
        x, y = pos.x(), pos.y()

        data_x = np.asarray(self.dataset_lowdim1, dtype=float)
        data_y = np.asarray(self.dataset_lowdim2, dtype=float)
        valid = active_mask & np.isfinite(data_x) & np.isfinite(data_y)
        if not np.any(valid):
            return
        rangex = np.ptp(data_x[valid]) or 1.0
        rangey = np.ptp(data_y[valid]) or 1.0
        distances = np.full(len(data_x), np.inf)
        distances[valid] = ((data_x[valid] - x) / rangex) ** 2 + (
            (data_y[valid] - y) / rangey
        ) ** 2
        position = int(np.argmin(distances))
        i = self.metadata_df.index[position]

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
            if idx not in self.metadata_df.index:
                continue
            position = self.metadata_df.index.get_loc(idx)
            # Add red circle highlight for individually selected points
            x_val = float(self.dataset_lowdim1[position])
            y_val = float(self.dataset_lowdim2[position])
            if not np.isfinite(x_val) or not np.isfinite(y_val):
                continue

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
        active_positions = np.flatnonzero(active_mask.to_numpy())
        active_ids = self.metadata_df.index.to_numpy()[active_positions]
        x_values = np.asarray(self.dataset_lowdim1)[active_positions]
        y_values = np.asarray(self.dataset_lowdim2)[active_positions]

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
        active_mask = self.metadata_df["category"].isin(active_cats).to_numpy()

        # Set X limits
        if custom_xlim is None:
            try:
                x_values = np.asarray(self.dataset_lowdim1, dtype=float)[active_mask]
                x_values = x_values[np.isfinite(x_values)]
                if x_values.size == 0:
                    raise ValueError("No finite active x values")
                minx = np.min(x_values)
                maxx = np.max(x_values)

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
                y_values = np.asarray(self.dataset_lowdim2, dtype=float)[active_mask]
                y_values = y_values[np.isfinite(y_values)]
                if y_values.size == 0:
                    raise ValueError("No finite active y values")
                miny = np.min(y_values)
                maxy = np.max(y_values)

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

        # R clears the selection; Escape retains its visual-only clearing action.
        if key in (Qt.Key.Key_R, Qt.Key.Key_Escape):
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

            if key == Qt.Key.Key_R:
                self.parent.selected.clear()
                # Cancel an unfinished lasso so releasing it cannot reselect events.
                self.lasso.is_selecting = False
                self.lasso.points = []
                if self.lasso.region_item is not None:
                    self.scatter_plot_item.removeItem(self.lasso.region_item)
                    self.lasso.region_item = None
                self.update_trace()

        # Cycle through navigation/multi-event/single-event modes with F.
        elif key == Qt.Key.Key_F:
            self.toggle_interaction_mode()

        # Keep 't' key for backward compatibility (cycles through modes)
        elif key == Qt.Key.Key_T:
            self.toggle_interaction_mode()

        # Zoom and pan controls
        elif key == Qt.Key.Key_V:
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
        elif key == Qt.Key.Key_I:
            if hasattr(self.parent, "selected"):
                print("Selected indices:", self.parent.selected)
        elif key == Qt.Key.Key_N:
            print("Number of selected:", len(self.parent.selected))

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

    def setup_clustering_controls(self):
        """Keep clustering options in a reusable dialog outside the main layout."""
        self.clustering_dialog = QDialog(self)
        self.clustering_dialog.setWindowTitle("Clustering")
        self.clustering_dialog.setMinimumWidth(420)
        dialog_layout = QVBoxLayout(self.clustering_dialog)
        self.clustering_group = QGroupBox("Clustering")
        dialog_layout.addWidget(self.clustering_group)
        layout = QVBoxLayout(self.clustering_group)
        self.clustering_method_combo = QComboBox()
        self.clustering_method_combo.addItems(["DBSCAN", "HDBSCAN", "KMeans"])
        self.clustering_method_combo.setCurrentText("HDBSCAN")
        layout.addWidget(self.clustering_method_combo)
        count_row = QHBoxLayout()
        self.clustering_count_label = QLabel("Number of categories\n(max 9):")
        self.clustering_count_label.setWordWrap(True)
        count_row.addWidget(self.clustering_count_label)
        self.clustering_count_box = QSpinBox()
        self.clustering_count_box.setRange(1, 9)
        self.clustering_count_box.setValue(3)
        count_row.addWidget(self.clustering_count_box)
        layout.addLayout(count_row)
        parameters = QGridLayout()
        self.clustering_parameter_labels = []
        self.clustering_parameter_boxes = []
        for row in range(3):
            label, box = QLabel(), QLineEdit()
            box.setMaximumWidth(85)
            parameters.addWidget(label, row, 0)
            parameters.addWidget(box, row, 1)
            self.clustering_parameter_labels.append(label)
            self.clustering_parameter_boxes.append(box)
        layout.addLayout(parameters)
        self.clustering_selected_only_check = QCheckBox("only selected categories")
        self.clustering_selected_only_check.setChecked(True)
        self.clustering_selected_only_check.toggled.connect(self.update_clustering_capacity)
        layout.addWidget(self.clustering_selected_only_check)
        self.clustering_reuse_empty_check = QCheckBox("use && delete empty categories")
        self.clustering_reuse_empty_check.setChecked(True)
        self.clustering_reuse_empty_check.setToolTip(
            "Reuse empty numbered categories (1–9) and delete unused ones after clustering. "
            "Uncheck to preserve empty category definitions."
        )
        self.clustering_reuse_empty_check.toggled.connect(self.update_clustering_capacity)
        layout.addWidget(self.clustering_reuse_empty_check)
        self.clustering_normalize_check = QCheckBox("Normalize axes")
        self.clustering_normalize_check.setChecked(False)
        self.clustering_normalize_check.setToolTip(
            "Scale X and Y independently to 0–1 using the included events. "
            "Only the clustering input changes; displayed and stored coordinates stay unchanged. "
            "Constant axes become zero. Manual centres then use normalized coordinates."
        )
        layout.addWidget(self.clustering_normalize_check)
        self.clustering_count_box.setToolTip(
            "DBSCAN/HDBSCAN: maximum categories, including trash. "
            "KMeans: requested number of clusters."
        )
        self.clustering_selected_only_check.setToolTip(
            "Use events in the checked category boxes and fill currently empty "
            "category numbers 1–9. Uncheck to reassign all finite plotted events using 0–9."
        )
        self.btn_clustering_explanation = QPushButton("Parameter explanation")
        self.btn_clustering_explanation.clicked.connect(self.show_clustering_parameter_explanation)
        layout.addWidget(self.btn_clustering_explanation)
        self.btn_run_clustering = QPushButton()
        self.btn_run_clustering.clicked.connect(self.run_clustering)
        layout.addWidget(self.btn_run_clustering)
        self.btn_delete_empty_categories = QPushButton("Delete empty categories")
        self.btn_delete_empty_categories.clicked.connect(self.delete_empty_categories)
        layout.addWidget(self.btn_delete_empty_categories)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.clustering_dialog.close)
        dialog_layout.addWidget(close_button)
        self.clustering_method_combo.currentTextChanged.connect(self.on_clustering_method_changed)
        self.on_clustering_method_changed(self.clustering_method_combo.currentText())

    def open_clustering_dialog(self):
        self.update_clustering_capacity()
        self.clustering_dialog.show()
        self.clustering_dialog.raise_()
        self.clustering_dialog.activateWindow()

    def delete_empty_categories(self):
        if self.clustering_is_running() or self.embedding_is_running():
            self.warning("Wait for clustering or dimensionality reduction to finish.")
            return
        try:
            self.parent.delete_empty_categories(self.metadata_df)
            self.init_checkboxes()
        except Exception as exc:
            self.warning(f"Could not delete empty categories: {exc}")

    def clustering_slots(self):
        """Empty numbered categories can be reused without moving other events."""
        if not self.clustering_selected_only_check.isChecked():
            return list(range(10))
        metadata = getattr(self, "metadata_df", None)
        occupied = set(metadata["category"].dropna()) if metadata is not None else set()
        if not self.clustering_reuse_empty_check.isChecked() and self.parent.hdf_filepath:
            occupied.update(number for number, *_ in (self.parent.get_categories() or []))
        return [number for number in range(1, 10) if number not in occupied]

    def update_clustering_capacity(self, *_args):
        if not hasattr(self, "clustering_count_box"):
            return
        maximum = len(self.clustering_slots())
        self.clustering_count_label.setText(f"Number of categories\n(max {maximum}):")
        self.clustering_count_box.setRange(1 if maximum else 0, maximum)
        self.clustering_count_box.setEnabled(maximum > 0)
        self.btn_run_clustering.setEnabled(
            maximum > 0 and not self.clustering_is_running() and not self.embedding_is_running()
        )

    def on_clustering_method_changed(self, method):
        parameters = {
            "DBSCAN": [("eps:", "0.5"), ("min_samples:", "5"), ("metric:", "euclidean")],
            "HDBSCAN": [("min_cluster_size:", "5"), ("min_samples:", "None"), ("Selection method:", "eom")],
            "KMeans": [("init:", "k-means++"), ("n_init:", "10"), ("max_iter:", "300")],
        }
        for label, box, (text, default) in zip(
            self.clustering_parameter_labels, self.clustering_parameter_boxes, parameters[method]
        ):
            label.setText(text)
            box.setText(default)
        self.btn_run_clustering.setText(f"Run {method}")
        self.update_clustering_capacity()

    def show_clustering_parameter_explanation(self):
        method = self.clustering_method_combo.currentText()
        explanations = {
            "DBSCAN": (
                "eps\nNeighbourhood radius in the current X/Y coordinate units. "
                "This is the main control: increasing it connects more points. Must be above zero.\n\n"
                "min_samples\nMinimum neighbourhood population, including the point itself. "
                "Larger values require denser groups and usually leave more noise. Positive integer.\n\n"
                "metric\nDistance measure, usually euclidean. Alternatives include manhattan "
                "and chebyshev. Precomputed distances are unavailable for plotted coordinates."
            ),
            "HDBSCAN": (
                "min_cluster_size\nSmallest group considered a cluster. Smaller groups become "
                "noise. Integer of at least 2.\n\n"
                "min_samples\nControls density conservatism. Larger values usually classify "
                "more points as noise. Positive integer, or None to use min_cluster_size.\n\n"
                "cluster_selection_method\neom favours persistent groups; leaf extracts "
                "finer groups from the hierarchy."
            ),
            "KMeans": (
                "init\nk-means++ spreads initial centres across the data; random selects "
                "starting events randomly. Manual centres can be entered as [[x, y], ...], "
                "one centre per requested category, with n_init set to 1 or auto.\n\n"
                "n_init\nNumber of restarts; the best fit is kept. More restarts improve "
                "stability. Positive integer or auto. Default 10.\n\n"
                "max_iter\nMaximum iterations per restart. Positive integer. Default 300."
            ),
        }
        common = (
            "\n\nClustering uses the two currently selected plot axes. Normalize axes "
            "scales each axis independently to 0–1 using only included events; constant "
            "axes become zero. This affects only the clustering input; displayed and stored "
            "coordinates stay unchanged. Manual centres must then use normalized coordinates. "
            "Events without finite X/Y coordinates keep their assignments.\n\n"
            "Only selected categories uses the checked category boxes and currently empty "
            "numbers 1–9. Otherwise, all finite events are reassigned using numbers 0–9.\n\n"
            "For DBSCAN/HDBSCAN, the category cap includes trash. The last available number "
            "is reserved for noise and excess clusters; the largest clusters are kept. "
            "KMeans uses the requested number of clusters.\n\n"
            "Use & delete empty categories reuses empty numbers 1–9 and removes unused "
            "numbered categories after clustering. The separate cleanup button removes "
            "empty numbered categories immediately. Built-in entries are preserved."
        )
        QMessageBox.information(self, f"{method} parameter explanation", explanations[method] + common)

    def build_clustering_estimator(self, method, category_count, event_count):
        first, second, third = [box.text().strip() for box in self.clustering_parameter_boxes]
        if method == "DBSCAN":
            eps, min_samples = float(first), int(second)
            if not np.isfinite(eps) or eps <= 0 or min_samples < 1:
                raise ValueError("eps must be finite and positive; min_samples must be a positive integer.")
            if not third or third == "precomputed":
                raise ValueError("Choose a distance metric for X/Y coordinates, such as euclidean.")
            return DBSCAN(eps=eps, min_samples=min_samples, metric=third)
        if method == "HDBSCAN":
            min_cluster_size = int(first)
            min_samples = None if second.lower() == "none" else int(second)
            if min_cluster_size < 2 or (min_samples is not None and min_samples < 1):
                raise ValueError("min_cluster_size must be at least 2; min_samples must be positive or None.")
            if min_samples is not None and min_samples > event_count:
                raise ValueError("min_samples cannot exceed the number of included events.")
            if third not in ("eom", "leaf"):
                raise ValueError("cluster_selection_method must be eom or leaf.")
            return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                           cluster_selection_method=third)
        if method == "KMeans":
            if category_count > event_count:
                raise ValueError("The number of clusters cannot exceed the number of included events.")
            n_init = "auto" if second.lower() == "auto" else int(second)
            max_iter = int(third)
            if (n_init != "auto" and n_init < 1) or max_iter < 1:
                raise ValueError("n_init must be positive or auto; max_iter must be positive.")
            init = first
            if first not in ("k-means++", "random"):
                try:
                    init = np.asarray(json.loads(first), dtype=float)
                except (ValueError, TypeError) as exc:
                    raise ValueError("init must be k-means++, random, or a list of [x, y] centres.") from exc
                if init.shape != (category_count, 2) or not np.isfinite(init).all():
                    raise ValueError("Provide one finite [x, y] centre per requested category.")
                if n_init not in (1, "auto"):
                    raise ValueError("Use n_init = 1 or auto with manual centres.")
            return KMeans(n_clusters=category_count, init=init, n_init=n_init,
                          max_iter=max_iter, random_state=0)
        raise ValueError(f"Unknown clustering method: {method}")

    def run_clustering(self):
        """Cluster the current two displayed axes and only the requested events."""
        if self.clustering_is_running() or self.embedding_is_running():
            self.warning("Wait for the current clustering or dimensionality reduction to finish.")
            return
        method = self.clustering_method_combo.currentText()
        try:
            coordinates = np.column_stack((self.dataset_lowdim1, self.dataset_lowdim2)).astype(float)
            if coordinates.shape != (len(self.metadata_df), 2):
                raise ValueError("The displayed coordinates and event metadata must have matching rows.")
            selected_only = self.clustering_selected_only_check.isChecked()
            selected_categories = [number for number, box in self.checkboxes if box.isChecked()]
            scope = (self.metadata_df["category"].isin(selected_categories).to_numpy()
                     if selected_only else np.ones(len(coordinates), dtype=bool))
            traces = np.asarray(self.traces)
            if traces.ndim != 2 or len(traces) != len(coordinates):
                raise ValueError("The selected 2D trace array and event metadata must have matching rows.")
            included = scope & np.isfinite(coordinates).all(axis=1) & np.isfinite(traces).all(axis=1)
            if not included.any():
                raise ValueError("No included events have finite coordinates and usable processed traces.")
            slots = self.clustering_slots()
            count = self.clustering_count_box.value()
            if not 1 <= count <= len(slots):
                raise ValueError("No free categories are available, or the requested limit is too large.")
            estimator = self.build_clustering_estimator(method, count, int(included.sum()))
        except (AttributeError, TypeError, ValueError) as exc:
            self.warning(f"Invalid {method} settings: {exc}")
            return
        if not selected_only:
            existing = {number for number, *_ in self.parent.get_categories()}
            occupied = set(self.metadata_df["category"].dropna())
            if (existing | occupied) & set(range(1, 10)):
                reply = QMessageBox.question(
                    self, "Override previous assignments?",
                    "Categories 1–9 already exist. Clustering all events will override "
                    "their previous assignments and reuse category numbers 0–9.\n\nContinue?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    return
        excluded = int((scope & ~included).sum())
        message = f"Running {method} on the current 2D representation..."
        if excluded:
            message += f"\nKeeping assignments for {excluded} event(s) without finite coordinates or usable processed traces."
        self.clustering_progress = QProgressDialog(message, "Cancel", 0, 0, self)
        self.clustering_progress.setWindowTitle(f"Running {method}...")
        self.clustering_progress.setWindowModality(Qt.WindowModality.WindowModal)
        self.clustering_progress.setAutoClose(False)
        self.clustering_progress.setAutoReset(False)
        self.pending_clustering = {
            "method": method, "included": included.copy(), "slots": slots, "count": count,
            "index": self.metadata_df.index.copy(), "categories": self.metadata_df["category"].copy(),
            "coordinates": coordinates.copy(), "axes": (self.labeldim1, self.labeldim2),
            "path": self.parent.hdf_filepath,
            "delete_empty": self.clustering_reuse_empty_check.isChecked(),
        }
        self.clustering_thread = QThread(self)
        self.clustering_thread.setStackSize(WORKER_STACK_BYTES)
        clustering_input = coordinates[included].copy()
        if self.clustering_normalize_check.isChecked():
            clustering_input = normalize_clustering_coordinates(clustering_input)
        self.clustering_worker = ClusteringWorker(estimator, clustering_input)
        self.clustering_worker.moveToThread(self.clustering_thread)
        self.clustering_thread.started.connect(self.clustering_worker.run)
        self.clustering_worker.finished.connect(self.clustering_finished)
        self.clustering_worker.failed.connect(self.clustering_failed)
        self.clustering_progress.canceled.connect(self.cancel_clustering)
        self.clustering_thread.finished.connect(self.clustering_worker.deleteLater)
        self.clustering_thread.finished.connect(self.clustering_thread_stopped)
        self.btn_run_clustering.setEnabled(False)
        self.btn_run_method.setEnabled(False)
        self.clustering_progress.show()
        self.clustering_thread.start()

    def clustering_is_running(self):
        thread = getattr(self, "clustering_thread", None)
        if thread is None:
            return False
        try:
            return thread.isRunning()
        except RuntimeError:
            self.clustering_thread = None
            self.clustering_worker = None
            return False

    def cancel_clustering(self):
        worker = getattr(self, "clustering_worker", None)
        if worker is not None:
            worker.cancelled = True
        progress = getattr(self, "clustering_progress", None)
        if progress is not None:
            progress.close()

    @pyqtSlot(object)
    def clustering_finished(self, labels):
        try:
            if labels is not None and not self.clustering_worker.cancelled:
                self.apply_clustering_result(labels)
        except Exception as exc:
            self.warning(f"Clustering failed: {exc}")
        finally:
            self.finish_clustering_thread()

    @pyqtSlot(str)
    def clustering_failed(self, message):
        try:
            if not self.clustering_worker.cancelled:
                self.warning(f"Clustering failed: {message}")
        finally:
            self.finish_clustering_thread()

    def finish_clustering_thread(self):
        self.clustering_progress.close()
        thread = getattr(self, "clustering_thread", None)
        if thread is not None:
            thread.quit()

    @pyqtSlot()
    def clustering_thread_stopped(self):
        thread = self.clustering_thread
        self.clustering_thread = None
        self.clustering_worker = None
        self.pending_clustering = None
        self.btn_run_method.setEnabled(not self.embedding_is_running())
        self.update_clustering_capacity()
        if thread is not None:
            thread.deleteLater()

    def apply_clustering_result(self, labels):
        """Commit only if the source events and displayed coordinates still match."""
        pending = self.pending_clustering
        coordinates = np.column_stack((self.dataset_lowdim1, self.dataset_lowdim2)).astype(float)
        if (self.parent.hdf_filepath != pending["path"] or
                not self.metadata_df.index.equals(pending["index"]) or
                not self.metadata_df["category"].equals(pending["categories"]) or
                (self.labeldim1, self.labeldim2) != pending["axes"] or
                not np.array_equal(coordinates, pending["coordinates"], equal_nan=True)):
            raise ValueError("The events or representation changed while clustering. Run it again.")
        labels = np.asarray(labels)
        if labels.shape != (int(pending["included"].sum()),):
            raise ValueError("Clustering returned the wrong number of event labels.")
        assigned, names = clustering_category_plan(
            labels, pending["method"], pending["slots"], pending["count"]
        )
        # Use the existing category groups and attributes; no clustering schema is added.
        with self.parent.hdf_update(protected=False), tb.open_file(pending["path"], mode="r+") as hdf:
            root = hdf.root.program_attributes.active_categories
            previous = {}
            try:
                for number, name in names.items():
                    key = f"cat_{number}"
                    if key in root:
                        node = root._f_get_child(key)
                        previous[number] = (node._v_attrs.display_name, node._v_attrs.active)
                    else:
                        previous[number] = None
                        node = hdf.create_group(root, key, f"Category {number}")
                    node._v_attrs.display_name = f"{number}: {name}"
                    node._v_attrs.active = True
            except Exception:
                for number, attributes in previous.items():
                    key = f"cat_{number}"
                    if attributes is None:
                        if key in root:
                            hdf.remove_node(root, key)
                    else:
                        node = root._f_get_child(key)
                        node._v_attrs.display_name, node._v_attrs.active = attributes
                raise
        updated = self.metadata_df.copy(deep=True)
        updated.loc[pending["included"], "category"] = assigned
        try:
            if pending["delete_empty"]:
                self.parent.delete_empty_categories(updated)
        except Exception:
            with tb.open_file(pending["path"], mode="r+") as hdf:
                root = hdf.root.program_attributes.active_categories
                for number, attributes in previous.items():
                    if attributes is None:
                        hdf.remove_node(root, f"cat_{number}")
                    else:
                        node = root._f_get_child(f"cat_{number}")
                        node._v_attrs.display_name, node._v_attrs.active = attributes
            raise
        self.metadata_df = updated
        self.init_checkboxes()
        self.update_scatterface()
        self.update_trace()

    def on_embedding_method_changed(self, method):
        """Show the relevant parameters and defaults for the chosen method."""
        parameters = {
            "t-SNE": [
                ("Learning rate:", "10"),
                ("Early exaggeration:", "10"),
                ("Perplexity:", "30"),
            ],
            "PHATE": [
                ("Neighbours:", "20"),
                ("Decay:", "10"),
                ("Diffusion time:", "auto"),
            ],
            "UMAP": [
                ("Neighbours:", "15"),
                ("Minimum distance:", "0.1"),
                ("Metric:", "euclidean"),
            ],
            "Isomap": [
                ("Neighbours:", "5"),
                ("Metric:", "minkowski"),
                ("Eigen solver:", "auto"),
            ],
        }
        show_parameters = method != "PCA"
        for label, box in zip(
            self.embedding_parameter_labels, self.embedding_parameter_boxes
        ):
            label.setVisible(show_parameters)
            box.setVisible(show_parameters)
        if show_parameters:
            for label, box, (text, default) in zip(
                self.embedding_parameter_labels,
                self.embedding_parameter_boxes,
                parameters[method],
            ):
                label.setText(text)
                box.setText(default)
        self.btn_run_method.setText(f"Run {method}")

    def show_embedding_parameter_explanation(self):
        """Explain how the selected method's parameters affect embedding shape."""
        method = self.embedding_method_combo.currentText()
        explanations = {
            "UMAP": (
                "Neighbours\n"
                "Controls the balance between local detail and broader structure. "
                "Try 5-50; it must be at least 2 and lower than the number of included events.\n\n"
                "Minimum distance\n"
                "Controls how tightly points pack together. Lower values form tighter "
                "groups; higher values spread them out. Range: 0-1; default: 0.1.\n\n"
                "Metric\n"
                "Chooses how distances between input traces are measured. "
                "Common choices: euclidean, manhattan, cosine and correlation.\n\n"
                "The random seed is fixed at 42 for repeatable results. "
                "Gaps and cluster sizes in this map are not physical measurements."
            ),
            "t-SNE": (
                "Learning rate\n"
                "Controls how far points move on each step. Too low can make a tight "
                "ball; too high can spread points into a loose, noisy shape.\n"
                "Sensible range: 10-1000. Try 10, 50, 100 or 200.\n\n"
                "Early exaggeration\n"
                "Pushes groups apart strongly at the beginning. Increasing it can "
                "create wider gaps between clusters, but does not necessarily make those gaps meaningful.\n"
                "Sensible range: 4-20. The value must be at least 1.\n\n"
                "Perplexity\n"
                "Sets roughly how many nearby points each point pays attention to. "
                "Low values lead to small local groups; high values produce broader, smoother shapes.\n"
                "Sensible range: 5-50. It must be lower than the number of included events."
            ),
            "PHATE": (
                "Neighbours\n"
                "Sets the size of each point's local neighbourhood. Lower values show "
                "fine branches; higher values make branches and groups smoother.\n"
                "Sensible range: 2-30. Common choices are 5, 10 and 15.\n\n"
                "Decay\n"
                "Controls how quickly distant neighbours lose influence. Higher values "
                "focus more strongly on close points and can make local branches clearer.\n"
                "Sensible range: 10-100. Common choices are 20, 40 and 80.\n\n"
                "Diffusion time\n"
                "Controls how far information flows through the data. Short times show "
                "local detail; longer times (>10) create a smoother, simpler overall shape.\n"
                "Options: auto or a positive whole number. Usually use auto; try 5-50 manually."
            ),
            "Isomap": (
                "Neighbours\n"
                "Sets how many nearby points are connected. Low values can reveal a "
                "curved shape but may split it; high values make the result smoother and flatter.\n"
                "Sensible range: 5-30. It must be lower than the number of included events.\n\n"
                "Metric\n"
                "Chooses how the distance between traces is measured. Changing it "
                "changes which points are connected and can reshape the map.\n"
                "Common options: minkowski, euclidean, manhattan, cosine and chebyshev.\n\n"
                "Eigen solver\n"
                "Chooses the calculation used to make the final coordinates. It "
                "usually changes speed more than shape.\n"
                "Options: auto, arpack or dense. Usually use auto.\n\n"
                "Isomap preserves distances along the neighbour graph; its coordinates "
                "are not interchangeable with PHATE coordinates. Large datasets can "
                "require substantial memory."
            ),
            "PCA": (
                "PCA has no extra algorithm settings in this simplified version.\n"
                "It finds the directions containing the most variation in the traces. "
                "The number of dimensions controls how many of those directions are kept."
            ),
        }
        custom_weight_explanation = (
            "Custom weighting\n"
            "This allows you to emphasize a specific region of the traces."
            "Differences in those regions will be represented more strongly in the embedding."
            "For example, for distinguish between small folds and unfolded events,"
            "It makes sense to emphasize the first 10% of the trace, where the differences are most pronounced.\n\n"
            "The weighting region is defined by a start point, width, and factor."
            "The start point is the beginning of the region to emphasize, (using the raw trace, so padding needs to be taken into consideration)"
            "the width is how long that region is. The default values are the median start and duration of the events to be transformed."
            "The factor determines the strength of the emphasis. (1 - no emphasis, 2 - double emphasis etc.)\n"
            "Sensible values: start from 0 to the last trace point; width from 1 to "
            "the remaining trace length; factor commonly from 1 to 10."
        )
        QMessageBox.information(
            self,
            f"{method} parameter explanation",
            explanations[method] + "\n\n" + custom_weight_explanation,
        )

    def on_custom_weighting_changed(self, checked):
        """Expand or collapse the additional weighting controls."""
        self.weighting_params_widget.setVisible(checked)
        if checked:
            self.set_weighting_parameter_defaults()

    def weighting_metadata(self):
        """Use one checked category for defaults, otherwise use all events."""
        checked_categories = [
            cat_id for cat_id, checkbox in self.checkboxes if checkbox.isChecked()
        ]
        if len(checked_categories) == 1:
            return self.metadata_df[
                self.metadata_df["category"] == checked_categories[0]
            ]
        return self.metadata_df

    def set_weighting_parameter_defaults(self):
        """Calculate category-aware defaults for the custom weighting region."""
        metadata = self.weighting_metadata()
        if "start" in metadata:
            starts = pd.to_numeric(metadata["start"], errors="coerce")
        else:
            starts = pd.Series(dtype=float)
        start = starts.median()
        if {"start", "stop"}.issubset(metadata.columns):
            durations = pd.to_numeric(
                metadata["stop"], errors="coerce"
            ) - pd.to_numeric(metadata["start"], errors="coerce")
        elif "Event duration (us)" in metadata:
            durations = pd.to_numeric(
                metadata["Event duration (us)"], errors="coerce"
            ) / misc.us_per_sample(self.parent.sample_rate_khz)
        else:
            durations = pd.Series(dtype=float)
        duration = durations.median()

        region_start = 0 if pd.isna(start) else max(0, int(round(start)))
        region_width = 1 if pd.isna(duration) else max(1, int(round(0.15 * duration)))
        self.weighting_start_box.setText(str(region_start))
        self.weighting_width_box.setText(str(region_width))
        self.weighting_factor_box.setText("7")

    def current_embedding_label(self, dimension):
        method = getattr(self, "current_embedding_method", "t-SNE")
        return f"current {method} dim{dimension}"

    def current_embedding_dimension(self, label):
        """Return a zero-based temporary embedding dimension for an axis label."""
        if not hasattr(self, "embedding_result"):
            return None
        for dimension in range(1, self.embedding_result.shape[1] + 1):
            if label == self.current_embedding_label(dimension):
                return dimension - 1
        return None

    def create_embedding_estimator(self, method, sample_count, dimension_count):
        """Build an estimator using the values currently shown in the panel."""
        first, second, third = [
            box.text().strip() for box in self.embedding_parameter_boxes
        ]

        if method == "t-SNE":
            learning_rate = float(first)
            early_exaggeration = float(second)
            perplexity = float(third)
            if perplexity >= sample_count:
                perplexity = max(1.0, sample_count - 1.0)
            return TSNE(
                n_components=dimension_count,
                learning_rate=learning_rate,
                early_exaggeration=early_exaggeration,
                perplexity=perplexity,
                init="random",
                method="exact" if dimension_count > 3 else "barnes_hut",
                verbose=0,
            )
        elif method == "UMAP":
            neighbours = int(first)
            if not 2 <= neighbours < sample_count:
                raise ValueError(
                    f"Neighbours must be between 2 and {sample_count - 1}."
                )
            min_dist = float(second)
            if not 0 <= min_dist <= 1:
                raise ValueError("Minimum distance must be between 0 and 1.")
            if not third:
                raise ValueError("Choose a distance metric, such as euclidean.")
            try:
                from umap import UMAP
            except ImportError as exc:
                raise ImportError(
                    "UMAP is unavailable. Install dependencies from program/requirements.txt."
                ) from exc
            return UMAP(
                n_components=dimension_count,
                n_neighbors=neighbours,
                min_dist=min_dist,
                metric=third,
                random_state=42,
                n_jobs=1,
                init="random" if sample_count <= dimension_count + 1 else "spectral",
            )
        elif method == "Isomap":
            neighbours = int(first)
            if not 1 <= neighbours < sample_count:
                raise ValueError(
                    f"Neighbours must be between 1 and {sample_count - 1}."
                )
            if third not in {"auto", "arpack", "dense"}:
                raise ValueError("Eigen solver must be auto, arpack or dense.")
            return Isomap(
                n_components=dimension_count,
                n_neighbors=neighbours,
                metric=second,
                eigen_solver=third,
            )
        elif method == "PHATE":
            neighbours = int(first)
            if not 2 <= neighbours < sample_count:
                raise ValueError(
                    f"Neighbours must be between 2 and {sample_count - 1}."
                )
            try:
                import phate
            except ImportError as exc:
                self.warning(
                    "PHATE is unavailable. Install dependencies from requirements.txt."
                )
                raise ImportError(
                    "PHATE is unavailable. Install dependencies from requirements.txt."
                ) from exc
            diffusion_time = "auto" if third.lower() == "auto" else int(third)
            return phate.PHATE(
                n_components=dimension_count,
                knn=neighbours,
                decay=int(second),
                t=diffusion_time,
            )
        elif method == "PCA":
            return PCA(n_components=dimension_count)
        else:
            raise ValueError(f"Unknown dimensionality-reduction method: {method}")

    def selected_embedding_mask(self):
        """Return the trace mask shared by all dimensionality-reduction methods."""
        if not self.selected_only_check.isChecked():
            return np.ones(len(self.traces), dtype=bool)
        selected_categories = [
            cat_id for cat_id, checkbox in self.checkboxes if checkbox.isChecked()
        ]
        return self.metadata_df["category"].isin(selected_categories).to_numpy()

    def apply_custom_weighting(self, data):
        """Apply a diagonal feature-weighting matrix to a copy of the trace data."""
        if not self.custom_weighting_check.isChecked():
            return data

        try:
            region_start = int(self.weighting_start_box.text())
            region_width = int(self.weighting_width_box.text())
            weighting_factor = float(self.weighting_factor_box.text())
        except ValueError as exc:
            raise ValueError(
                "Weighting start/width must be integers and factor must be numeric."
            ) from exc
        if region_start < 0 or region_width < 1 or weighting_factor <= 0:
            raise ValueError(
                "Weighting start must be non-negative, width positive, and factor above zero."
            )
        if region_start >= data.shape[1]:
            raise ValueError(
                f"Weighting region starts beyond the trace length ({data.shape[1]} points)."
            )

        region_stop = min(data.shape[1], region_start + region_width)
        weighted_data = np.array(data, dtype=float, copy=True)
        weighted_data[:, region_start:region_stop] *= weighting_factor
        return weighted_data

    def run_embedding(self):
        """Run the dimensionality-reduction method selected in the dropdown."""
        if self.clustering_is_running():
            self.warning("Wait for clustering to finish.")
            return
        if self.embedding_is_running():
            self.warning("An embedding is already running.")
            return
        if hasattr(self, "embedding_result"):
            if self.prompt_keep_embedding() is False:
                return

        method = self.embedding_method_combo.currentText()
        try:
            dimension_count = int(self.embedding_dimensions_box.text())
        except ValueError:
            self.warning("Number of dimensions must be a positive integer.")
            return
        if dimension_count < 1:
            self.warning("Number of dimensions must be at least 1.")
            return

        data = np.asarray(self.traces)
        if data.ndim != 2:
            self.warning(f"Expected a 2D trace matrix, received shape {data.shape}.")
            return

        category_mask = self.selected_embedding_mask()
        if len(category_mask) != len(data):
            common_row_count = min(len(data), len(category_mask))
            reply = QMessageBox.warning(
                self,
                "Event/metadata mismatch",
                "The event and metadata row counts do not match "
                f"({len(data)} events, {len(category_mask)} metadata rows).\n\n"
                f"Continue using the first {common_row_count} matching rows? "
                "The longer input will be truncated for this embedding only.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
            data = data[:common_row_count]
            category_mask = category_mask[:common_row_count]
        finite_mask = np.isfinite(data).all(axis=1)
        included = category_mask & finite_mask
        excluded_nonfinite = int((category_mask & ~finite_mask).sum())
        sample_count = int(included.sum())
        if sample_count < 2:
            self.warning(
                f"{method} needs at least two finite selected events; "
                f"{excluded_nonfinite} event(s) contained NaN or infinite values."
            )
            return
        if dimension_count >= sample_count:
            self.warning(
                f"Number of dimensions must be below the {sample_count} finite events."
            )
            return
        if method == "PCA" and dimension_count > data.shape[1]:
            self.warning(
                f"PCA dimensions cannot exceed the {data.shape[1]} trace points."
            )
            return

        try:
            estimator = self.create_embedding_estimator(
                method, sample_count, dimension_count
            )
            embedding_input = self.apply_custom_weighting(data[included])
        except (ImportError, TypeError, ValueError) as exc:
            self.warning(f"Invalid {method} parameters: {exc}")
            return

        if excluded_nonfinite:
            self.warning(
                f"{excluded_nonfinite} selected event(s) contain NaN or infinite values "
                "in the selected 2D trace array and will be ignored. "
                f"{method} will continue with the remaining {sample_count} events."
            )

        exclusion_message = (
            f"\nExcluded {excluded_nonfinite} event(s) containing NaN/inf."
            if excluded_nonfinite
            else ""
        )
        self.progress_dialog = QProgressDialog(
            f"Running {method}...{exclusion_message}",
            "Cancel",
            0,
            0,
            self,
        )
        self.progress_dialog.setWindowTitle(f"Running {method}...")
        self.progress_dialog.setMinimumWidth(300)
        self.progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self.progress_dialog.setAutoClose(False)
        self.progress_dialog.setAutoReset(False)

        self.embedding_thread = QThread(self)
        self.embedding_thread.setStackSize(WORKER_STACK_BYTES)
        self.embedding_worker = EmbeddingWorker(estimator, embedding_input)
        self.embedding_worker.moveToThread(self.embedding_thread)
        self.pending_embedding = (
            method,
            included.copy(),
            dimension_count,
            len(self.metadata_df),
        )
        self.embedding_thread.started.connect(self.embedding_worker.run)
        self.embedding_worker.finished.connect(self.embedding_finished)
        self.embedding_worker.failed.connect(self.embedding_failed)
        self.progress_dialog.canceled.connect(self.cancel_embedding)
        self.embedding_thread.finished.connect(self.embedding_worker.deleteLater)
        self.embedding_thread.finished.connect(self.embedding_thread_stopped)
        self.btn_run_method.setEnabled(False)
        self.btn_save_embedding.setEnabled(False)
        self.progress_dialog.show()
        self.embedding_thread.start()
        self.update_clustering_capacity()

    def cancel_embedding(self):
        """Mark a running embedding as cancelled without blocking the GUI."""
        worker = getattr(self, "embedding_worker", None)
        if worker is not None:
            try:
                worker.cancelled = True
            except RuntimeError:
                pass
        if hasattr(self, "progress_dialog"):
            self.progress_dialog.close()

    @pyqtSlot(object)
    def embedding_finished(self, result):
        method, included, dimension_count, output_row_count = self.pending_embedding
        if result is not None:
            try:
                self.compute_embedding(
                    result,
                    method,
                    included,
                    dimension_count,
                    output_row_count,
                )
            except Exception as exc:
                self.warning(f"{method} failed: {exc}")
        self.finish_embedding_thread()

    @pyqtSlot(str)
    def embedding_failed(self, message):
        method = self.pending_embedding[0]
        self.warning(f"{method} failed: {message}")
        self.finish_embedding_thread()

    def finish_embedding_thread(self):
        if hasattr(self, "progress_dialog"):
            self.progress_dialog.close()
        thread = getattr(self, "embedding_thread", None)
        if thread is not None:
            try:
                thread.quit()
            except RuntimeError:
                self.embedding_thread = None

    @pyqtSlot()
    def embedding_thread_stopped(self):
        self.btn_run_method.setEnabled(True)
        self.btn_save_embedding.setEnabled(hasattr(self, "embedding_result"))
        thread = getattr(self, "embedding_thread", None)
        self.embedding_thread = None
        self.embedding_worker = None
        self.pending_embedding = None
        self.update_clustering_capacity()
        if thread is not None:
            thread.deleteLater()

    def embedding_is_running(self):
        """Safely query a QThread whose Qt object may already be deleted."""
        thread = getattr(self, "embedding_thread", None)
        if thread is None:
            return False
        try:
            return thread.isRunning()
        except RuntimeError:
            self.embedding_thread = None
            self.embedding_worker = None
            return False

    def compute_embedding(
        self, result, method, included, dimension_count, output_row_count=None
    ):
        """Display an embedding while preserving excluded rows as NaN."""
        result = np.asarray(result)
        if result.shape != (int(included.sum()), dimension_count):
            raise ValueError(
                f"Expected result shape {(int(included.sum()), dimension_count)}, "
                f"received {result.shape}."
            )

        if output_row_count is None:
            output_row_count = len(self.metadata_df)
        if len(included) > output_row_count:
            raise ValueError(
                f"Embedding selection has {len(included)} rows but the output has "
                f"only {output_row_count}."
            )

        full_result = np.full(
            (output_row_count, dimension_count), np.nan, dtype=float
        )
        full_result[np.flatnonzero(included)] = result

        self.current_embedding_method = method
        self.embedding_result = full_result
        if hasattr(self, "btn_save_embedding"):
            self.btn_save_embedding.setEnabled(not self.embedding_is_running())
        self.dataset_lowdim1 = self.embedding_result[:, 0]
        self.labeldim1 = self.current_embedding_label(1)
        if dimension_count >= 2:
            self.dataset_lowdim2 = self.embedding_result[:, 1]
            self.labeldim2 = self.current_embedding_label(2)
        else:
            self.labeldim2 = "Mean event current (nA)"
            self.dataset_lowdim2 = self.metadata_df[self.labeldim2].values

        self.init_comboboxes(post_embedding=True)
        self.stop_event = True
        self.update_scatterface(setaxes=True)

    def run_tsne(self):
        """Compatibility entry point retained for existing integrations."""
        self.embedding_method_combo.setCurrentText("t-SNE")
        self.run_embedding()

    def prompt_keep_embedding(self, on_exit=False):
        """Offer to name and save the current embedding in the metadata."""
        method = self.current_embedding_method
        reply = QMessageBox.question(
            self,
            "Unsaved embedding",
            f"Would you like to keep the current {method} embedding?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )

        if reply == QMessageBox.StandardButton.No:
            self.discard_current_embedding()
            return True

        return self.save_current_embedding()

    def save_current_embedding(self):
        """Name and persist the current result, keeping it available on failure."""
        if not hasattr(self, "embedding_result") or self.embedding_is_running():
            return False
        method = self.current_embedding_method

        name, ok = QInputDialog.getText(
            self,
            f"Name your {method}",
            f"Enter {method} name:",
            text=f"{method}_1",
        )
        if not ok or not name:
            return False
        name = name.strip()
        if not name:
            return False
        if self.embedding_result.shape[0] != len(self.metadata_df):
            self.warning("The embedding no longer matches the loaded events.")
            return False

        saved_columns = [f"{name} dim{d}" for d in range(1, self.embedding_result.shape[1] + 1)]
        if any(column in self.metadata_df for column in saved_columns):
            reply = QMessageBox.question(
                self, "Replace embedding", f"Replace the saved embedding '{name}'?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return False
        previous_metadata = self.metadata_df.copy(deep=True)
        try:
            for dimension, column in enumerate(saved_columns):
                self.metadata_df[column] = self.embedding_result[:, dimension]
            if not self.parent.hdf_filepath or self.parent.save_hdf() is False:
                self.metadata_df = previous_metadata
                return False
        except Exception as exc:
            self.metadata_df = previous_metadata
            self.warning(f"Could not save embedding: {exc}")
            return False

        for dimension, column in enumerate(saved_columns, start=1):
            current_label = self.current_embedding_label(dimension)
            if self.labeldim1 == current_label:
                self.labeldim1 = column
            if self.labeldim2 == current_label:
                self.labeldim2 = column

        delattr(self, "embedding_result")
        self.btn_save_embedding.setEnabled(False)
        self.init_comboboxes()
        self.update_scatterface()
        return True

    def discard_current_embedding(self):
        """Remove an unsaved embedding so future tab changes do not re-prompt."""
        if hasattr(self, "embedding_result"):
            delattr(self, "embedding_result")
        if hasattr(self, "btn_save_embedding"):
            self.btn_save_embedding.setEnabled(False)

        self.labeldim1 = "Event duration (us)"
        self.labeldim2 = "Mean event current (nA)"
        if self.labeldim1 in self.metadata_df:
            self.dataset_lowdim1 = self.metadata_df[self.labeldim1].values
        if self.labeldim2 in self.metadata_df:
            self.dataset_lowdim2 = self.metadata_df[self.labeldim2].values
        self.init_comboboxes()
        self.update_scatterface(setaxes=True)

    def prompt_keep_tsne(self, on_exit=False):
        """Compatibility alias for the generalized embedding save prompt."""
        self.prompt_keep_embedding(on_exit=on_exit)

    def on_exit(self):
        """
        Called when the user switches away from Tab2.
        Save changes and clean up.
        """
        self.clustering_dialog.close()
        if self.clustering_is_running():
            self.cancel_clustering()
        if self.embedding_is_running():
            self.cancel_embedding()
        if hasattr(self, "embedding_result"):
            if self.prompt_keep_embedding(on_exit=True) is False:
                return False

        # Save the metadata DataFrame
        hf_path = self.parent.hdf_filepath
        if hf_path:
            return self.parent.save_hdf()
        return True

    def show_additional_controls(self, event=None):
        text = (
            "Key controls:\n"
            "I: print selected indices\n"
            "N: print number of selected events\n"
            "R: clear event selection and visual indicators\n"
            "V: Fit plot to trace\n"
            "Esc: clear visual indicators only (events remain selected)\n"
            "W: zoom in y\nS: zoom out y\nD: zoom in x\nA: zoom out x"
        )

        self.warning(text)

    def warning(self, msg):
        """Display a warning message"""
        print("Warning:", msg)
        QMessageBox.warning(self, "Warning", msg)

    def refresh_trace_type_combo(self, initialize=False):
        """Populate the trace-type dropdown from available 2D trace arrays."""
        options = self.parent.get_processed_trace_options()
        current_text = self.trace_type_combo.currentText()

        self.trace_type_combo.blockSignals(True)
        self.trace_type_combo.clear()
        if options:
            self.trace_type_combo.addItems(options)
            if current_text in options:
                self.trace_type_combo.setCurrentText(current_text)
            else:
                if initialize:
                    if "length_filtered_traces" in options:
                        self.trace_type_combo.setCurrentText("length_filtered_traces")
                    elif "filtered_traces" in options:
                        self.trace_type_combo.setCurrentText("filtered_traces")
                    else:
                        self.trace_type_combo.setCurrentIndex(0)
                else:
                    self.trace_type_combo.setCurrentIndex(0)
        else:
            self.trace_type_combo.addItem("No processed events available")
        self.trace_type_combo.blockSignals(False)

    def on_trace_type_changed(self, trace_type):
        """
        Called when user changes the trace type dropdown.
        Reloads the selected 2D array directly by label.
        """
        try:
            if trace_type == "No processed events available":
                return
            self.traces = self.parent.load_processed_traces(trace_type=trace_type)
            print(f"Loaded trace type: {trace_type}")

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
