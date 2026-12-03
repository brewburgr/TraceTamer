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
import pickle
import tables as tb
import pandas as pd
from PyQt6.QtWidgets import (
    QWidget,
    QFileDialog,
    QComboBox,
    QVBoxLayout,
    QHBoxLayout,
    QInputDialog,
    QPushButton,
    QCheckBox,
    QLineEdit,
    QLabel,
    QGridLayout,
    QFrame,
    QApplication,
    QSizePolicy,
    QProgressDialog,
    QDialog,
    QDialogButtonBox,
)
from PyQt6.QtCore import Qt, QEvent
from PyQt6.QtGui import QPalette, QColor
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
import matplotlib.text as mtext
import matplotlib.cm as cm
import sys
from math import ceil
import string
import os

from . import peaks
from . import misc  # Assuming this is the custom module you mentioned
import time


class ClassVisualizer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        # We'll do minimal setup, then call initial_init() if data is processed
        self.parent = parent
        self.ctrl_is_pressed = False
        self.shift_is_pressed = False
        self.last_click_time = 0
        self.peak_df_name = ""

        plt.close("all")
        self.fig, self.ax0 = plt.subplots(1, 1)
        self.axcontainer = [[]]
        self.fig.canvas.mpl_disconnect(self.fig.canvas.manager.key_press_handler_id)

        # Create matplotlib canvas
        self.canvas = FigureCanvas(self.fig)

        # Layout / figure settings - remove left margin since buttons are now in PyQt
        self.ax0.set_position([0.03, 0.03, 0.93, 0.93])  # Use almost full canvas area
        self.ax0.set_axis_off()
        self.fig.set_dpi(50)

        # For selected events, category logic, etc.
        self.sqrtnum_traces_to_show = 4
        self.current_page = 0
        self.total_traces = 0
        self.traceoffset = 0

        # We'll store the numeric code of the currently displayed category
        self.current_category = 0
        self.clickaxindex = 0

        # PyQt widgets instead of matplotlib widgets
        self.qt_checkboxes = []  # For PyQt checkboxes
        self.qt_buttons = []  # For PyQt buttons
        self.catbuttons = []  # For category-specific buttons
        self.texts = []
        self.scalebartexts = []
        self.plots = []

        self.connect_events()
        self.start_point = (0, 0)

        # For color/symbol assignment to categories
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
        ]
        self.symbols = ["o", "^", "s", "o", "v", "D", "*", "^", "p", "o", "h", "o"]
        self.nonremovable_categories = []

        # Setup the layout with PyQt widgets
        self.setup_layout()
        self.setup_interactive_controls()
        self.current_category = 0
        self.re_init()
        parent.tab3active = True

        # Enhanced focus management for keyboard events (called after canvas setup)
        self.setup_focus_management()

        # Ensure keyboard focus on the canvas
        self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.canvas.setFocus()

    def setup_focus_management(self):
        """Set up comprehensive focus management to ensure canvas always receives keyboard events."""
        # Set the main widget to accept focus and capture all keyboard events
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # Install event filter on all widgets to redirect focus back to canvas
        self.installEventFilter(self)

        # Set up all buttons to return focus to canvas after clicking
        for button in self.qt_buttons:
            button.clicked.connect(self.return_focus_to_canvas)

        for checkbox in self.qt_checkboxes:
            checkbox.stateChanged.connect(self.return_focus_to_canvas)

        # Special handling for text input - return focus after editing
        if hasattr(self, "padding_textbox"):
            self.padding_textbox.editingFinished.connect(self.return_focus_to_canvas)

    def return_focus_to_canvas(self):
        """Force focus back to the canvas for keyboard event capture."""
        self.canvas.setFocus()

    def eventFilter(self, obj, event):
        """Event filter to capture focus changes and redirect keyboard events."""
        # If any widget gets focus, redirect it back to canvas (except text editing)
        if event.type() == QEvent.Type.FocusIn:
            # Allow text editing in padding textbox
            if obj != self.padding_textbox:
                self.canvas.setFocus()
                return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        """Override to ensure all keyboard events are forwarded to matplotlib canvas."""
        # Convert PyQt key event to matplotlib-compatible event and forward it
        # This ensures keyboard shortcuts work even when focus is lost
        if hasattr(self, "canvas") and self.canvas:
            # Create a mock matplotlib event for the canvas
            matplotlib_event = type(
                "MockEvent",
                (),
                {
                    "key": self.qt_key_to_matplotlib_key(event.key()),
                    "inaxes": None,
                    "canvas": self.canvas,
                },
            )()

            # Forward to our matplotlib key handler
            self.on_key_press(matplotlib_event)

        # Always accept the event to prevent it from propagating
        event.accept()

    def qt_key_to_matplotlib_key(self, qt_key):
        """Convert PyQt key codes to matplotlib key strings."""
        key_mapping = {
            Qt.Key.Key_Control: "control",
            Qt.Key.Key_Shift: "shift",
            Qt.Key.Key_Delete: "delete",
            Qt.Key.Key_Left: "left",
            Qt.Key.Key_Right: "right",
            Qt.Key.Key_A: "a",
            Qt.Key.Key_E: "e",
            Qt.Key.Key_I: "i",
            Qt.Key.Key_L: "l",
            Qt.Key.Key_N: "n",
            Qt.Key.Key_P: "p",
            Qt.Key.Key_Q: "q",
            Qt.Key.Key_R: "r",
            Qt.Key.Key_0: "0",
            Qt.Key.Key_1: "1",
            Qt.Key.Key_2: "2",
            Qt.Key.Key_3: "3",
            Qt.Key.Key_4: "4",
            Qt.Key.Key_5: "5",
            Qt.Key.Key_6: "6",
            Qt.Key.Key_7: "7",
            Qt.Key.Key_8: "8",
            Qt.Key.Key_9: "9",
        }
        return key_mapping.get(qt_key, str(qt_key))

    def setup_layout(self):
        """Setup the main layout with PyQt widgets around the matplotlib canvas."""
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(0)  # Minimize spacing
        main_layout.setContentsMargins(5, 5, 5, 5)  # Small margins

        # Top controls row - use minimum size needed
        self.top_controls_widget = QWidget()
        self.top_controls_layout = QHBoxLayout(self.top_controls_widget)
        self.top_controls_widget.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Minimum,
        )
        main_layout.addWidget(self.top_controls_widget)

        # Middle section with category buttons (left) and matplotlib canvas (center) - maximize this
        middle_layout = QHBoxLayout()

        # Left panel for category buttons - align to top
        self.category_widget = QWidget()
        self.category_widget.setMaximumWidth(200)
        self.category_widget.setMinimumWidth(200)
        self.category_layout = QVBoxLayout(self.category_widget)
        self.category_layout.setAlignment(
            Qt.AlignmentFlag.AlignTop
        )  # Align buttons to top
        self.category_layout.setSpacing(2)  # Small spacing between category buttons
        middle_layout.addWidget(self.category_widget)

        # Matplotlib canvas in the center
        middle_layout.addWidget(self.canvas, stretch=1)

        # Add middle layout with maximum stretch
        main_layout.addLayout(
            middle_layout, stretch=1
        )  # This takes maximum available space

        # Bottom controls row - use minimum size needed
        self.bottom_controls_widget = QWidget()
        self.bottom_controls_layout = QHBoxLayout(self.bottom_controls_widget)
        self.bottom_controls_widget.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Minimum,
        )
        main_layout.addWidget(self.bottom_controls_widget)

    ##############################
    # Initialization and setup
    ##############################

    def re_init(self, peak_df_from_tab4=None, loadname="Raw traces"):
        """
        Called every time we return to Tab3 from another tab.
        We re-load the DF and the processed traces,
        re-setup the category buttons if needed,
        and re-display the current category.
        """
        self.metadata_df = self.parent.load_metadata_df()
        self.trace_source = loadname or "Raw traces"
        self.refresh_trace_source_combo(default_text=self.trace_source)
        if peak_df_from_tab4:
            self.peak_df_name = peak_df_from_tab4
            with pd.HDFStore(self.parent.hdf_filepath, mode="r") as store:
                raw_df = store[f"/peak_data/{self.peak_df_name}"]
                attributes = peaks.load_peak_attributes(
                    store, self.peak_df_name, raw_df
                )
                self.peak_df = peaks.normalize_saved_peak_df(store, raw_df, self.metadata_df)
                self.peak_fit_df = peaks.load_peak_fit_df(
                    store, self.peak_df_name
                )
                self.peak_plot_slope = attributes["plot_slope"]
                self.peak_anchor_amplitude = attributes["anchor_amplitude"]
                self.peak_fit_parameters = attributes["fit_parameters"]
                self.peak_df.attrs["fit_parameters"] = dict(
                    self.peak_fit_parameters
                )
                print("Loaded peak_df from Tab4 into Tab3.")
        # Re-setup categories
        # Clear existing category buttons (PyQt buttons) and layout items
        while self.category_layout.count():
            child = self.category_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        self.catbuttons = []
        self.setup_category_buttons()
        # Re-display
        self.display_traces()
        # Ensure keyboard focus on the canvas
        self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.canvas.setFocus()

    def is_data_denoised(self):
        """
        Check HDF5 for 'trace_data.denoised_traces' and
        load the names of the denoised traces if so.
        """
        hf_path = self.parent.hdf_filepath
        if not hf_path:
            return False
        try:
            with tb.open_file(hf_path, mode="r") as f:
                if not hasattr(f.root.trace_data, "denoised_traces"):
                    return False
                else:
                    self.denoised_list = ["Raw traces"]
                    denoised_supergrp = f.root.trace_data.denoised_traces
                    subgroups = denoised_supergrp._f_list_nodes()
                    for subgrp in subgroups:
                        subgrp_name = subgrp._v_name
                        self.denoised_list.append(subgrp_name)
                    return True
        except:
            return False

    def setup_interactive_controls(self):
        """
        Creates PyQt checkboxes, buttons, and text inputs instead of matplotlib widgets.
        """
        # Clear existing controls
        for i in reversed(range(self.top_controls_layout.count())):
            self.top_controls_layout.itemAt(i).widget().deleteLater()
        for i in reversed(range(self.bottom_controls_layout.count())):
            self.bottom_controls_layout.itemAt(i).widget().deleteLater()

        # Top row controls
        # Same Scale X checkbox
        self.same_scale_x_checkbox = QCheckBox("Same Scale x")
        self.same_scale_x_checkbox.setChecked(True)
        self.same_scale_x_checkbox.stateChanged.connect(self.display_traces)
        self.qt_checkboxes.append(self.same_scale_x_checkbox)
        self.top_controls_layout.addWidget(self.same_scale_x_checkbox)

        # Same Scale Y checkbox
        self.same_scale_checkbox = QCheckBox("Same Scale y")
        self.same_scale_checkbox.setChecked(True)
        self.same_scale_checkbox.stateChanged.connect(self.display_traces)
        self.qt_checkboxes.append(self.same_scale_checkbox)
        self.top_controls_layout.addWidget(self.same_scale_checkbox)

        # Add DNA level checkbox
        self.dna_level_checkbox = QCheckBox("Show DNA Level")
        self.dna_level_checkbox.setChecked(False)
        self.dna_level_checkbox.stateChanged.connect(self.display_traces)
        self.qt_checkboxes.append(self.dna_level_checkbox)
        self.top_controls_layout.addWidget(self.dna_level_checkbox)

        # Padding text box
        padding_label = QLabel("Shorten event by _ points (start&end):")
        self.padding_textbox = QLineEdit("50")
        self.padding_textbox.returnPressed.connect(self.display_traces)
        self.top_controls_layout.addWidget(padding_label)
        self.top_controls_layout.addWidget(self.padding_textbox)

        # Save figure button
        self.save_fig_button = QPushButton("Save Fig")
        self.save_fig_button.clicked.connect(self.save_fig)
        self.qt_buttons.append(self.save_fig_button)
        self.top_controls_layout.addWidget(self.save_fig_button)

        # Add stretch to distribute controls horizontally
        self.top_controls_layout.addStretch()

        # Bottom row controls
        # Peak detection button
        self.peak_button = QPushButton("Peak detection (P)")
        self.peak_button.clicked.connect(self.run_peak_detection)
        self.qt_buttons.append(self.peak_button)
        self.bottom_controls_layout.addWidget(self.peak_button)

        # Load peaks button
        self.load_peaks_button = QPushButton("Load Peaks (L)")
        self.load_peaks_button.clicked.connect(self.load_peaks)
        self.qt_buttons.append(self.load_peaks_button)
        self.bottom_controls_layout.addWidget(self.load_peaks_button)

        # Color peaks checkbox
        self.color_peaks_checkbox = QCheckBox("Color Peaks")
        self.color_peaks_checkbox.setChecked(True)
        self.color_peaks_checkbox.stateChanged.connect(self.display_traces)
        self.qt_checkboxes.append(self.color_peaks_checkbox)
        self.bottom_controls_layout.addWidget(self.color_peaks_checkbox)

        # Shade duration checkbox
        self.shade_duration_checkbox = QCheckBox("shade duration")
        self.shade_duration_checkbox.setChecked(True)
        self.shade_duration_checkbox.stateChanged.connect(self.display_traces)
        self.qt_checkboxes.append(self.shade_duration_checkbox)
        self.bottom_controls_layout.addWidget(self.shade_duration_checkbox)

        # Visible trace source dropdown
        self.trace_source_combo = QComboBox()
        self.trace_source_combo.currentIndexChanged.connect(self.on_trace_source_changed)
        self.bottom_controls_layout.addWidget(self.trace_source_combo)
        self.refresh_trace_source_combo(default_text="Raw traces")

        # Recalculate metadata button
        self.recalc_button = QPushButton("Recalculate\npeaks/metadata")
        self.recalc_button.clicked.connect(self.show_recalculation_dialog)
        self.qt_buttons.append(self.recalc_button)
        self.bottom_controls_layout.addWidget(self.recalc_button)

        # Increase traces button
        self.increase_button = QPushButton(
            f"show {(self.sqrtnum_traces_to_show+1)**2}\nevents"
        )
        self.increase_button.clicked.connect(self.increase_traces)
        self.qt_buttons.append(self.increase_button)
        self.bottom_controls_layout.addWidget(self.increase_button)

        # Decrease traces button
        self.decrease_button = QPushButton(
            f"show {(self.sqrtnum_traces_to_show-1)**2}\nevents"
        )
        self.decrease_button.clicked.connect(self.decrease_traces)
        self.qt_buttons.append(self.decrease_button)
        self.bottom_controls_layout.addWidget(self.decrease_button)

        # Compatibility button: refreshes the visible combo box.
        self.denoisechoose_btn = QPushButton("Refresh source\nlist")
        self.denoisechoose_btn.clicked.connect(self.on_denoisechoose_click)
        self.qt_buttons.append(self.denoisechoose_btn)
        self.bottom_controls_layout.addWidget(self.denoisechoose_btn)

        # Add stretch to distribute controls horizontally
        self.bottom_controls_layout.addStretch()

        # Previous page button
        self.prev_button = QPushButton("Prev Page\n(Q/<-)")
        self.prev_button.clicked.connect(self.prev_page)
        self.qt_buttons.append(self.prev_button)
        self.bottom_controls_layout.addWidget(self.prev_button)

        # Next page button
        self.next_button = QPushButton("Next Page\n(E/->)")
        self.next_button.clicked.connect(self.next_page)
        self.qt_buttons.append(self.next_button)
        self.bottom_controls_layout.addWidget(self.next_button)

        # Last page button
        self.last_page_button = QPushButton("Last page")
        self.last_page_button.clicked.connect(self.last_page)
        self.qt_buttons.append(self.last_page_button)
        self.bottom_controls_layout.addWidget(self.last_page_button)

        # Set up focus management after all widgets are created
        if hasattr(self, "canvas"):  # Only if canvas exists
            self.setup_focus_management()

    def refresh_trace_source_combo(self, default_text=None):
        """Populate the visible trace-source combo with the raw and denoised groups."""
        if not hasattr(self, "trace_source_combo"):
            return

        current_text = (
            default_text or self.trace_source_combo.currentData() or "Raw traces"
        )
        self.trace_source_combo.blockSignals(True)
        self.trace_source_combo.clear()

        sources = ["Raw traces"]
        if self.is_data_denoised():
            sources.extend(
                [name for name in self.denoised_list if name != "Raw traces"]
            )

        for source in sources:
            self.trace_source_combo.addItem("Raw events" if source == "Raw traces" else source, source)
        if current_text in sources:
            self.trace_source_combo.setCurrentIndex(self.trace_source_combo.findData(current_text))
        else:
            self.trace_source_combo.setCurrentIndex(0)

        self.trace_source_combo.blockSignals(False)

    def on_trace_source_changed(self, loadname):
        """Reload the trace bundle when the visible source combo changes."""
        if isinstance(loadname, int):
            loadname = self.trace_source_combo.currentData()
        self.re_init(loadname=loadname)

    def setup_category_buttons(self):
        """
        Builds PyQt buttons for each category in HDF, placed in the left panel.
        """
        cat_list = self.parent.get_categories()
        if not cat_list:
            self.warning("No categories found. Check your HDF file.")
            return

        # Clear existing category buttons and layout items (already done in re_init)
        # But do it here too for safety in case this method is called independently
        while self.category_layout.count():
            child = self.category_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        self.catbuttons = []
        # Add text "category" on top of buttons
        for name in ("rename_button", "delete_category_button"):
            old_button = getattr(self, name, None)
            if old_button in self.qt_buttons:
                self.qt_buttons.remove(old_button)
        category_label = QLabel("Categories:")
        self.category_layout.addWidget(category_label)

        # Create PyQt buttons for each category
        cat_index = 0
        for i, (cat_id, disp_name, is_active) in enumerate(cat_list):
            cat_count = (self.metadata_df["category"] == cat_id).sum()
            button = QPushButton(f"{disp_name} (n={cat_count})")
            button.clicked.connect(lambda checked, c=cat_id: self.on_change_category(c))
            # Ensure focus returns to canvas after clicking category buttons
            button.clicked.connect(self.return_focus_to_canvas)
            self.catbuttons.append(button)
            self.category_layout.addWidget(button)

            if cat_id == self.current_category:
                cat_index = i

        # Highlight the current category's button
        if len(self.catbuttons) > 0:
            self.catbuttons[cat_index].setStyleSheet(
                "background-color: lightgrey; color: black;"
            )
            # change the text to black color

        # Add stretch to push rename button to bottom
        self.category_layout.addStretch()

        self.delete_category_button = QPushButton("Delete/move current\ncategory")
        self.delete_category_button.setEnabled(self.current_category not in (11, 12, None))
        self.delete_category_button.clicked.connect(self.delete_current_category)
        self.category_layout.addWidget(self.delete_category_button)
        self.qt_buttons.append(self.delete_category_button)

        # Add rename button at the bottom of the category panel
        self.rename_button = QPushButton("Rename Current\nCategory")
        self.rename_button.clicked.connect(self.rename_current_category)
        self.rename_button.clicked.connect(self.return_focus_to_canvas)
        self.qt_buttons.append(self.rename_button)
        self.category_layout.addWidget(self.rename_button)

    def empty_category(self):
        self.clear_axes()
        self.canvas.draw()

    ##############################
    # UI Interaction
    ##############################

    def connect_events(self):
        """
        Connect mouse, keyboard, resize, and trace-click events to the matplotlib canvas.
        """
        self.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.canvas.mpl_connect("key_release_event", self.on_key_release)
        self.canvas.mpl_connect("resize_event", self.resize_font)
        self.canvas.mpl_connect("button_press_event", self.on_trace_click)

    def on_key_press(self, event):
        """
        Key press logic:
        - SHIFT/CTRL toggling
        - 'i' -> print self.parent.selected
        - 'n' -> print len(self.parent.selected)
        - 'delete' -> set category=10 for selected (remove them)
        - digits (0..9) -> re-assign selected events to that category
        - 'r' -> clear selection
        We then re-display the traces if needed.
        """
        if (
            not hasattr(self, "metadata_df")
            or self.metadata_df is None
            or len(self.metadata_df) == 0
        ):
            self.warning("Data not loaded. Please load data first.")
            return

        # Skip if user is typing in the padding text box
        if self.padding_textbox.hasFocus():
            return

        key = event.key
        assign = False
        plot = False

        # SHIFT/CTRL
        if key == "control":
            self.ctrl_is_pressed = True
        elif key == "shift":
            self.shift_is_pressed = True

        # Print info
        elif key == "i":
            print("Selected indices:", self.parent.selected)
        elif key == "n":
            print("Number of selected:", len(self.parent.selected))

        # Delete -> remove selected => set category=10
        elif key == "delete":
            if len(self.parent.selected) > 0:
                cat_code = 10
                assign = True
                plot = True

        # 'r' => clear selection
        elif key == "r":
            self.parent.selected.clear()
            plot = True

        # a: assign current indices to selected
        elif key == "a":
            self.parent.selected = self.indices_to_display.copy()
            plot = True

        elif key == "p":
            self.run_peak_detection(event)

        elif key == "l":
            self.load_peaks(event)

        elif key == "q" or key == "left":
            self.prev_page(event)

        elif key == "e" or key == "right":
            self.next_page(event)

        # If user pressed 0..9 => assign category
        elif key in string.digits:
            cat_code = int(key)
            assign = True
            plot = True

        if assign and len(self.parent.selected) > 0:
            # If cat_code not in known categories, open a creation dialog if you want
            known_cat_ids = [c[0] for c in self.parent.get_categories()]  # from HDF
            if cat_code not in known_cat_ids:
                self.open_category_dialog_tab3(cat_code)
            # if category creation successful, update the buttons and assign
            cat_list = self.parent.get_categories()
            if cat_code in [c[0] for c in cat_list]:
                self.assign_category_to_selected(cat_code)
                # If you want to update label logic, do so here
                for i, (cat_id, disp_name, is_active) in enumerate(cat_list):
                    cat_count = (self.metadata_df["category"] == cat_id).sum()
                    self.catbuttons[i].setText(f"{disp_name} (n={cat_count})")

        if plot:
            self.display_traces()
            self.canvas.draw_idle()

    def open_category_dialog_tab3(self, cat_code=None):
        """
        If the user presses a digit key for a category that doesn't exist,
        we open a dialog to define or rename that category's display name, etc.
        """
        # e.g. open a QInputDialog or a custom CategoryDialog
        # if cat_code is passed, that means we want to set a label for cat_code
        # For demonstration, let's do:
        if cat_code == 10:
            self.parent.create_category(label="Deleted", n=cat_code)
        else:
            dialog = misc.CategoryDialog()  # your custom logic
            dialog.category_submitted.connect(
                lambda label: self.parent.create_category(label=label, n=cat_code)
            )
            dialog.exec()
        self.setup_category_buttons()

    def on_key_release(self, event):
        """Track SHIFT/CTRL releases."""
        key = event.key
        if key == "control":
            self.ctrl_is_pressed = False
        if key == "shift":
            self.shift_is_pressed = False
        return True

    def assign_category_to_selected(self, cat_code):
        """
        Re-assigns category=cat_code to each selected row in self.metadata_df.
        If you still have 'nonremovable_categories', skip them if needed.
        """
        if (
            hasattr(self, "nonremovable_categories")
            and cat_code in self.nonremovable_categories
        ):
            print(f"Category {cat_code} is non-removable.")
            return

        for idx in self.parent.selected:
            # Make sure idx is valid
            if idx < 0 or idx >= len(self.metadata_df):
                continue
            self.metadata_df.at[idx, "category"] = cat_code
        # update the category button labels

    def on_trace_click(self, event, click_treshold=0.5):
        """
        If user clicks on a subplot's Axes, toggle that trace's selection.
        If ctrl isn't pressed, we clear selection first.
        """
        # Ensure canvas has focus for keyboard events
        self.canvas.setFocus()

        if event.inaxes is None or len(self.axcontainer) == 0:
            return
        if not self.ctrl_is_pressed:
            self.parent.selected.clear()
        click_time = time.time()
        # We rely on self.indices_to_display from e.g. display_traces
        for nx in range(self.sqrtnum_traces_to_show):
            for ny in range(self.sqrtnum_traces_to_show):
                ax = self.axcontainer[nx, ny]
                if isinstance(ax, plt.Axes):
                    # which trace is in this Axes?
                    index = ny * self.sqrtnum_traces_to_show + nx
                    if index < len(self.indices_to_display):
                        trace_index = self.indices_to_display[index]
                        if ax == event.inaxes:
                            # print(click_time - self.last_click_time)
                            if (
                                not self.ctrl_is_pressed
                                and (click_time - self.last_click_time) < click_treshold
                                and self.clickaxindex == index
                            ):
                                self.call_tracewindow(trace_index)
                                return
                            if trace_index in self.parent.selected:
                                self.parent.selected.remove(trace_index)
                            else:
                                self.parent.selected.append(trace_index)
                            self.clickaxindex = index
                        color = (
                            "red" if trace_index in self.parent.selected else "white"
                        )
                        self.update_spine_color(nx, ny, color)
        self.last_click_time = click_time
        self.canvas.draw_idle()

    def on_change_category(self, cat_id):
        """
        Called when user clicks a category button.
        Re-color the old cat button, highlight the new one, reset pagination,
        then display the new category's traces.
        """
        oldcat = self.current_category
        self.current_category = cat_id
        self.delete_category_button.setEnabled(cat_id not in (11, 12))

        # Re-color old/new category buttons
        cat_list = self.parent.get_categories()
        cat_ids = [c[0] for c in cat_list]
        if oldcat in cat_ids:
            old_i = cat_ids.index(oldcat)
            self.catbuttons[old_i].setStyleSheet(
                ""
            )  # Clear the style to return to default
        if cat_id in cat_ids:
            new_i = cat_ids.index(cat_id)
            self.catbuttons[new_i].setStyleSheet(
                "background-color: lightgrey; color: black;"
            )

        self.current_page = 0
        if self.current_category == 11 or self.current_category == 12:
            scalebar = False
        else:
            scalebar = True
        self.display_traces(scalebar=scalebar)
        self.canvas.draw_idle()

        # Ensure canvas gets focus after category change
        self.canvas.setFocus()

    def choose_category_destination(self, choices):
        dialog = QDialog(self)
        dialog.setWindowTitle("Move events and delete category")
        layout = QVBoxLayout(dialog)
        count = int(self.metadata_df["category"].eq(self.current_category).sum())
        layout.addWidget(QLabel(f"Move all {count} events to:"))
        destination = QComboBox()
        for number, name, *_ in choices:
            destination.addItem(name, number)
        layout.addWidget(destination)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return destination.currentData()
        return None

    def delete_current_category(self):
        source = self.current_category
        categories = self.parent.get_categories() or []
        if source in (None, 11, 12) or source not in {number for number, *_ in categories}:
            self.warning("Select an event category to delete.")
            return
        affected = self.metadata_df["category"].eq(source)
        choices = [category for category in categories if category[0] not in (source, 11, 12)]
        destination = None
        if affected.any():
            if not choices:
                self.warning("Create another category to receive these events first.")
                return
            destination = self.choose_category_destination(choices)
            if destination is None:
                return
            if destination not in {number for number, *_ in choices}:
                self.warning("Choose an existing event category as the destination.")
                return
        updated = self.metadata_df.copy(deep=True)
        if destination is not None:
            updated.loc[affected, "category"] = destination
        try:
            self.parent.delete_categories([source], updated)
        except Exception as exc:
            self.warning(f"Could not delete category: {exc}")
            return
        self.metadata_df = updated
        remaining = [number for number, *_ in categories if number != source]
        self.current_category = destination if destination is not None else next(
            (number for number in remaining if number not in (11, 12)),
            remaining[0] if remaining else None,
        )
        self.parent.selected = []
        self.current_page = 0
        self.setup_category_buttons()
        if self.current_category is not None:
            self.on_change_category(self.current_category)
        else:
            self.empty_category()

    def rename_current_category(self):
        """
        Opens a dialog to rename the currently selected category.
        Updates both the display and the HDF file.
        """
        if self.current_category is None:
            self.warning("No category selected to rename.")
            return

        # Get current category info
        cat_list = self.parent.get_categories()
        current_cat_info = None
        for cat_id, disp_name, is_active in cat_list:
            if cat_id == self.current_category:
                current_cat_info = (cat_id, disp_name, is_active)
                break

        if current_cat_info is None:
            self.warning(f"Category {self.current_category} not found.")
            return

        cat_id, current_name, is_active = current_cat_info

        # Extract just the label part (remove "id: " prefix if present)
        if ": " in current_name:
            current_label = current_name.split(": ", 1)[1]
        else:
            current_label = current_name

        # Open input dialog
        new_label, ok = QInputDialog.getText(
            self,
            "Rename Category",
            f"Enter new name for category {cat_id}:",
            text=current_label,
        )

        if not ok or not new_label.strip():
            return

        new_label = new_label.strip()

        # Check if label already has the proper format "n: ..."
        expected_prefix = f"{cat_id}: "
        full_label = (
            f"{cat_id}: {new_label}"
            if not new_label.startswith(expected_prefix)
            else new_label
        )

        # Update the HDF file
        hf_path = self.parent.hdf_filepath
        try:
            with self.parent.hdf_update(protected=False), tb.open_file(hf_path, mode="r+") as f:
                catgrp = f.root.program_attributes.active_categories
                cat_subgroup = catgrp._f_get_child(f"cat_{cat_id}")
                cat_subgroup._v_attrs.display_name = full_label

            # Refresh the category buttons to show the new name
            self.setup_category_buttons()

            print(f"Category {cat_id} renamed to: {full_label}")

        except Exception as e:
            self.warning(f"Error renaming category: {e}")

    def on_denoisechoose_click(self, event):
        """Compatibility shim; the visible combo box now handles source selection."""
        self.refresh_trace_source_combo()

    def resize_font(self, event, textsizefactor=None):
        fig_width, fig_height = self.fig.get_size_inches()
        base_font_size = 4  # Base font size for a standard figure size
        scaling_factor = 6  # Adjust this factor to scale the font size
        new_font_size = base_font_size * (fig_width / scaling_factor)
        for txt in self.fig.findobj(lambda x: isinstance(x, mtext.Text)):
            txt.set_fontsize(new_font_size)
        if textsizefactor:
            txt.set_fontsize(new_font_size * textsizefactor)

    ##############################
    # page flipping, category change
    ##############################

    def change_page_offset(self, direction):
        """
        direction: 'increase' or 'decrease'
        Changes self.sqrtnum_traces_to_show, re-calculates self.traceoffset, current_page, etc.
        Then update the button labels to reflect how many squares we can show.
        """
        minindex = self.sqrtnum_traces_to_show**2 * self.current_page + self.traceoffset
        if direction == "increase":
            self.sqrtnum_traces_to_show += 1
        elif direction == "decrease":
            self.sqrtnum_traces_to_show -= 1

        # Recompute offset/page
        total_squares = self.sqrtnum_traces_to_show**2
        self.traceoffset = minindex % total_squares
        self.current_page = minindex // total_squares

        # Update button labels
        self.increase_button.setText(
            f"show {(self.sqrtnum_traces_to_show+1)**2}\nevents"
        )
        self.decrease_button.setText(
            f"show {(self.sqrtnum_traces_to_show-1)**2}\nevents"
        )

    def increase_traces(self, event):
        self.change_page_offset("increase")
        self.display_traces()

    def decrease_traces(self, event):
        self.change_page_offset("decrease")
        self.display_traces()

    def next_page(self, event):
        # If there's still another page to show
        if (self.current_page + 1) * (
            self.sqrtnum_traces_to_show**2
        ) + self.traceoffset < self.total_traces:
            self.current_page += 1
            self.display_traces(replot_only=True)
        # Ensure canvas keeps focus
        self.canvas.setFocus()

    def prev_page(self, event):
        if self.current_page > 0:
            self.current_page -= 1
            self.display_traces(replot_only=True)
        elif self.current_page == 0 and self.traceoffset > 0:
            self.traceoffset = 0
            self.display_traces(replot_only=True)
        # Ensure canvas keeps focus
        self.canvas.setFocus()

    def last_page(self, event):
        """Jump to the final non-empty page for the current category."""
        page_size = self.sqrtnum_traces_to_show**2
        if self.total_traces > self.traceoffset:
            self.current_page = (
                self.total_traces - self.traceoffset - 1
            ) // page_size
        else:
            self.current_page = 0
        self.display_traces(replot_only=True)
        self.canvas.setFocus()

    def shown_numbers(self):
        """
        Displays "Traces X-Y out of Z" in the bottom-right corner, where X/Y are
        the currently displayed sub-range, and Z is the total number of traces in this category.
        """
        if hasattr(self, "numbertext"):
            # remove old text
            self.texts.remove(self.numbertext)
            self.numbertext.remove()

        lowerbound = (
            self.current_page * (self.sqrtnum_traces_to_show**2) + 1 + self.traceoffset
        )
        upperbound = min(lowerbound + self.countcap - 1, self.total_traces)

        self.numbertext = self.fig.text(
            0.81,
            0.02,
            f"Events {lowerbound}-{upperbound} out of {self.total_traces}",
            ha="center",
        )
        self.texts.append(self.numbertext)

    ##############################
    # Displaying traces
    ##############################

    def display_traces(self, samescale=None, replot_only=False, scalebar=True):
        """
        Display the sub-grid of traces for the currently selected category.
        Respects the 'same_scale_x'/'same_scale_y' checkboxes for x/y axis scaling.
        """
        # If we haven't set a current_category, or no DF/traces loaded, just return
        if self.current_category is None:
            return

        # 1) Check how many events belong to self.current_category
        cat_indices = self.metadata_df.index[
            self.metadata_df["category"] == self.current_category
        ]
        if len(cat_indices) == 0:
            # e.g. show 'No traces in this category' or skip
            self.empty_category()
            return

        # 2) Clear old scale bars
        self.scalebartexts = []

        # 3) Prepare data for the grid: sets self.traces_to_display, self.lengths_to_display, etc.
        self.prepare_traces_to_display()

        # 4) Clear old subplots
        if not replot_only:
            self.clear_axes()

        # 5) Same-scale logic for Y
        if self.same_scale_checkbox.isChecked():
            self.set_same_scale_y()  # sets self.miny, self.maxy across all displayed traces

        # 6) Same-scale logic for X
        if self.same_scale_x_checkbox.isChecked():
            self.minx = 0
            lengths_to_display = [len(trace) for trace in self.traces_to_display]
            self.maxx = max(lengths_to_display, default=1)
            # Or if you prefer, do
            # self.maxx = max(len(trace) for trace in self.traces_to_display)
        else:
            self.minx = None
            self.maxx = None

        # 7) Create the subplots
        self.create_subplots(replot_only, scalebar=scalebar)

        # 8) Show how many are displayed vs. total
        self.shown_numbers()

        # 9) Optionally resize fonts
        self.resize_font(None)

        # 10) Force a re-draw
        self.canvas.draw()

    def prepare_traces_to_display(self):
        """
        Based on self.current_category, we gather row indices from self.metadata_df where df["category"] == self.current_category.
        Then we do page slicing based on self.current_page, self.sqrtnum_traces_to_show, etc.
        We store the waveforms in self.traces_to_display, also track their length in self.lengths_to_display if needed.
        We also create self.indices_to_display for referencing them in on_trace_click.
        """

        """
        if (
            not hasattr(self, "metadata_df")
            or self.metadata_df is None
            or not hasattr(self, "traces")
        ):
            self.warning("No data to display. Possibly not loaded or in memory.")
            return
        """

        # 1) Find the subset of row indices for the chosen category
        cat_indices = self.metadata_df.index[
            self.metadata_df["category"] == self.current_category
        ]
        cat_indices = cat_indices.to_list()  # convert to a Python list
        self.total_traces = len(cat_indices)

        page_size = self.sqrtnum_traces_to_show ** 2
        self.traceoffset = min(self.traceoffset, max(0, self.total_traces - 1))
        self.current_page = min(
            self.current_page,
            max(0, (self.total_traces - self.traceoffset - 1) // page_size),
        )

        # 3) page slicing
        ns = self.sqrtnum_traces_to_show
        lowind = self.current_page * (ns**2) + self.traceoffset
        highind = min(
            self.total_traces, (self.current_page + 1) * (ns**2) + self.traceoffset
        )
        # get indices of all traces in this category from the dataframe
        indices = self.metadata_df.index[
            self.metadata_df["category"] == self.current_category
        ]
        # get the indices of the traces to display
        indices_to_display = indices[lowind:highind]
        self.countcap = highind - lowind
        traces = self.parent.load_raw_traces(
            mode="selected", ids=[int(i) for i in indices_to_display],
            trace_source=self.trace_source,
        )
        display_pairs = [
            (int(i), traces[f"trace_{i}"])
            for i in indices_to_display if f"trace_{i}" in traces
        ]
        self.indices_to_display = [trace_id for trace_id, _ in display_pairs]
        self.traces_to_display = [trace for _, trace in display_pairs]
        self.countcap = len(display_pairs)

    def clear_axes(self):
        """
        Remove all old subplots from the axcontainer.
        """
        if len(self.axcontainer) > 0:
            for axarray in self.axcontainer:
                for ax in axarray:
                    if isinstance(ax, plt.Axes):
                        ax.remove()
        self.axcontainer = np.full(
            (self.sqrtnum_traces_to_show, self.sqrtnum_traces_to_show), None, dtype=object
        )

    def set_same_scale_y(self):
        """
        If same scale y is desired, we compute min and max across all displayed traces
        in self.traces_to_display.
        """
        if len(self.traces_to_display) == 0:
            return
        self.miny = min(np.min(trace) for trace in self.traces_to_display)
        self.maxy = max(np.max(trace) for trace in self.traces_to_display)

    def create_subplots(self, replot_only=False, scalebar=True):
        """
        Creates a grid of subplots (nx, ny), placing them in axcontainer.
        Then for each subplot, we call plot_trace() with the appropriate waveform,
        plus start/stop logic from the DataFrame if needed.
        """
        ns = self.sqrtnum_traces_to_show
        counter = 0

        if np.shape(self.axcontainer) != (ns, ns):
            self.clear_axes()

        # check if DNA_level checkbox is active
        if self.dna_level_checkbox.isChecked():
            dna_level = True
            # load DNA level
            hf_path = self.parent.hdf_filepath
            try:
                if hf_path and os.path.exists(hf_path):
                    # Read program attributes
                    with tb.open_file(hf_path, mode="r") as f:
                        if hasattr(f.root, "program_attributes"):
                            pa = f.root.program_attributes._v_attrs
                            if hasattr(pa, "xpeak_DNA"):
                                self.xpeak_DNA = pa.xpeak_DNA
                            elif hasattr(pa, "initial_xpeak_DNA"):
                                self.xpeak_DNA = pa.initial_xpeak_DNA
            except Exception as e:
                print(f"Error loading DNA level: {e}")
        else:
            dna_level = False

        for ny in range(ns):
            for nx in range(ns):
                ax = self.axcontainer[nx, ny]
                if counter < self.countcap:
                    if (replot_only and isinstance(ax, plt.Axes)
                            and ax.figure is self.fig and ax in self.fig.axes):
                        ax.clear()
                        ax.set_visible(True)
                        ax.set_xticks([])
                        ax.set_yticks([])
                    else:
                        ax = self.create_single_subplot(nx, ny)
                    trace_idx = self.indices_to_display[counter]
                    rawtrace = self.traces_to_display[counter]

                    # If you store start/stop in df, do:
                    start_idx = 0
                    stop_idx = len(rawtrace)
                    if (
                        "start_idx" in self.metadata_df.columns
                        and "stop_idx" in self.metadata_df.columns
                    ):
                        start_idx = self.metadata_df.at[trace_idx, "start_idx"]
                        stop_idx = self.metadata_df.at[trace_idx, "stop_idx"]

                    # Convert self.parent.selected to list of integers to avoid void type comparison issues
                    selected_indices = []
                    for idx in self.parent.selected:
                        try:
                            selected_indices.append(int(idx))
                        except (TypeError, ValueError):
                            pass

                    # highlight the spine if it's selected
                    spinecolor = int(trace_idx) in selected_indices

                    self.plot_trace(
                        ax,
                        rawtrace,
                        same_scale_x=self.same_scale_x_checkbox.isChecked(),
                        same_scale_y=self.same_scale_checkbox.isChecked(),
                        index=True,
                        indexnumber=trace_idx,
                        spinecolor=spinecolor,
                        scalebar=scalebar,
                    )
                    # check if the color peaks checkbox is active
                    cat = self.current_category
                    if cat != 11 and cat != 12:
                        if self.shade_duration_checkbox.isChecked():
                            self.shade_duration(rawtrace, trace_idx, ax)
                        if self.color_peaks_checkbox.isChecked() and hasattr(
                            self, "peak_df"
                        ):
                            self.color_peaks(rawtrace, trace_idx, ax)
                    if dna_level:
                        # plot a horizontal line at the DNA level
                        ax.axhline(
                            y=self.xpeak_DNA,
                            color="grey",
                            linestyle="--",
                            linewidth=1,
                        )
                        ax.axhline(
                            y=2 * self.xpeak_DNA,
                            color="grey",
                            linestyle="--",
                            linewidth=1,
                        )
                    counter += 1
                elif replot_only and isinstance(ax, plt.Axes):
                    # Important for partially filled final pages
                    ax.clear()
                    ax.set_visible(False)

    def shade_duration(self, rawtrace, trace_idx, ax):
        """
        Shade the duration of the event based on the peak_df.
        """
        # get the indices where trace_idx is present in the trace_id column in df

        left = self.metadata_df.at[trace_idx, "start"]
        right = self.metadata_df.at[trace_idx, "stop"]
        # check if left and right are numbers
        if (
            not isinstance(left, (int, float))
            or not isinstance(right, (int, float))
            or np.isnan(left)
            or np.isnan(right)
            or left == right
        ):
            return
        leftindex = int(left)
        rightindex = int(right)
        x_vals = np.arange(leftindex, rightindex + 1)
        y_vals = rawtrace[leftindex : rightindex + 1]
        if len(x_vals) > len(y_vals):
            x_vals = x_vals[: len(y_vals)]
        top_values = np.zeros(len(x_vals))
        ax.fill_between(
            x_vals,
            y_vals,
            top_values,
            color="lightgrey",
            alpha=0.4,
        )

    def color_peaks(self, rawtrace, trace_idx, ax):
        """
        Color the peaks in the trace based on the peak_df.
        """
        # get the indices where trace_idx is present in the trace_id column in df
        trace_mask = self.peak_df["trace_id"] == trace_idx
        trace_mask &= peaks.peak_dataset_mask(
            self.peak_df, getattr(self, "trace_source", "Raw traces")
        )
        bigaussian_mask = peaks.bigaussian_status_mask(self.peak_df)
        bigaussian_indices = self.peak_df.index[trace_mask & bigaussian_mask]
        peak_indices = self.peak_df.index[trace_mask & ~bigaussian_mask]
        if len(bigaussian_indices):
            self.color_bigaussian_peaks(trace_idx, bigaussian_indices, ax)
        colors = peaks.peak_colors(len(peak_indices))
        for i, p in enumerate(peak_indices):
            left = self.peak_df.at[p, "l_index_abs"]
            right = self.peak_df.at[p, "r_index_abs"]
            if pd.isna(left) or pd.isna(right) or not np.isfinite([left, right]).all():
                continue
            leftindex, rightindex = int(left), int(right)
            # Get the values at the left and right indices
            # check that values are within bounds
            if leftindex < 0 or rightindex >= len(rawtrace) or rightindex <= leftindex:
                continue
            y_left = rawtrace[leftindex]
            y_right = rawtrace[rightindex]

            # Create the linear interpolation
            x_vals = np.arange(leftindex, rightindex + 1)
            interp_values = np.interp(
                x_vals, [leftindex, rightindex], [y_left, y_right]
            )
            if len(interp_values) != len(rawtrace[leftindex : rightindex + 1]):
                print("Error with plotting peaks for trace ", trace_idx)
                continue
            # Color the region below the interpolation line
            ax.fill_between(
                x_vals,
                rawtrace[leftindex : rightindex + 1],
                interp_values,
                where=(rawtrace[leftindex : rightindex + 1] < interp_values),
                color=colors[i],
            )

    def color_bigaussian_peaks(self, trace_idx, peak_indices, ax):
        """Draw the saved bi-Gaussian fit using the same layers as Tab 4."""
        if not getattr(self, "peak_plot_slope", False):
            return
        fit_df = getattr(self, "peak_fit_df", pd.DataFrame())
        if fit_df.empty:
            return
        fit_rows = fit_df[
            (fit_df["trace_id"] == trace_idx)
            & peaks.peak_dataset_mask(
                fit_df, getattr(self, "trace_source", "Raw traces")
            )
        ]
        if fit_rows.empty:
            return
        fit_row = fit_rows.iloc[-1]
        peak_rows = self.peak_df.loc[peak_indices]
        successful = peak_rows[peak_rows["fit_status"] == "success"]
        display_x = np.arange(
            int(fit_row["core_start"]), int(fit_row["core_end"]) + 1,
            dtype=float,
        )
        baseline = (
            float(fit_row["baseline_slope"]) * display_x
            + float(fit_row["baseline_intercept"])
        )
        reconstructed = baseline.copy()
        sign = -1.0 if fit_row.get("polarity", "down") == "down" else 1.0
        colors = peaks.peak_colors(len(successful))

        for (_, peak), color in zip(successful.iterrows(), colors):
            center = float(peak["fit_center"])
            sigma = np.where(
                display_x < center,
                float(peak["fit_sigma_left"]),
                float(peak["fit_sigma_right"]),
            )
            component = (
                sign
                * float(peak["fit_amplitude"])
                * np.exp(-0.5 * ((display_x - center) / sigma) ** 2)
            )
            left, right = peaks.bigaussian_display_bounds(peak, fit_row)
            mask = (display_x >= left) & (display_x <= right)
            reconstructed += component
            ax.fill_between(
                display_x[mask], baseline[mask],
                (baseline + component)[mask], color=color,
            )

        ax.plot(display_x, baseline, "b--", linewidth=2)
        if len(successful):
            ax.plot(display_x, reconstructed, color="red", linewidth=2)

    def create_single_subplot(self, nx, ny):
        """
        Creates one sub-Axes using inset_axes, positions it in a grid.
        Returns the new Axes object. We store it in self.axcontainer[nx, ny].
        """
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes

        xoffset = 0
        width_height = "100%"
        ax = inset_axes(
            self.ax0,
            width=width_height,
            height=width_height,
            loc="center",
            bbox_to_anchor=(
                0.94 / self.sqrtnum_traces_to_show * nx + nx * 0.02 + xoffset,
                1 - (0.95 / self.sqrtnum_traces_to_show * (ny + 1) + ny * 0.01),
                0.94 / self.sqrtnum_traces_to_show,
                0.95 / self.sqrtnum_traces_to_show,
            ),
            bbox_transform=self.ax0.transAxes,
            borderpad=0,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        self.axcontainer[nx, ny] = ax
        return ax

    def plot_trace(
        self,
        ax,
        rawtrace,
        same_scale_x=False,
        same_scale_y=False,
        index=False,
        indexnumber=None,
        spinecolor=True,
        scalebar=True,
        maxx=0,
        forexportfactor=1,
    ):
        """
        Actually draws a single trace in one sub-Axes.
        If the user wants 'same_scale_x', we compute an x-limits based on self.maxx.
        If 'same_scale_y', we've precomputed self.miny, self.maxy.
        """
        # handle x-limits
        if maxx == 0:
            # e.g. self.maxx might be from lengths of displayed traces
            self.maxx = max(len(rawtrace) for rawtrace in self.traces_to_display)

        if not same_scale_y:
            # local scale
            self.miny = np.min(rawtrace)
            self.maxy = np.max(rawtrace)

        padding_remove = int(self.padding_textbox.text())
        if (2 * padding_remove) > len(rawtrace):
            self.warning("point removal too large for event. Please reduce padding.")

        # slice + pad
        rawtrace_cut = rawtrace[padding_remove : len(rawtrace) - padding_remove]

        x = np.arange(len(rawtrace))
        xcut = x[padding_remove : len(rawtrace) - padding_remove]

        ax.plot(xcut, rawtrace_cut, color="black")
        ax.set_ylim(
            np.abs(self.miny * 1.05) * np.sign(self.miny) * forexportfactor,
            np.abs(self.maxy * 1.05) * np.sign(self.maxy),
        )

        if len(xcut) > 0:
            if same_scale_x:
                # e.g. we define offset = (self.maxx - len(rawtrace)) / 2
                offset = (self.maxx - len(rawtrace)) / 2
                x0 = padding_remove - 50 - offset
                x1 = self.maxx + 50 - padding_remove - offset
            else:
                x0 = xcut[0] - 50
                x1 = xcut[-1] + 50
            ax.set_xlim(x0, x1)

        # optional scalebar
        if scalebar:
            textx, texty = misc.get_plot_scale_bar(
                rawtrace_cut,
                ax,
                Y0_float=0.9,
                X0_float=0.15,
                xlabel_offset=0.01,
                ylabel_offset=0.015,
                return_annotations=True,
                customx=xcut,
                ylims=[self.miny, self.maxy],
            )
            self.scalebartexts.append(textx)
            self.scalebartexts.append(texty)

        if index:
            # get current normal text size
            t = ax.text(
                0.5,
                0.92,
                str(indexnumber),
                horizontalalignment="center",
                verticalalignment="center",
                transform=ax.transAxes,
                # change size,
            )
            self.texts.append(t)

        # color the spines if selected
        if spinecolor:
            for spine in ax.spines.values():
                spine.set_edgecolor("red")
                spine.set_linewidth(2)
                spine.set_linestyle("-")
        else:
            for spine in ax.spines.values():
                spine.set_edgecolor("white")

    def update_spine_color(self, nx, ny, color):
        """
        Called by on_trace_click to show "red" or "white" spines
        based on whether a trace is selected.
        """
        ax = self.axcontainer[nx, ny]
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2 if color == "red" else 1)
        self.canvas.draw_idle()

    def save_fig(self, event):
        dialog = misc.SaveFigureDialog(
            self, self.indices_to_display, self.parent.selected
        )
        if dialog.exec():
            print("File saved.")

    def run_peak_detection(self, event):
        dialog = peaks.PeakAnalysisDialog(self)
        result = dialog.exec()
        if result == QDialog.DialogCode.Accepted:
            print("Peak detection done.")
            # Always enable the overlay after a successful run. Explicitly
            # redraw even if it was already checked and emitted no state change.
            self.color_peaks_checkbox.setChecked(True)
            self.display_traces()

    def load_peaks(self, event=None):
        # open dialog which has a button for every dataframe that exists in
        # the peak folder in the hdf file
        dialog = peaks.LoadPeaksDialog(self)
        x = dialog.run(peakbutton=True)
        if x == "Load2" or x == "Load1":
            # Enable the peak checkbox and retrigger display
            self.color_peaks_checkbox.setChecked(True)
            self.display_traces()
            if x == "Load2":
                dialog.exec()

    def show_recalculation_dialog(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Recalculate peaks/metadata")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(f"Event source: {self.trace_source}"))
        metadata_check = QCheckBox("Metadata: mean/peak current and ECD")
        metadata_check.setChecked(True)
        layout.addWidget(metadata_check)
        peak_check = QCheckBox("Peaks: minimum positions, heights and integrals")
        has_peaks = getattr(self, "peak_df", None) is not None and not self.peak_df.empty
        peak_check.setEnabled(has_peaks)
        peak_check.setChecked(has_peaks)
        layout.addWidget(peak_check)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        run_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        run_button.setText("Recalculate")
        for check in (metadata_check, peak_check):
            check.toggled.connect(lambda: run_button.setEnabled(
                metadata_check.isChecked() or peak_check.isChecked()
            ))
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.recalculate(metadata_check.isChecked(), peak_check.isChecked())

    def recalculate(self, metadata=True, peak_values=True):
        """Recalculate the selected values with one temporary event load."""
        if not metadata and not peak_values:
            return False
        if peak_values and (getattr(self, "peak_df", None) is None or self.peak_df.empty):
            self.warning("Load a peak analysis before recalculating peaks.")
            return False
        metadata_df = self.metadata_df.copy()
        peak_df = peaks.normalize_peak_df(self.peak_df, metadata_df) if peak_values else None
        updated_peak_indices = []
        indices = metadata_df.index[~metadata_df["category"].isin([11, 12])].tolist()
        if peak_values:
            source_mask = (peaks.peak_dataset_mask(peak_df, self.trace_source)
                           & ~peaks.bigaussian_status_mask(peak_df))
            if not metadata:
                peak_ids = set(peak_df.loc[source_mask, "trace_id"])
                indices = [i for i in indices if i in peak_ids]
        progress = QProgressDialog("Loading all events ...", "Cancel", 0, max(1, len(indices)), self)
        progress.setWindowTitle("Recalculating")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()
        QApplication.processEvents()
        try:
            traces = self.parent.load_raw_traces(
                mode="selected", ids=[int(i) for i in indices], trace_source=self.trace_source,
            )
            values = "metadata and peaks" if metadata and peak_values else (
                "metadata" if metadata else "peak positions and integrals"
            )
            progress.setLabelText(f"Recalculating {values} ...")
            for n, i in enumerate(indices):
                QApplication.processEvents()
                if progress.wasCanceled():
                    return False
                trace = traces.get(f"trace_{i}")
                if trace is None:
                    continue
                if metadata:
                    start, end = metadata_df.at[i, "start"], metadata_df.at[i, "stop"]
                    if pd.notna(start) and pd.notna(end):
                        start, end = int(start), int(end)
                        cut_trace = trace[start:end]
                        mean_ = cut_trace.mean()
                        metadata_df.at[i, "Mean event current (nA)"] = mean_
                        metadata_df.at[i, "Peak current value (nA)"] = cut_trace.min()
                        metadata_df.at[i, "Event charge deficit (fC)"] = misc.charge_deficit_fC(
                            mean_, end - start, self.parent.sample_rate_khz
                        )
                if peak_values:
                    peak_idx = peak_df.index[(peak_df["trace_id"] == i) & source_mask]
                    for pid in peak_idx:
                        updated_peak_indices.append(pid)
                        left = peak_df.at[pid, "l_index_abs"]
                        right = peak_df.at[pid, "r_index_abs"]
                        if pd.isna(left) or pd.isna(right) or not np.isfinite([left, right]).all():
                            peak_df.loc[pid, ["peak_heights", "peak_position_abs", "integral (fC)"]] = np.nan
                            continue
                        left, right = int(left), int(right)
                        if right < left:
                            left, right = right, left
                        li = max(0, min(left, len(trace)))
                        ri = max(0, min(right, len(trace)))
                        if ri <= li:
                            peak_df.loc[pid, ["peak_heights", "peak_position_abs", "integral (fC)"]] = np.nan
                            continue
                        ycut = trace[li:ri]
                        local_min_idx = int(np.argmin(ycut))
                        peak_df.at[pid, "peak_heights"] = abs(-float(np.min(ycut)))
                        peak_df.at[pid, "peak_position_abs"] = local_min_idx + li
                        if "peak_position_updated" in peak_df:
                            peak_df.loc[pid, "peak_position_updated"] = local_min_idx + li
                        peak_df.at[pid, "integral (fC)"] = abs(misc.calc_integral(
                            ycut, misc.us_per_sample(self.parent.sample_rate_khz)
                        ))
                        peak_df.at[pid, "Dataset"] = self.trace_source
                progress.setValue(n + 1)
            if progress.wasCanceled():
                return False
            if peak_values:
                self.peak_df = peaks.sync_relative_peak_coordinates(
                    peak_df, metadata_df, peak_df.index.isin(updated_peak_indices)
                )
            if metadata:
                self.metadata_df = metadata_df
        except (OSError, ValueError, TypeError, KeyError, tb.NoSuchNodeError, tb.HDF5ExtError) as exc:
            self.warning(f"Could not recalculate events: {exc}")
            return False
        finally:
            progress.close()
        self.display_traces()
        return True

    def save_traces_to_file(
        self,
        filename,
        dpi,
        indices,
        same_scale_x,
        same_scale_y,
        scalebar0,
        show_event_id,
        stretching_factor,
        textsizefactor=1.25,
    ):
        """
        Export the requested event IDs from the active source to a figure.
        """
        progress = QProgressDialog(
            "Loading selected events ...",
            "Cancel",
            0,
            2,
            self,
        )
        progress.setMinimumDuration(0)
        progress.show()
        QApplication.processEvents()
        traces = self.parent.load_raw_traces(
            mode="selected", ids=[int(i) for i in indices],
            trace_source=self.trace_source,
        )
        progress.setValue(1)
        progress.setLabelText("Preparing figure ...")
        num_plots = len(indices)
        grid_size = ceil(num_plots**0.5)

        # Create the figure for saving
        fig, axes = plt.subplots(
            grid_size, grid_size, figsize=(8 * stretching_factor, 8), squeeze=False
        )
        axes = axes.flatten()

        for idx, trace_index in enumerate(indices):
            ax = axes[idx]

            trace_key = f"trace_{trace_index}"
            if trace_key not in traces:
                print(f"Skipping missing trace index {trace_index}")
                continue
            rawtrace = traces[trace_key]

            # 3) Decide if we show scalebar
            # if same_scale_x and same_scale_y and idx != 0, we skip scalebar, else we keep scalebar0
            if same_scale_x and same_scale_y and idx != 0:
                scalebar = False
            else:
                scalebar = scalebar0

            # 4) Plot the trace using your existing logic (like the one in plot_trace).
            #    We'll define a small inline approach here or re-use a local method:
            self.plot_trace(
                ax,
                rawtrace,
                same_scale_x=same_scale_x,
                same_scale_y=same_scale_y,
                index=show_event_id,
                indexnumber=trace_index,
                spinecolor=False,
                scalebar=scalebar,
                forexportfactor=1.25,
            )
            if textsizefactor > 1:
                self.resize_font(None, textsizefactor)

            ax.set_xticks([])
            ax.set_yticks([])
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(filename, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        progress.setValue(2)
        progress.close()
        print(f"Saved figure to {filename}")

    def on_exit(self):
        """
        Called when the user switches away from Tab2.
        1) Save the DataFrame to HDF.
        2) Possibly prompt if there's an unsaved t-SNE in memory, etc.
        """
        hf_path = self.parent.hdf_filepath
        if not hf_path:
            self.warning("No HDF path. Skipping exit_tab save.")
            return
        # delete checkboxes
        return self.parent.save_hdf()

    def warning(self, msg):
        """Wrapper to display warning messages."""
        print("Warning:", msg)
        if hasattr(self.parent, "show_warning"):
            self.parent.show_warning(msg)
        else:
            from PyQt6.QtWidgets import QMessageBox

            QMessageBox.warning(None, "Warning", msg)

    def call_tracewindow(self, traceindex):
        if not self.parent.tab4active:
            self.parent.init_tab4(traceindex, 2)
            # switch to the tab
            self.parent.tab_widget.setCurrentIndex(4)
            self.parent.plot4.re_init(traceindex, 2, initial_init=True)
        else:
            # switch to tab 4
            self.parent.tab_widget.setCurrentIndex(4)
            self.parent.plot4.re_init(traceindex, 2, initial_init=True)
