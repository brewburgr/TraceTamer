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
)
from PyQt6.QtGui import QFont

import sys

# import ipdb
# def debug_on_error(type, value, traceback):
#    ipdb.post_mortem(traceback)


# sys.excepthook = debug_on_error
# add the path to the sys.path
sys.path.append("../FTV")
from PyQt6 import QtCore
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
import matplotlib.text as mtext
import threading
import warnings
import misc


class TraceVisualizer(FigureCanvas):
    """A class to visualize traces and low-dimensional embeddings
    with interactive controls."""

    def __init__(self, parent=None):
        self.initiated = False
        self.selected = []
        self.ctrl_is_pressed = False
        self.shift_is_pressed = False
        self.parent = parent

        plt.close("all")
        self.fig, self.ax = plt.subplots(1, 2)
        plt.rcParams["svg.fonttype"] = "none"
        self.fig.canvas.mpl_disconnect(self.fig.canvas.manager.key_press_handler_id)
        super().__init__(self.fig)

        # Adjust subplot positions to keep the same layout
        self.ax[0].set_position([0.15, 0.1, 0.45, 0.8])
        self.ax[1].set_position([0.63, 0.1, 0.35, 0.5])
        self.fig.set_dpi(30)

        self.buttons = []
        self.scatterplots = []
        self.connect_events()
        self.start_point = (0, 0)
        self.is_dragging = False

        # Default axes
        self.labeldim2 = "Mean event current (nA)"  # changed to user's default
        self.labeldim1 = "Event duration (us)"  # changed to user's default
        self.markers = []
        self.zoomactive = False
        self.checkboxes = []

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
        ]
        self.symbols = ["o", "^", "s", "o", "v", "D", "*", "^", "p", "o", "h", "o"]
        self.nonremovable_categories = []

        # Focus
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setFocus()
        self.textbox_active = False

        # Instead of checking self.parent.shared_dict["processed"],
        # we might check if the HDF is processed in program_attributes or if a DataFrame is present
        if self.parent.hdf_filepath and self.is_data_processed():
            # load data, set up everything
            self.initial_init()
        else:
            self.warning("Please process data first")
            self.initiated = False

    ###############################
    # General init and data loading
    ###############################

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

    def initial_init(self):
        """
        Previously called 'init2()'.
        Loads the DataFrame, sets up the checkboxes from program_attributes/active_categories,
        initializes any default axes (like 'Event duration (s)' and 'Mean event current (nA)'),
        calls update_scatterface().
        """
        # 1) Load the DataFrame from HDF
        self.df = self.parent.load_metadata_df()
        self.traces = self.parent.load_processed_traces()
        if self.df is None or len(self.df) == 0:
            self.warning("No valid metadata found; cannot initialize Tab2.")
            self.initiated = False
            return

        # 2) Prepare checkboxes (based on HDF active_categories)
        if self.labeldim1 in self.df.columns and self.labeldim2 in self.df.columns:
            self.dataset_lowdim1 = self.df[self.labeldim1].values
            self.dataset_lowdim2 = self.df[self.labeldim2].values
        else:
            self.warning("Default dims not found in DF for initial_init.")
            self.dataset_lowdim1 = np.zeros(len(self.traces))
            self.dataset_lowdim2 = np.zeros(len(self.traces))
        self.setup_interactive_controls()
        self.init_checkboxes()

        # 4) Setup the scatter plots, etc.
        self.setup_plots()
        self.update_scatterface()

        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setFocus()

        self.fig.canvas.draw_idle()
        self.initiated = True
        # self.warning("Tab2 initial_init complete.")

    def re_init(self):
        """
        Called each time we switch BACK to tab2.
        Re-load the DataFrame from HDF, re-check active categories,
        re-plot accordingly.
        """
        if not self.parent.hdf_filepath or not os.path.exists(self.parent.hdf_filepath):
            self.warning("No HDF found for re_init.")
            return
        self.df = self.parent.load_metadata_df()
        if self.df is None:
            self.warning("No DF found in re_init.")
            return
        self.traces = self.parent.load_processed_traces()
        self.init_checkboxes()

        self.init_comboboxes()

        # re-draw with the current labeldim1/2
        if self.labeldim1 in self.df.columns and self.labeldim2 in self.df.columns:
            self.dataset_lowdim1 = self.df[self.labeldim1].values
            self.dataset_lowdim2 = self.df[self.labeldim2].values
        else:
            self.warning("Default dims not found in DF for re_init.")
            # fallback or just skip

        # update scatter with new DF
        self.update_scatterface()
        print("re_init done for Tab2.")

    def init_comboboxes(self, setlabels=True, post_tsne=False):
        """
        Gathers numeric columns from self.df for low-dimensional plotting axes,
        excluding 'start', 'stop', and 'fulllength' columns. Other numeric
        columns like 'category' remain, so they can be plotted if desired.
        """
        if not hasattr(self, "df") or self.df is None:
            self.warning("No DataFrame loaded. Cannot initialize lowdims list.")
            return
        # Columns to exclude from the numeric list
        exclude_cols = {"start", "stop", "fulllength"}  # can adjust if needed
        # Find numeric columns
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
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

        self.combodim1.clear()
        self.combodim2.clear()
        self.combodim1.addItems(lowdims)
        self.combodim2.addItems(lowdims)
        self.combodim1.setCurrentIndex(lowdims.index(self.labeldim1))
        self.combodim2.setCurrentIndex(lowdims.index(self.labeldim2))

    ###############################
    # Init and Setup UI
    ###############################

    def init_checkboxes(self):
        """
        Formerly standard_checkboxes(), but now we read the active/inactive
        categories from HDF attributes in program_attributes/active_categories.
        We create a checkbox for each category we find, setting its label
        and 'checked' status from HDF.
        """
        self.checkboxes = []
        cat_list = self.parent.get_categories()
        if cat_list is None:
            self.warning("No categories found in HDF.")
        for [cat_id, disp_name, is_active] in cat_list:
            self.create_checkbox(
                n=cat_id,
                checked=is_active,
                label=disp_name,
                update_positions_replot=False,
            )
        # now update positions
        self.update_positions()
        self.fig.canvas.draw_idle()

    def create_checkbox(
        self, label=None, n=None, checked=True, update_positions_replot=True
    ):
        """
        Create a checkbox for a category with integer code n.
        Stores it in self.checkboxes in ascending order of n.
        Then calls update_positions() to place them.

        We keep misc.increase_checkboxsize(box) for resizing the checkbox,
        but remove old step-by-step insertion logic and calls to resize_font/draw_idle.
        """
        if n is None:
            n = self.n  # fallback if user didn't provide n
        # Check if this category n already exists
        for cat_code, _ in self.checkboxes:
            if cat_code == n:
                print(f"Checkbox for category {n} already exists.")
                return

        # Build the label if not provided
        if label is None:
            label = str(n)
        full_label = f"{n}: {label}" if not label.startswith(str(n)) else label

        # write to HDF as active category
        hf_path = self.parent.hdf_filepath
        with tb.open_file(hf_path, mode="r+") as f:
            catgrp = f.root.program_attributes.active_categories
            # check if the category already exists, raise warning
            if f"cat_{n}" not in catgrp:
                cat_subgroup = f.create_group(catgrp, f"cat_{n}", f"Category {n}")
                cat_subgroup._v_attrs.active = True
                cat_subgroup._v_attrs.display_name = full_label

        # Create the CheckButtons in some temporary axes
        # We'll position them properly in update_positions
        axbox = self.fig.add_axes([0, 0, 0.001, 0.001])  # small dummy position

        box = widgets.CheckButtons(axbox, [full_label], [checked])

        # Hook up the click handler
        box.on_clicked(self.checkbox_handler)

        # Insert into self.checkboxes, keeping them sorted by n
        self.checkboxes.append((n, box))
        self.checkboxes.sort(key=lambda x: x[0])

        # Apply the (requested) increase_checkboxsize
        misc.increase_checkboxsize(box)

        # Finally, re-position all checkboxes
        if update_positions_replot:
            self.update_positions()
            self.fig.canvas.draw_idle()

    def update_positions(self):
        """
        Update positions of checkboxes and their markers.
        Also update each checkbox label to show the current count of items in that category,
        e.g. "0: Unassigned (n=123)".
        """
        from matplotlib.markers import MarkerStyle

        self.markers.clear()

        for i, (cat_id, box) in enumerate(self.checkboxes):
            # Decide whether we place them in one column or two
            if i >= 5:
                x_extra = 0.2
                i2 = i - 5
            else:
                x_extra = 0
                i2 = i

            # Position the checkbox
            box.ax.set_position([0.61 + x_extra, 0.85 - i2 * 0.05, 0.18, 0.04])

            # Place the category's colored marker next to it
            marker_style = MarkerStyle(marker=self.symbols[cat_id])
            marker = plt.Line2D(
                [0.645 + x_extra],
                [0.85 - i2 * 0.05 + 0.022],
                linestyle="None",
                marker=marker_style,
                markersize=20,
                color=self.colors[cat_id],
                transform=self.fig.transFigure,
            )
            self.fig.add_artist(marker)
            self.markers.insert(i, marker)
        cat_list = self.parent.get_categories()
        counter = 0
        if hasattr(self, "df"):
            for [cat_id, disp_name, is_active] in cat_list:
                # For the label, we show "(n= <count>)"
                # We'll do a quick count from self.df for each category
                # e.g. number of rows where df["category"] == cat_id
                if len(self.checkboxes) < counter - 1:
                    return
                cat_id2, box = self.checkboxes[counter]
                # check that cat_id and cat_id2 are the same
                if cat_id != cat_id2:
                    self.warning(f"Category mismatch: {cat_id} vs {cat_id2}")
                    return
                # count how many events are in that category
                cat_count = (self.df["category"] == cat_id).sum()
                current_label = box.labels[0].get_text().split(" (n=")[0]
                newlabel = f"{current_label} (n={cat_count})"
                box.labels[0].set_text(newlabel)
                counter += 1
                #add attribute length to the HDF
                #hf_path = self.parent.hdf_filepath
                #with tb.open_file(hf_path, mode="r+") as f:
                #    catgrp = f.root.program_attributes.active_categories
                #   cat_subgroup = catgrp._f_get_child(f"cat_{cat_id}")
                #    cat_subgroup._v_attrs.length = cat_count
        else:
            # No DataFrame? Just keep the original label
            pass
        self.resize_font(None)
        self.fig.canvas.draw_idle()

    def checkbox_handler(self, label):
        """
        Called when a user toggles a checkbox for category cat_id.
        We'll read the status of each checkbox and set/unset active in HDF or memory.
        Then we call update_scatterface() to re-draw the scatter.
        """
        # We'll do a simple approach: for each cat_id, if the box is checked => active, else inactive
        hf_path = self.parent.hdf_filepath
        with tb.open_file(hf_path, mode="r+") as f:
            catgrp = f.root.program_attributes.active_categories
            for cat_id, box in self.checkboxes:
                checked = box.get_status()[0]
                # Find the subgroup for this category
                cat_subgroup = catgrp._f_get_child(f"cat_{cat_id}")
                if checked:
                    cat_subgroup._v_attrs.active = True
                else:
                    cat_subgroup._v_attrs.active = False

        # Re-draw with updated active categories
        self.update_scatterface()
        self.fig.canvas.draw_idle()

    def setup_plots(self):
        """
        Sets up initial plots, including the main scatter plot (left)
        and the "Selected traces" panel (right). This version no longer
        references self.parent.shared_dict and omits storing widgets in self.buttons.
        """
        # Title for the 2D scatter
        # If you want to show the number of traces, do so from your DataFrame or an HDF attribute
        num_traces = 0
        if hasattr(self, "df") and self.df is not None:
            num_traces = len(self.df)
        self.ax[0].set_title(
            f"2 dimensional representation of all traces (n={num_traces})"
        )

        # Spacing and label
        self.ax[0].yaxis.labelpad = 0.1
        self.ax[0].xaxis.labelpad = 0.2
        self.ax[0].set_xlabel("t-SNE 1")
        self.ax[0].set_ylabel("t-SNE 2")

        # Right panel for selected traces
        self.ax[1].set_title("Selected traces")
        self.ax[1].set_xticks([])
        self.ax[1].set_ylabel("DNA Level")

        # If you have a separate method for updating the right panel, call it
        self.update_trace()

        # Lasso selector for the main scatter
        from matplotlib.widgets import LassoSelector, RectangleSelector

        self.lasso = LassoSelector(self.ax[0], self.onselect)

        # Rectangle zoom
        self.rectzoom = RectangleSelector(
            self.ax[0],
            self.on_select_rect,
            useblit=True,
            button=[1],
            minspanx=5,
            minspany=5,
            spancoords="pixels",
            interactive=False,
        )
        self.rectzoom.set_active(False)
        # If you do dynamic font resizing, call it once here
        self.resize_font(None)

    def setup_interactive_controls(self):
        """
        Creates comboboxes for dimension selection, plus the small
        zoom/pan/t-SNE widgets. We keep the same layout, but remove calls
        to self.buttons.append(...).
        """
        import matplotlib.widgets as widgets
        from PyQt6.QtWidgets import QComboBox

        # 1) Dimension + preprocessed comboboxes
        self.combodim1 = QComboBox(self)
        self.combodim1.show()
        self.combodim1.currentIndexChanged.connect(
            lambda x: self.on_combobox1_changed()
        )

        self.combodim2 = QComboBox(self)
        self.combodim2.show()
        self.combodim2.currentIndexChanged.connect(
            lambda x: self.on_combobox2_changed()
        )
        self.init_comboboxes()
        """
        self.combodim3 = QComboBox(self)
        #get different kinds of processed traces
        self.combodim3.addItems(self.lowdims)
        self.combodim3.show()
        self.combodim3.currentIndexChanged.connect(self.on_combobox2_changed)
        """
        self.update_combobox_geometry(self.combodim2, 0.18, 0.08, 0.15, 0.03)
        self.update_combobox_geometry(self.combodim1, 0.5, 1.1, 0.15, 0.03)

        # Possibly set default axis labels
        self.init_comboboxes(setlabels=True)

        # 4) Toggle selection / rectangle zoom
        axselectiontoggle = self.fig.add_axes([0.01, 0.85, 0.08, 0.1])
        self.btn_selectiontoggle = widgets.Button(
            axselectiontoggle, "Switch to\nrectangle zoom \n(t)"
        )
        self.btn_selectiontoggle.on_clicked(self.toggle_selection)
        self.buttons.append(self.btn_selectiontoggle)

        # Zoom / Reset
        yzoom = 0.7
        axresetview = self.fig.add_axes([0.01, yzoom + 0.075, 0.08, 0.04])
        btn_resetview = widgets.Button(axresetview, "Reset view (r)")
        btn_resetview.on_clicked(lambda x: self.set_axes())
        self.buttons.append(btn_resetview)

        # small zoom in/out
        axzoomin = self.fig.add_axes([0.07, yzoom, 0.025, 0.04])
        btn_zoomin = widgets.Button(axzoomin, "(+)")
        btn_zoomin.on_clicked(lambda x: misc.zoom_in_both(self.ax[0]))
        self.buttons.append(btn_zoomin)

        axzoomout = self.fig.add_axes([0.01, yzoom, 0.025, 0.04])
        btn_zoomout = widgets.Button(axzoomout, "(-)")
        btn_zoomout.on_clicked(lambda x: misc.zoom_out_both(self.ax[0]))
        self.buttons.append(btn_zoomout)

        # Zoom label
        self.zoomtext = self.fig.text(
            0.04, yzoom + 0.01, "Zoom", ha="left", va="bottom"
        )

        # Pan
        axpanleft = self.fig.add_axes([0.01, yzoom - 0.1, 0.035, 0.04])
        btn_panleft = widgets.Button(axpanleft, "Pan(<-)")
        btn_panleft.on_clicked(lambda x: misc.pan_left(self.ax[0]))
        self.buttons.append(btn_panleft)

        axpanright = self.fig.add_axes([0.05, yzoom - 0.1, 0.035, 0.04])
        btn_panright = widgets.Button(axpanright, "Pan(->)")
        btn_panright.on_clicked(lambda x: misc.pan_right(self.ax[0]))
        self.buttons.append(btn_panright)

        axpanup = self.fig.add_axes([0.03, yzoom - 0.05, 0.035, 0.04])
        btn_panup = widgets.Button(axpanup, "Pan(^)")
        btn_panup.on_clicked(lambda x: misc.pan_up(self.ax[0]))
        self.buttons.append(btn_panup)

        axpandown = self.fig.add_axes([0.03, yzoom - 0.15, 0.035, 0.04])
        btn_pandown = widgets.Button(axpandown, "Pan(v)")
        btn_pandown.on_clicked(lambda x: misc.pan_down(self.ax[0]))
        self.buttons.append(btn_pandown)

        # 5) Run t-SNE
        y0 = 0.33
        axrun = self.fig.add_axes([0.01, y0, 0.08, 0.04])
        btn_run_tsne = widgets.Button(axrun, "Run t-SNE")
        btn_run_tsne.on_clicked(lambda x: self.run_tsne())
        self.buttons.append(btn_run_tsne)

        ax_select = self.fig.add_axes(
            [0.01, y0 + 0.1, 0.08, 0.07]
        )  # small dummy position
        full_label = "t-SNE (only\nselected\ncategories)"
        self.selected_only = widgets.CheckButtons(ax_select, [full_label], [False])
        misc.increase_checkboxsize(self.selected_only)

        # 6) Reset categories
        # axreset = self.fig.add_axes([0.7, 0.93, 0.08, 0.04])
        # btn_reset = widgets.Button(axreset, "Reset categories")
        # btn_reset.on_clicked(self.resetcats)

        # 7) t-SNE parameters
        axlr = self.fig.add_axes([0.01, y0 - 0.1, 0.08, 0.04])
        axee = self.fig.add_axes([0.01, y0 - 0.2, 0.08, 0.04])
        axper = self.fig.add_axes([0.01, y0 - 0.3, 0.08, 0.04])
        axplotspeedup = self.fig.add_axes([0.75, 0.02, 0.08, 0.04])

        self.lrtext = self.fig.text(
            0.01, y0 - 0.05, "Learning rate", ha="left", va="bottom"
        )
        self.eetext = self.fig.text(
            0.01, y0 - 0.15, "Early exaggeration", ha="left", va="bottom"
        )
        self.pertext = self.fig.text(
            0.01, y0 - 0.25, "Perplexity", ha="left", va="bottom"
        )
        self.plotspeeduptext = self.fig.text(
            0.63,
            0.02,
            "Plot speedup factor \n(decreases resolution)",
            ha="left",
            va="bottom",
        )
        # self.dim2text = self.fig.text(0.15, 0.98, "y-axis", ha="left", va="top")
        # self.dim1text = self.fig.text(0.42, 0.02, "x-axis", ha="left", va="bottom")

        # 8) t-SNE text boxes
        self.lrbox = widgets.TextBox(axlr, "", initial="0.1")
        self.eebox = widgets.TextBox(axee, "", initial="10")
        self.perbox = widgets.TextBox(axper, "", initial="30")
        self.plotspeedupbox = widgets.TextBox(axplotspeedup, "", initial="10")

        # Connect focus/unfocus events
        self.lrbox.on_text_change(self.on_textbox_focus)
        self.lrbox.on_submit(self.on_textbox_unfocus)
        self.eebox.on_text_change(self.on_textbox_focus)
        self.eebox.on_submit(self.on_textbox_unfocus)
        self.perbox.on_text_change(self.on_textbox_focus)
        self.perbox.on_submit(self.on_textbox_unfocus)
        self.plotspeedupbox.on_text_change(self.on_textbox_focus)
        self.plotspeedupbox.on_submit(self.on_textbox_unfocus)

        # End of setup_interactive_controls
        # If you want to do a single draw here, you can:
        # self.fig.canvas.draw_idle()

    ###############################
    # Comboboxes
    ###############################

    def update_combobox_geometry(self, box, x_rel, y_rel, width_rel, height_rel):
        """
        Positions the QComboBox 'box' relative to the figure or canvas size.
        Typically called in resize_font, or a resize_event,
        so the combos reposition when the window changes size.
        """
        # If using a PyQt widget-based approach, self.width()/self.height()
        # might be the canvas size, not the entire window. Adjust to your needs.
        bbox = self.fig.bbox
        canvas_width, canvas_height = bbox.width, bbox.height
        factor = 6
        canvas_width *= factor
        canvas_height *= factor
        combo_width = int(canvas_width * width_rel)
        combo_height = int(canvas_height * height_rel)
        combo_x = int(canvas_width * x_rel)
        combo_y = int(canvas_height * y_rel)

        box.setGeometry(combo_x, combo_y, combo_width, combo_height)

    def on_combobox1_changed(self):
        """
        Called when user picks a new item in combo1.
        """
        dim = self.combodim1.currentText()
        if not self.initiated or dim == "":
            return
        if dim in self.df.columns:
            self.dataset_lowdim1 = self.df[dim].values
            self.labeldim1 = dim
            self.update_scatterface()
            # self.set_axes()
        elif dim == "current t-SNE dim1":
            self.dataset_lowdim1 = self.tsne_dim1
            self.labeldim1 = "current t-SNE dim1"
            self.update_scatterface()
            # self.set_axes()
        elif dim == "current t-SNE dim2":
            self.dataset_lowdim1 = self.tsne_dim2
            self.labeldim1 = "current t-SNE dim2"
            self.update_scatterface()
            # self.set_axes()
        else:
            self.warning(f"Dimension {dim} not found.")

    def on_combobox2_changed(self):
        """
        Called when user picks a new item in combo1.
        """
        dim = self.combodim2.currentText()
        if not self.initiated or dim == "":
            return
        if dim in self.df.columns:
            self.dataset_lowdim2 = self.df[dim].values
            self.labeldim2 = dim
            self.update_scatterface()
            # self.set_axes()
        elif dim == "current t-SNE dim1":
            self.dataset_lowdim2 = self.tsne_dim1
            self.labeldim2 = "current t-SNE dim1"
            self.update_scatterface()
            # self.set_axes()
        elif dim == "current t-SNE dim2":
            self.dataset_lowdim2 = self.tsne_dim2
            self.labeldim2 = "current t-SNE dim2"
            self.update_scatterface()
            # self.set_axes()
        else:
            self.warning(f"Dimension {dim} not found.")

    ###############################
    # Connectivity, Interactions, etc.
    ###############################

    def on_textbox_focus(self, event):
        self.textbox_active = True

    def on_textbox_unfocus(self, event):
        self.textbox_active = False

    def on_key_press(self, event):
        """
        Handle key press events for zooming, panning, toggling selection mode,
        printing or removing selected points, and assigning categories 0-9.
        - 'delete' sets category=10 for selected
        - digit keys (0..9) set category to that integer
        - 'plot' triggers re-draw if needed.
        """
        # Ensure we have data
        if not hasattr(self, "df") or self.df is None or len(self.df) == 0:
            self.warning("No data loaded. Please load data first.")
            return

        if self.textbox_active:
            return  # skip if user is editing a text box

        import string

        key = event.key
        assign = False
        plot = False
        n = None

        # Zoom / Pan / Toggle stuff
        if key == "r":
            self.set_axes()
        if key == "t":
            self.toggle_selection(None)
        if key == "+":
            misc.zoom_in_both(self.ax[0])
            plot = True
        if key == "-":
            misc.zoom_out_both(self.ax[0])
            plot = True
        if key == "w":
            misc.zoom_in_y(self.ax[0])
            plot = True
        if key == "s":
            misc.zoom_out_y(self.ax[0])
            plot = True
        if key == "d":
            misc.zoom_in_x(self.ax[0])
            plot = True
        if key == "a":
            misc.zoom_out_x(self.ax[0])
            plot = True
        if key == "right":
            misc.pan_right(self.ax[0])
            plot = True
        if key == "left":
            misc.pan_left(self.ax[0])
            plot = True
        if key == "up":
            misc.pan_up(self.ax[0])
            plot = True
        if key == "down":
            misc.pan_down(self.ax[0])
            plot = True

        # track SHIFT/CTRL states
        if key == "control":
            self.ctrl_is_pressed = True
        if key == "shift":
            self.shift_is_pressed = True

        if key == "p":
            print("Selected indices:", self.selected)
        if key == "l":
            print("Number of selected:", len(self.selected))

        # Delete -> remove selected by setting category=10
        if key == "delete":
            if len(self.selected) > 0:
                self.assign_category_to_selected(10)
                self.update_positions()
                plot = True

        # If the user pressed 0..9 to assign category
        if key in string.digits:
            n = int(key)
            assign = True
            plot = True

        if assign and len(self.selected) > 0:
            self.assign_category_to_selected(n)
            # Check if a checkbox for n exists, if not create it
            checkboxes = [x[0] for x in self.checkboxes]
            if n not in checkboxes:
                self.open_category_dialog(n)
            self.update_positions()

        # If we triggered a re-plot
        if plot:
            self.update_scatterface()
            self.update_trace()
            self.fig.canvas.draw_idle()

    def on_key_release(self, event):
        """Handle key release events (CTRL/SHIFT)."""
        key = event.key
        if key == "control":
            self.ctrl_is_pressed = False
        if key == "shift":
            self.shift_is_pressed = False
        return True

    def connect_events(self):
        """
        Connects mouse/keyboard events. We do not do real-time re-draw
        on motion (for performance), so onselect will do it on mouse release.
        """
        self.fig.canvas.mpl_connect("button_press_event", self.on_press)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.fig.canvas.mpl_connect("key_release_event", self.on_key_release)
        self.fig.canvas.mpl_connect("resize_event", self.resize_font)
        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)

    def toggle_selection(self, event):
        """
        Toggle between lasso selection and rectangle zoom.
        """
        self.zoomactive = not self.zoomactive
        if self.zoomactive:
            self.rectzoom.set_active(True)
            self.lasso.set_active(False)
            self.btn_selectiontoggle.label.set_text("Switch to\n lasso selection \n(t)")
        else:
            self.lasso.set_active(True)
            self.rectzoom.set_active(False)
            self.btn_selectiontoggle.label.set_text("Switch to\n rectangle zoom \n(t)")

    def assign_category_to_selected(self, cat):
        """
        Assigns the given category 'cat' to all currently selected indices
        in the DataFrame. Respects nonremovable_categories if needed.
        """
        # Suppose self.selected are row indices. We'll do df.loc[...] = cat.
        # If you store your indices in the DataFrame with the same integer index,
        # be sure they're aligned. If selected is a subset of your row indices, do:
        for idx in self.selected:
            if cat not in self.nonremovable_categories:
                # Just set the category
                self.df.at[idx, "category"] = cat
            else:
                print(f"Category {cat} is non-removable. Skipping index {idx}.")

    def on_scroll(self, event):
        """Handle scroll event."""
        if event.button == "up":
            misc.zoom_in_both(self.ax[0])
        elif event.button == "down":
            misc.zoom_out_both(self.ax[0])

    def on_select_rect(self, eclick, erelease):
        # Zoom into the selected rectangle
        # but check that the rectangle is not too small
        # get current axis limits
        xlim = self.ax[0].get_xlim()
        ylim = self.ax[0].get_ylim()
        xsize = np.abs(xlim[1] - xlim[0])
        ysize = np.abs(ylim[1] - ylim[0])
        if (
            np.abs(eclick.x - erelease.x) > 0.01 * xsize
            and np.abs(eclick.y - erelease.y) > 0.01 * ysize
        ):
            self.set_axes(
                None, [eclick.xdata, erelease.xdata], [eclick.ydata, erelease.ydata]
            )

    def onselect(self, verts):
        """
        Handle selection of points using the lasso tool.
        We store selected row indices in self.selected, referencing self.dataset_lowdim1/2 arrays.
        We do not re-draw on motion for performance—only on mouse release.

        SHIFT-click => toggles the selection for points that are contained
        CTRL-click => adds?
        """
        from matplotlib.path import Path
        from shapely.geometry import Polygon as ShapelyPolygon
        from matplotlib.patches import Polygon

        path = Path(verts)
        if self.ctrl_is_pressed and self.shift_is_pressed:
            return  # skip if both are pressed
        # if neither SHIFT nor CTRL is pressed, we clear the selection
        if not self.ctrl_is_pressed and not self.shift_is_pressed:
            self.selected.clear()
            # remove old polygons
            for p in reversed(self.ax[0].patches):
                p.remove()

        # If we are dragging, we do a more advanced shape-based selection
        if self.is_dragging:
            for i in range(len(self.dataset_lowdim1)):
                contained = path.contains_point(
                    [self.dataset_lowdim1[i], self.dataset_lowdim2[i]]
                )
                if not self.shift_is_pressed and contained and i not in self.selected:
                    self.selected.append(i)
                elif self.shift_is_pressed and contained and i in self.selected:
                    self.selected.remove(i)
        else:
            # Single-click approach: pick the nearest point
            x, y = self.start_point
            distances = (self.dataset_lowdim1 - x) ** 2 + (
                self.dataset_lowdim2 - y
            ) ** 2
            i = np.argmin(distances)
            if not self.shift_is_pressed and i not in self.selected:
                self.selected.append(i)
            elif self.shift_is_pressed and i in self.selected:
                self.selected.remove(i)

        # Re-plot the scatter and update the right-hand trace panel
        self.update_scatterface()
        # plot coarse-grained traces if many traces are selected
        speedup = len(self.selected) > 40
        self.update_trace(speedup=speedup)

        # If we're dragging, draw the polygon
        if self.is_dragging:
            from shapely.geometry import Polygon as ShapelyPolygon

            # SHIFT-lasso difference logic
            if self.shift_is_pressed:
                path_shapely = ShapelyPolygon(path.vertices)
                for p in self.ax[0].patches:
                    existing_path = Path(p.get_xy())
                    existing_shapely = ShapelyPolygon(existing_path.vertices)

                    difference = existing_shapely.difference(path_shapely)
                    if not difference.is_empty and not path_shapely.within(
                        existing_shapely
                    ):
                        p.remove()
                        new_patch = Polygon(
                            np.array(difference.exterior.coords),
                            closed=True,
                            fill=True,
                            linewidth=6,
                            linestyle="--",
                            edgecolor=(0, 0, 0, 1),
                            facecolor=(0, 0, 0, 0.2),
                        )
                        self.ax[0].add_patch(new_patch)
                    elif path_shapely.within(existing_shapely):
                        self.ax[0].add_patch(
                            Polygon(
                                path.vertices,
                                closed=True,
                                fill=True,
                                linewidth=6,
                                linestyle="--",
                                edgecolor=(0, 0, 0, 1),
                                facecolor=(1, 1, 1, 1),
                            )
                        )
            else:
                self.ax[0].add_patch(
                    Polygon(
                        verts,
                        closed=True,
                        fill=True,
                        linewidth=6,
                        linestyle="--",
                        edgecolor=(0, 0, 0, 1),
                        facecolor=(0, 0, 0, 0.2),
                    )
                )
        # reorder the patches
        for p in self.ax[0].patches:
            p.set_zorder(-1)

        self.fig.canvas.draw_idle()

    def on_press(self, event):
        """Reset flag on mouse press."""
        self.is_dragging = False
        self.start_point = (event.xdata, event.ydata)

    def on_release(self, event):
        """Handle mouse release event."""
        if event.xdata is not None and event.ydata is not None:
            self.start_point = (event.xdata, event.ydata)
        self.fig.canvas.draw_idle()

    def on_motion(self, event):
        """Handle mouse motion event."""
        if event.button == 1:
            self.is_dragging = True

    ###############################
    # Plot updates
    ###############################
    def update_scatterface(self):
        """
        Update scatter plot based on the DataFrame 'df' and which categories are active.
        Uses an optional speedup factor if you want to downsample large sets of points.
        """

        # Remove old scatter objects
        for _, scatter_obj in self.scatterplots:
            scatter_obj.remove()
        self.scatterplots.clear()

        # If we haven't loaded the numeric arrays for plotting, build them now
        # We'll assume self.dataset_lowdim1 / self.dataset_lowdim2 are already set
        arrX = self.dataset_lowdim1
        arrY = self.dataset_lowdim2
        if arrX is None or arrY is None:
            self.warning("No low-dimensional data set. Cannot update scatter.")
            return
        # We might have categories up to, say, 12. Or you can find them from the DataFrame:
        # unique_categories = self.df['category'].unique()
        # But if you want a fixed range, do that:
        cat_list = self.parent.get_categories()
        for [cat_code, disp_name, is_active] in cat_list:
            if not is_active:
                continue  # skip
            # 2) Subset the DataFrame for category=cat_code
            subset_idx = self.df.index[self.df["category"] == cat_code]
            if len(subset_idx) == 0:
                continue

            # 3) Plot
            color_index = cat_code
            arr_x = arrX[subset_idx]
            arr_y = arrY[subset_idx]

            scat_obj = self.ax[0].scatter(
                arr_x,
                arr_y,
                s=10**2,
                alpha=0.8,
                c=self.colors[color_index],
                edgecolors=self.colors[color_index],
                marker=self.symbols[color_index],
            )
            self.scatterplots.append((cat_code, scat_obj))

        # relabel x and y axis
        self.ax[0].set_xlabel(self.labeldim1)
        self.ax[0].set_ylabel(self.labeldim2)

        # optionally adjust axis limits
        self.set_axes()

        # do one draw
        self.fig.canvas.draw_idle()

    def update_trace(self, speedup=False):
        """
        Update the trace plot on self.ax[1] for all selected indices.
        We'll load or use self.traces (or the correct processed array).
        If speedup=True, we skip more points in each trace.
        """
        self.ax[1].cla()
        if speedup:
            # get speedupfactor from textbox
            speedupfactor = int(self.plotspeedupbox.text)
        else:
            speedupfactor = 1

        # Plot each selected trace
        for idx in self.selected:
            # Ensure idx is valid
            if idx < 0 or idx >= len(self.traces):
                continue
            trace_data = self.traces[idx]
            # speed up => slicing
            self.ax[1].plot(trace_data[::speedupfactor], color="black", alpha=0.5)

        self.ax[1].set_title(f"Selected traces (n={len(self.selected)})")
        # remove x-axis labels
        self.ax[1].set_xticks([])
        # put yticks on right side
        self.ax[1].yaxis.tick_right()
        # put ylabel on left side
        self.ax[1].set_ylabel("DNA Level")

        self.fig.canvas.draw_idle()

    def set_axes(self, event=None, cust_xlim=None, cust_ylim=None):
        self.combodim1.blockSignals(True)
        self.combodim2.blockSignals(True)
        if cust_xlim is None:
            minx, maxx = np.nanmin(self.dataset_lowdim1), np.nanmax(
                self.dataset_lowdim1
            )
        else:
            minx, maxx = cust_xlim
        if cust_ylim is None:
            miny, maxy = np.nanmin(self.dataset_lowdim2), np.nanmax(
                self.dataset_lowdim2
            )
        else:
            miny, maxy = cust_ylim
        if minx == maxx:
            diffx = 0.1
        else:
            diffx = maxx - minx
        if miny == maxy:
            diffy = 0.1
        else:
            diffy = maxy - miny
        paddingfactor = 0.2
        self.ax[0].set_xlim(
            [minx - paddingfactor * diffx, maxx + paddingfactor * diffx]
        )
        self.ax[0].set_ylim(
            [miny - paddingfactor * diffy, maxy + paddingfactor * diffy]
        )
        self.fig.canvas.draw_idle()
        self.combodim1.blockSignals(False)
        self.combodim2.blockSignals(False)

    ###############################
    # t-SNE
    ###############################

    def compute_tsne(self, embed):
        # get value from selected_only checkbox
        mask = np.ones((len(self.traces), 2), dtype=bool)
        if self.selected_only.get_status():
            cats = []
            for cat_id, box in self.checkboxes:
                checked = box.get_status()[0]
                if checked:
                    cats.append(cat_id)
        else:
            cats = [n for n in range(10)]
        for i in range(len(self.traces)):
            if self.df["category"][i] in cats:
                mask[i] = np.array([False, False])
        data = self.traces
        # invert mask array to get the indices of the selected traces
        mask_inv = np.invert(mask[:, 0])
        data_filtered = data[mask_inv]
        tsne_new = embed.fit_transform(data_filtered)
        tsne_mask = np.ma.masked_array(np.zeros((len(data), 2)), mask=mask, dtype=float)
        counter = 0
        for i in range(len(data)):
            if not mask[i, 0]:
                tsne_mask[i] = tsne_new[counter]
                counter += 1
            else:
                tsne_mask[i] = np.NaN

        # check that counter is equal to the number of unmasked traces
        if counter != len(data_filtered):
            print(
                "Length of counter:"
                + str(counter)
                + "; Length of data:"
                + str(len(data_filtered))
            )
            self.warning("Error: counter is not equal to the number of unmasked traces")
            return
        self.tsne_dim1 = tsne_mask[:, 0]
        self.tsne_dim2 = tsne_mask[:, 1]
        self.dataset_lowdim1 = self.tsne_dim1
        self.dataset_lowdim2 = self.tsne_dim2
        self.labeldim1 = "current t-SNE dim1"
        self.labeldim2 = "current t-SNE dim2"
        self.init_comboboxes(post_tsne=True)
        self.stop_event = True  # Signal to stop the progress bar
        self.update_scatterface()
        self.fig.canvas.draw_idle()

    def run_tsne(self, event=None):
        if hasattr(self, "tsne_dim1"):
            self.prompt_keep_tsne()
        embed = TSNE(
            n_components=2,
            learning_rate=float(self.lrbox.text),
            early_exaggeration=int(self.eebox.text),
            perplexity=int(self.perbox.text),
            init="random",
            verbose=0,
        )
        self.figprog, ax = plt.subplots(figsize=(6, 1))
        plt.subplots_adjust(left=0.1, right=0.9, top=0.8, bottom=0.2)
        l = len(self.traces)
        progress_bar = misc.ProgressBar(ax, 100)
        self.figprog.canvas.manager.set_window_title("Running t-SNE...")
        self.figprog.show()

        totaltime = 2 * l / 4000 + 8 * (l / 4000) ** 2
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(
            lambda: self.update_progress(progress_bar, totaltime)
        )
        self.progress = 0
        self.stop_event = False

        self.timer.start(int(totaltime / 60 * 100))

        self.tsne_thread = threading.Thread(target=self.compute_tsne, args=(embed,))
        self.tsne_thread.start()

    def update_progress(self, progress_bar, totaltime):
        if self.stop_event:
            self.timer.stop()
            progress_bar.update(100)
            plt.close(self.figprog)
        elif self.progress >= 100:
            pass
        elif self.progress >= 80:
            progress_bar.update(self.progress)
            self.progress += 0.02
        else:
            progress_bar.update(self.progress)
            self.progress += 0.1

    def prompt_keep_tsne(self):
        """
        Prompt the user:
        1) "Keep this T-SNE?" yes/no
        2) If yes -> ask user for a name. Then create new columns in self.df
            'name dim1', 'name dim2', filling other rows with NaN if only a subset was used.
        """
        reply = QMessageBox.question(
            None,
            "Starting new t-SNE",
            "Would you like to keep the old t-SNE?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )

        if reply == QMessageBox.StandardButton.No:
            return

        # If yes, we open a second dialog for naming:
        name, ok = QInputDialog.getText(
            None, "Name your T-SNE", "Enter t-SNE name:", text="t-SNE_1"
        )
        if not ok or not name:
            self.warning("No name provided. Discarding T-SNE.")
            return

        # Create new columns in self.df
        col1 = f"{name} dim1"
        col2 = f"{name} dim2"
        # fill column with t-SNE dim1 and dim2
        self.df[col1] = self.tsne_dim1
        self.df[col2] = self.tsne_dim2

        # replace labels
        if self.labeldim1 == "current t-SNE dim1":
            self.labeldim1 = col1
        if self.labeldim2 == "current t-SNE dim1":
            self.labeldim2 = col1
        if self.labeldim2 == "current t-SNE dim2":
            self.labeldim2 = col2
        if self.labeldim1 == "current t-SNE dim2":
            self.labeldim1 = col2
        # remove tsne_dim1 attributes
        del self.tsne_dim1
        del self.tsne_dim2
        # re-populate combos
        self.init_comboboxes()
        # do a final re-draw
        self.update_scatterface()
        self.fig.canvas.draw_idle()

    def on_exit(self):
        """
        Called when the user switches away from Tab2.
        1) Save the DataFrame to HDF.
        2) Possibly prompt if there's an unsaved t-SNE in memory, etc.
        """
        if hasattr(self, "tsne_dim1"):
            self.prompt_keep_tsne()

        hf_path = self.parent.hdf_filepath
        if not hf_path:
            self.warning("No HDF path. Skipping exit_tab save.")
            return
        # delete checkboxes
        for n, box in self.checkboxes:
            box.disconnect_events()
            box.ax.remove()

        try:
            store = pd.HDFStore(hf_path, "a")
            store.put(
                "/trace_metadata/trace_metadata_table",
                self.df,
                format="table",
                data_columns=True,
            )
            store.close()
            print("Saved DF to HDF in exit_tab.")
        except Exception as e:
            self.warning(f"Failed to save updated DF: {e}")

    ###############################
    # Misc
    ###############################

    def warning(self, msg):
        print("Warning:", msg)
        QMessageBox.warning(None, "Warning", msg)

    def show(self):
        """Display the plot."""
        plt.show()

    def open_category_dialog(self, cat_code=None):
        """
        If the user presses a digit key for a category that doesn't exist,
        we open a dialog to define or rename that category's display name, etc.
        """
        # e.g. open a QInputDialog or a custom CategoryDialog
        # if cat_code is passed, that means we want to set a label for cat_code
        # For demonstration, let's do:
        dialog = misc.CategoryDialog()  # your custom logic
        dialog.category_submitted.connect(
            lambda label: self.create_checkbox(label, cat_code, True)
        )
        dialog.exec()

    def resize_font(self, event):
        fig_width, fig_height = self.fig.get_size_inches()
        base_font_size = 4  # Base font size for a standard figure size
        scaling_factor = 6  # Adjust this factor to scale the font size
        new_font_size = base_font_size * (fig_width / scaling_factor)

        for txt in self.fig.findobj(lambda x: isinstance(x, mtext.Text)):
            txt.set_fontsize(new_font_size)
        if event:
            fig_width, fig_height = self.fig.get_size_inches() * self.fig.dpi
            # print(f"Resized font. New size: {fig_width} x {fig_height}")
            self.combodim1.setGeometry(
                int(0.355 * fig_width),
                int(0.94 * fig_height),
                int(0.015 * fig_width),
                int(0.02 * fig_height),
            )
            self.combodim1.setFont(QFont("Arial", int(new_font_size * 0.4)))
            self.combodim2.setGeometry(
                int(0.12 * fig_width),
                int(0.5 * fig_height),
                int(0.015 * fig_width),
                int(0.02 * fig_height),
            )
            self.combodim2.setFont(QFont("Arial", int(new_font_size * 0.4)))

    def update_combobox_positions(self):
        # Get the current position of the Axes in figure coordinates
        pos = self.ax[0].get_position()
        # Calculate new positions relative to the Axes
        new_x = pos.x0 + 0.05  # Adjust the offset as needed
        new_y = pos.y1 - 0.1  # Offset from the top of the Axes

        # Update ComboBox positions
        self.combodim1.setGeometry(
            int(new_x * self.fig.bbox.width),
            int(new_y * self.fig.bbox.height),
            100,
            30,  # Width and Height
        )
        self.combodim2.setGeometry(
            int((new_x + 0.15) * self.fig.bbox.width),
            int(new_y * self.fig.bbox.height),
            100,
            30,  # Width and Height
        )

    """
    def resetcats(self, fullreset=False):
        for n in range(12):
            if n == 0:
                self.parent.shared_dict[str(n)] = [
                    n for n in range(self.parent.shared_dict["numfiles"])
                ]
            elif n == 11:
                if fullreset:
                    for nn in self.parent.shared_dict["11"]:
                        self.parent.shared_dict["0"].remove(nn)
                else:
                    for nn in (
                        self.parent.shared_dict["10"] + self.parent.shared_dict["11"]
                    ):
                        self.parent.shared_dict["0"].remove(nn)
            else:
                if not ((fullreset and n == 10) or n == 11):
                    self.parent.shared_dict[str(n)] = []
        self.update_scatterface()
        self.update_trace()
        for n, box in self.checkboxes:
            box.disconnect_events()
            box.ax.remove()
        for marker in self.markers:
            marker.remove()
        self.checkboxes.clear()
        self.markers.clear()
        self.standard_checkboxes()
    """
