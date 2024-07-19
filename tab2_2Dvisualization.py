import sys
import numpy as np
import pickle as pkl
from scipy.optimize import curve_fit
from nptdms import TdmsFile
from tqdm import tqdm
from PyQt6.QtWidgets import QFileDialog, QComboBox
from PyQt6 import QtCore
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
from matplotlib.path import Path
from matplotlib.patches import Polygon
from shapely.geometry import Polygon as ShapelyPolygon
from sklearn.manifold import TSNE
from sklearn.cluster import DBSCAN
from matplotlib.widgets import LassoSelector, TextBox, Button, RectangleSelector
import misc
import threading


class TraceVisualizer(FigureCanvas):
    """A class to visualize traces and low-dimensional embeddings
    with interactive controls."""

    def __init__(self, dict0, parent=None):
        self.initiated = False
        self.selected = []
        self.ctrl_is_pressed = False
        self.shift_is_pressed = False
        self.dict0 = dict0
        plt.close("all")
        self.fig, self.ax = plt.subplots(1, 2)
        plt.rcParams["svg.fonttype"] = "none"
        self.fig.canvas.mpl_disconnect(self.fig.canvas.manager.key_press_handler_id)
        super().__init__(self.fig)
        # Adjust the positions of the subplots to make room for checkboxes
        self.ax[0].set_position([0.15, 0.1, 0.45, 0.8])
        self.ax[1].set_position([0.63, 0.1, 0.35, 0.5])
        self.fig.set_dpi(30)

        self.buttons = []
        self.texts = []
        self.scatterplots = []
        self.connect_events()
        self.start_point = (0, 0)
        self.is_dragging = False
        self.lowdims = []
        self.labeldim2 = "Event duration (s)"
        self.labeldim1 = "Event charge deficit (fC)"
        self.setup_interactive_controls()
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
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setFocus()
        self.textbox_active = False
        # check if the data is processed
        if self.dict0["processed"]:
            self.init2()
        else:
            print("Please process data first")
            self.initiated = False

    def init2(self):
        self.init_checkboxes()
        self.init_lowdims_masks()
        self.setup_plots()
        keys = list(self.dict0.keys())
        if "Event duration (s)" in keys and "Event charge deficit (fC)" in keys:
            self.dataset_lowdim2 = self.dict0["Event duration (s)"]
            self.labeldim2 = "Event duration (s)"
            self.dataset_lowdim1 = self.dict0["Event charge deficit (fC)"]
            self.labeldim1 = "Event charge deficit (fC)"
            self.update_scatterface()
            setlabel = True
        else:
            setlabel = False
        self.update_comboboxes(reset=True, setlabels=setlabel)

        self.initiated = True

    def init_lowdims_masks(self):
        for header in [
            "Event duration (s)",
            "Mean event current (nA)",
            "Peak current value (nA)",
            "Event charge deficit (fC)",
        ]:
            if header in self.dict0.keys():
                assert len(self.dict0[header]) == len(self.dict0["traces_processed"]), (
                    "Length of low-dim data and traces do not match:"
                    + header
                    + str(len(self.dict0[header]))
                    + "; "
                    + str(len(self.dict0["traces_processed"]))
                )
                self.dict0[header] = np.ma.masked_array(
                    self.dict0[header],
                    mask=np.zeros(self.dict0[header].shape, dtype=bool),
                )
                for i in self.dict0["10"] + self.dict0["11"]:
                    shape = self.dict0[header].shape
                    if len(shape) == 1:
                        shapemask = 1
                    else:
                        shapemask = shape[1]
                    self.dict0[header].mask[i] = np.ones(shapemask, dtype=bool)
                if header not in self.lowdims:
                    self.lowdims.append(header)

    def standard_checkboxes(self):
        checkboxindices = [x[0] for x in self.checkboxes]
        for s in ["0", "10", "11"]:
            if int(s) not in checkboxindices:
                if s == "10":
                    self.create_checkbox(
                        n=10, checked=False, label="10: Removed traces"
                    )
                if s == "0":
                    self.create_checkbox(n=0, checked=True, label="0: Unassigned")
        self.update_positions()

    def on_key_press(self, event):
        """Handle key press event."""
        # check if data is loaded
        if len(self.dict0) < 2:
            print("Please load data first")
            return
        if self.textbox_active:
            return
        key = event.key
        assign = False
        plot = False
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
        # zoom in y axis:
        if key == "w":
            misc.zoom_in_y(self.ax[0])
            plot = True
        # zoom out y axis:
        if key == "s":
            misc.zoom_out_y(self.ax[0])
            plot = True
        # zoom in x axis:
        if key == "d":
            misc.zoom_in_x(self.ax[0])
            plot = True
        # zoom out x axis:
        if key == "a":
            misc.zoom_out_x(self.ax[0])
            plot
        # right arrow key
        elif key == "right":
            misc.pan_right(self.ax[0])
            plot = True
        # left arrow key
        elif key == "left":
            misc.pan_left(self.ax[0])
            plot = True
        # up arrow key
        elif key == "up":
            misc.pan_up(self.ax[0])
            plot = True
        # down arrow key
        elif key == "down":
            misc.pan_down(self.ax[0])
            plot = True
        if key == "control":
            self.ctrl_is_pressed = True
        if key == "shift":
            self.shift_is_pressed = True
        if key == "p":
            print(self.selected)
        if key == "l":
            print(len(self.selected))
        if key == "delete":
            self.remove_selected()
            self.update_positions()
            plot = True
        if key == "0":
            n = 0
            assign = True
            plot = True
        if key == "1":
            n = 1
            assign = True
            plot = True
        if key == "2":
            n = 2
            assign = True
            plot = True
        if key == "3":
            n = 3
            assign = True
            plot = True
        if key == "4":
            n = 4
            assign = True
            plot = True
        if key == "5":
            n = 5
            assign = True
            plot = True
        if key == "6":
            n = 6
            assign = True
            plot = True
        if key == "7":
            n = 7
            assign = True
            plot = True
        if key == "8":
            n = 8
            assign = True
            plot = True
        if key == "9":
            n = 9
            assign = True
            plot = True
        if assign:
            if len(self.selected) > 0:
                self.n = n
                for s in self.selected:
                    if s not in self.dict0[str(n)]:
                        self.dict0[str(n)].append(s)
                    for nn in range(10):
                        if (
                            nn != n
                            and s in self.dict0[str(nn)]
                            and nn not in self.nonremovable_categories
                        ):
                            self.dict0[str(nn)].remove(s)
                checkboxes = [x[0] for x in self.checkboxes]
                if n not in checkboxes:
                    self.open_category_dialog()
                self.update_positions()
                print(self.dict0["active_categories_labels"])
        if plot:
            self.update_scatterface()
            self.update_trace()
            self.fig.canvas.draw_idle()

    def on_key_release(self, event):
        """Handle key release events."""
        key = event.key
        if key == "control":
            self.ctrl_is_pressed = False
        if key == "shift":
            self.shift_is_pressed = False
        return True

    def setup_plots(self):
        """Sets up initial plots including scatter plot
        and interactive buttons and text boxes."""
        self.ax[0].set_title(
            "2 dimensional representation of all traces (n="
            + str(len(self.dict0["traces_processed"]))
            + ")"
        )
        # reduce space between label and plot
        self.ax[0].yaxis.labelpad = 0.1
        self.ax[0].xaxis.labelpad = 0.2
        self.ax[0].set_xlabel("t-SNE 1")
        self.ax[0].set_ylabel("t-SNE 2")
        self.ax[1].set_title("Selected traces")
        self.ax[1].set_xticks([])
        self.ax[1].set_ylabel("DNA Level")
        self.update_trace()
        self.lasso = LassoSelector(self.ax[0], self.onselect)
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
        self.resize_font(None)

    def setup_interactive_controls(self):
        self.combodim1 = QComboBox(self)
        self.combodim1.addItems(self.lowdims)
        self.combodim1.show()
        self.combodim1.currentIndexChanged.connect(self.on_combobox1_changed)

        self.combodim2 = QComboBox(self)
        self.combodim2.addItems(self.lowdims)
        self.combodim2.show()
        self.combodim2.currentIndexChanged.connect(self.on_combobox2_changed)

        self.update_comboboxes(setlabels=False)

        axsave = plt.axes([0.01, 0.95, 0.08, 0.04])
        self.btn_save_lowdim = widgets.Button(axsave, "store lowdim")
        self.btn_save_lowdim.on_clicked(self.rename_old_tsne_dialog)
        self.buttons.append(self.btn_save_lowdim)

        axloadlowdim = plt.axes([0.01, 0.9, 0.08, 0.04])
        self.btn_load_lowdim = widgets.Button(axloadlowdim, "Save plot (svg)")
        self.btn_load_lowdim.on_clicked(self.save_plot)
        self.buttons.append(self.btn_load_lowdim)

        axselectiontoggle = plt.axes([0.01, 0.75, 0.08, 0.1])
        self.btn_selectiontoggle = widgets.Button(
            axselectiontoggle, "Switch to\nrectangle zoom \n(t)"
        )
        self.btn_selectiontoggle.on_clicked(self.toggle_selection)
        self.buttons.append(self.btn_selectiontoggle)

        yzoom = 0.575

        axresetview = plt.axes([0.01, yzoom + 0.075, 0.08, 0.04])
        btn_resetview = widgets.Button(axresetview, "Reset view (r)")
        btn_resetview.on_clicked(self.set_axes)
        self.buttons.append(btn_resetview)

        # create small zoom in buttons
        axzoomin = plt.axes([0.07, yzoom, 0.025, 0.04])
        btn_zoomin = widgets.Button(axzoomin, "(+)")
        btn_zoomin.on_clicked(lambda x: misc.zoom_in_both(self.ax[0]))
        self.buttons.append(btn_zoomin)

        axzoomout = plt.axes([0.01, yzoom, 0.025, 0.04])
        btn_zoomout = widgets.Button(axzoomout, "(-)")
        btn_zoomout.on_clicked(lambda x: misc.zoom_out_both(self.ax[0]))
        self.buttons.append(btn_zoomout)

        self.zoomtext = self.fig.text(
            0.04, yzoom + 0.01, "Zoom", ha="left", va="bottom"
        )
        self.texts.append(self.zoomtext)

        # create small pan buttons
        axpanleft = plt.axes([0.01, 0.45, 0.035, 0.04])
        btn_panleft = widgets.Button(axpanleft, "Pan(<-)")
        btn_panleft.on_clicked(lambda x: misc.pan_left(self.ax[0]))
        self.buttons.append(btn_panleft)

        axpanright = plt.axes([0.05, 0.45, 0.035, 0.04])
        btn_panright = widgets.Button(axpanright, "Pan(->)")
        btn_panright.on_clicked(lambda x: misc.pan_right(self.ax[0]))
        self.buttons.append(btn_panright)

        axpanup = plt.axes([0.03, 0.5, 0.035, 0.04])
        btn_panup = widgets.Button(axpanup, "Pan(^)")
        btn_panup.on_clicked(lambda x: misc.pan_up(self.ax[0]))
        self.buttons.append(btn_panup)

        axpandown = plt.axes([0.03, 0.4, 0.035, 0.04])
        btn_pandown = widgets.Button(axpandown, "Pan(v)")
        btn_pandown.on_clicked(lambda x: misc.pan_down(self.ax[0]))
        self.buttons.append(btn_pandown)

        y0 = 0.33
        axrun = plt.axes([0.01, y0, 0.08, 0.04])
        btn_run_tsne = widgets.Button(axrun, "Run t-SNE")
        btn_run_tsne.on_clicked(self.run_tsne)
        self.buttons.append(btn_run_tsne)

        # reset category button
        axreset = plt.axes([0.7, 0.93, 0.08, 0.04])
        btn_reset = widgets.Button(axreset, "Reset categories")
        btn_reset.on_clicked(self.resetcats)
        self.buttons.append(btn_reset)

        axlr = plt.axes([0.01, y0 - 0.1, 0.08, 0.04])
        axee = plt.axes([0.01, y0 - 0.2, 0.08, 0.04])
        axper = plt.axes([0.01, y0 - 0.3, 0.08, 0.04])
        axplotspeedup = plt.axes([0.75, 0.02, 0.08, 0.04])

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
        self.dim2text = self.fig.text(0.15, 0.98, "y-axis", ha="left", va="top")
        self.dim1text = self.fig.text(0.42, 0.02, "x-axis", ha="left", va="bottom")

        for txt in [
            self.lrtext,
            self.eetext,
            self.pertext,
            self.plotspeeduptext,
            self.dim1text,
            self.dim2text,
        ]:
            self.texts.append(txt)

        self.lrbox = widgets.TextBox(axlr, "", initial="0.1")
        self.eebox = widgets.TextBox(axee, "", initial="40")
        self.perbox = widgets.TextBox(axper, "", initial="30")
        self.plotspeedupbox = widgets.TextBox(axplotspeedup, "", initial="10")

        self.buttons.append(self.lrbox)
        self.buttons.append(self.eebox)
        self.buttons.append(self.perbox)
        self.buttons.append(self.plotspeedupbox)
        for textbox in [self.lrbox, self.eebox, self.perbox, self.plotspeedupbox]:
            # Connect the TextBox events
            textbox.on_text_change(self.on_textbox_focus)
            textbox.on_submit(self.on_textbox_unfocus)

    def connect_events(self):
        """Connects mouse and keyboard events."""
        self.fig.canvas.mpl_connect("button_press_event", self.on_press)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.fig.canvas.mpl_connect("key_release_event", self.on_key_release)
        self.fig.canvas.mpl_connect("resize_event", self.resize_font)
        # connect scrolling up and down with zooming in and out
        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)

    def toggle_selection(self, event):
        """Toggle between lasso selection and rectangle zoom."""
        self.zoomactive = not self.zoomactive
        if self.zoomactive:
            self.rectzoom.set_active(True)
            self.lasso.set_active(False)
            self.btn_selectiontoggle.label.set_text("Switch to\n lasso selection \n(t)")
        else:
            self.lasso.set_active(True)
            self.rectzoom.set_active(False)
            self.btn_selectiontoggle.label.set_text("Switch to\n rectangle zoom \n(t)")

    def update_comboboxes(self, reset=False, setlabels=True, update_geom=True):
        if reset:
            self.combodim1.clear()
            self.combodim1.addItems(self.lowdims)
            self.combodim2.clear()
            self.combodim2.addItems(self.lowdims)
        if setlabels:
            self.combodim1.setCurrentIndex(self.lowdims.index(self.labeldim1))
            self.combodim2.setCurrentIndex(self.lowdims.index(self.labeldim2))
        if update_geom:
            self.update_combobox_geometry(self.combodim2, 0.18, 0.01, 0.15, 0.03)
            self.update_combobox_geometry(self.combodim1, 0.45, 0.96, 0.15, 0.03)

    def update_combobox_geometry(self, box, x_rel, y_rel, width_rel, height_rel):
        canvas_width = self.width()
        canvas_height = self.height()
        combo_width = int(canvas_width * width_rel)
        combo_height = int(canvas_height * height_rel)
        combo_x = int(canvas_width * x_rel)
        combo_y = int(canvas_height * y_rel)
        box.setGeometry(combo_x, combo_y, combo_width, combo_height)

    def on_combobox1_changed(self, index):
        # get the selected dimension
        dim = self.combodim1.currentText()
        if dim in self.lowdims and len(self.lowdims) > 1 and self.initiated:
            self.dataset_lowdim1 = self.dict0[dim]
            self.labeldim1 = dim
            self.update_scatterface()
            self.set_axes()

    def on_combobox2_changed(self, index):
        # get the selected dimension
        dim = self.combodim2.currentText()
        if dim in self.lowdims and len(self.lowdims) > 1 and self.initiated:
            self.dataset_lowdim2 = self.dict0[dim]
            self.labeldim2 = dim
            self.update_scatterface()
            self.set_axes()

    def on_textbox_focus(self, event):
        self.textbox_active = True

    def on_textbox_unfocus(self, event):
        self.textbox_active = False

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

    def resize_font(self, event):
        """Resize fonts based on figure size."""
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
                axx.legend().get_texts()[0].set_size(new_font_size)

        for btn in self.buttons:
            btn.label.set_fontsize(new_font_size)
            if isinstance(btn, widgets.TextBox):
                btn.text_disp.set_fontsize(new_font_size)
        for box in self.checkboxes:
            if isinstance(box, tuple):
                box[1].labels[0].set_size(new_font_size)
            else:
                box.labels[0].set_size(new_font_size)

        for txt in self.texts:
            txt.set_fontsize(new_font_size)
        self.update_comboboxes(setlabels=False)
        self.draw()

    def return_dict0(self):
        return self.dict0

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

    def remove_selected(self):
        """Remove selected indices from the representation.
        Linked to the delete key press event."""
        if self.selected:
            for s in self.selected:
                if s not in self.dict0["10"]:
                    self.dict0["10"].append(s)
                    for header in self.lowdims:
                        shape = self.dict0[header].shape
                        if len(shape) == 1:
                            shapemask = 1
                        else:
                            shapemask = shape[1]
                        self.dict0[header].mask[s] = np.ones(shapemask, dtype=bool)
                    self.dict0["traces_processed"].mask[s] = np.ones(
                        self.dict0["traces_processed"].shape[1],
                        dtype=bool,
                    )
                # remove from other categories
                for n in range(10):
                    if s in self.dict0[str(n)]:
                        self.dict0[str(n)].remove(s)
            self.selected.clear()

    def update_scatterface(self):
        """Update scatter plot colors based on the set categories."""
        for _, scatter in self.scatterplots:
            scatter.remove()
        # Clear the scatterplots list
        self.scatterplots.clear()
        for n in range(11):
            indices = self.dict0[str(n)]
            scatterindices = [x[0] for x in self.scatterplots]
            if len(indices) > 0:
                self.scat = self.ax[0].scatter(
                    self.dataset_lowdim1[indices],
                    self.dataset_lowdim2[indices],
                    s=10**2,
                    alpha=0.8,
                    c=self.colors[n],
                    edgecolors=self.colors[n],
                    marker=self.symbols[n],
                )
                self.scatterplots.append((n, self.scat))
        # relabel x and y axis
        self.ax[0].set_xlabel(self.labeldim1)
        self.ax[0].set_ylabel(self.labeldim2)
        self.set_axes()
        self.fig.canvas.draw_idle()

    def update_trace(self, speedup=False):
        """Update trace plot based on selected indices."""
        self.ax[1].cla()
        if speedup:
            # get speedupfactor from textbox
            speedupfactor = int(self.plotspeedupbox.text)
        else:
            speedupfactor = 1

        for i in self.selected:
            self.ax[1].plot(
                self.dict0["traces_processed"][i, ::speedupfactor],
                color="black",
                alpha=0.5,
            )
        self.ax[1].set_title("Selected traces (n=" + str(len(self.selected)) + ")")
        # remove x-axis labels
        self.ax[1].set_xticks([])
        # put yticks on right side
        self.ax[1].yaxis.tick_right()
        # put ylabel on left side
        self.ax[1].set_ylabel("DNA Level")
        self.resize_font(None)
        self.fig.canvas.draw_idle()

    def open_category_dialog(self):
        self.dialog = misc.CategoryDialog()
        # return the category name
        self.dialog.category_submitted.connect(self.create_checkbox)
        self.dialog.exec()

    def create_checkbox(self, label=None, n=None, checked=True):
        """Create a checkbox for a category."""
        if n is None:
            n = self.n
        if any(n == x[0] for x in self.checkboxes):
            print("already there")
            return
        n0 = len(self.checkboxes)
        inserted = False
        for i in range(n0):
            if n < self.checkboxes[i][0]:
                if not inserted:
                    axbox = plt.axes([0.61, 0.85 - (i) * 0.05, 0.18, 0.04])
                    label = str(n) + ": " + label
                    box = widgets.CheckButtons(axbox, [label], [checked])
                    box.on_clicked(self.checkbox_handler)
                    self.checkboxes.insert(i, (n, box))
                    inserted = True
                if len(self.checkboxes) >= i + 1:
                    self.checkboxes[i + 1][1].ax.set_position(
                        [0.61, 0.85 - (i + 1) * 0.05, 0.18, 0.04]
                    )
        if not inserted:
            axbox = plt.axes([0.61, 0.85 - n0 * 0.05, 5, 0.04])
            box = widgets.CheckButtons(axbox, [label], [checked])
            box.on_clicked(self.checkbox_handler)
            self.checkboxes.append((n, box))
        misc.increase_checkboxsize(box)
        self.resize_font(None)
        self.fig.canvas.draw_idle()

    def update_positions(self):
        """Update positions of checkboxes."""
        from matplotlib.markers import MarkerStyle

        for i, (n, box) in enumerate(self.checkboxes):
            if len(self.markers) > i:
                self.markers[i].remove()
                self.markers.pop(i)
            if i >= 5:
                x_extra = 0.2
                i2 = i - 5
            else:
                x_extra = 0
                i2 = i
            box.ax.set_position([0.61 + x_extra, 0.85 - i2 * 0.05, 0.18, 0.04])
            marker_style = MarkerStyle(marker=self.symbols[n])
            marker = plt.Line2D(
                [0.645 + x_extra],
                [0.85 - i2 * 0.05 + 0.022],
                linestyle="None",
                marker=marker_style,
                markersize=20,
                color=self.colors[n],
                transform=self.fig.transFigure,
            )
            self.fig.add_artist(marker)
            self.markers.insert(i, marker)
        self.dict0["active_categories_labels"].clear()
        for i, (n, box) in enumerate(self.checkboxes):
            newlabelend = " (n=" + str(len(self.dict0[str(n)])) + ")"
            newlabel = box.labels[0].get_text().split(" (n=")[0] + newlabelend
            box.labels[0].set_text(newlabel)
            self.dict0["active_categories_labels"].append((n, newlabel))

    def checkbox_handler(self, label):
        """Mask traces based on selected checkboxes."""
        for n, box in self.checkboxes:
            if box.get_status()[0]:
                for i in self.dict0[str(n)]:
                    for header in self.lowdims:
                        shape = self.dict0[header].shape
                        if len(shape) == 1:
                            shapemask = 1
                        else:
                            shapemask = shape[1]
                        self.dict0[header].mask[i] = np.ones(shapemask, dtype=bool)
                    self.dict0["traces_processed"].mask[i] = np.zeros_like(
                        self.dict0["traces_processed"][i],
                        dtype=bool,
                    )
            else:
                label = str(n)
                for i in self.dict0[label]:
                    for header in self.lowdims:
                        shape = self.dict0[header].shape
                        if len(shape) == 1:
                            shapemask = 1
                        else:
                            shapemask = shape[1]
                        self.dict0[header].mask[i] = np.ones(shapemask, dtype=bool)
                    self.dict0["traces_processed"].mask[i] = np.ones_like(
                        self.dict0["traces_processed"][i],
                        dtype=bool,
                    )
        self.update_scatterface()
        self.fig.canvas.draw_idle()

    def onselect(self, verts):
        """Handle selection of points using the lasso tool."""
        path = Path(verts)
        if self.ctrl_is_pressed and self.shift_is_pressed:
            return
        if not self.ctrl_is_pressed and not self.shift_is_pressed:
            self.selected.clear()
            for p in reversed(self.ax[0].patches):
                p.remove()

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
            x, y = self.start_point
            distances = (self.dataset_lowdim1 - x) ** 2 + (
                self.dataset_lowdim2 - y
            ) ** 2
            i = np.argmin(distances)
            if not self.shift_is_pressed and i not in self.selected:
                self.selected.append(i)
            elif self.shift_is_pressed and i in self.selected:
                self.selected.remove(i)

        self.update_scatterface()
        if len(self.selected) > 50:
            speedup = True
        else:
            speedup = False
        self.update_trace(speedup=speedup)

        if self.is_dragging:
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
        for p in self.ax[0].patches:
            p.set_zorder(-1)
        self.fig.canvas.draw_idle()

    def run_tsne(self, event):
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
        l = self.dict0["numfiles"]
        progress_bar = misc.ProgressBar(ax, 100)
        self.figprog.canvas.manager.set_window_title("Running t-SNE...")
        self.figprog.show()

        totaltime = 2 * l / 4000 + 8 * (l / 4000) ** 2
        print(totaltime)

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

    def compute_tsne(self, embed):
        tsne_new = embed.fit_transform(self.dict0["traces_processed"])
        tsne_mask = np.ma.masked_array(
            tsne_new, mask=np.zeros(tsne_new.shape, dtype=bool)
        )
        for i in self.dict0["10"] + self.dict0["11"]:
            tsne_mask.mask[i] = np.ones(tsne_new.shape[1], dtype=bool)
        self.dict0["t-SNE dim1"] = tsne_mask[:, 0]
        self.dict0["t-SNE dim2"] = tsne_mask[:, 1]
        self.lowdims.append("t-SNE dim1")
        self.lowdims.append("t-SNE dim2")
        self.dataset_lowdim1 = self.dict0["t-SNE dim1"]
        self.dataset_lowdim2 = self.dict0["t-SNE dim2"]
        self.labeldim1 = "t-SNE dim1"
        self.labeldim2 = "t-SNE dim2"
        self.update_comboboxes(reset=True, update_geom=False)
        self.stop_event = True  # Signal to stop the progress bar
        self.update_scatterface()
        self.fig.canvas.draw_idle()

    def rename_old_tsne_dialog(self, event=None):
        if self.initiated:
            self.dim1old = np.copy(self.dict0["t-SNE dim1"])
            self.dim2old = np.copy(self.dict0["t-SNE dim2"])
            self.dialog = misc.NameDialog(
                title="Rename old t-SNE dimensions",
                label="Enter new name for old t-SNE dimensions:",
            )
            self.dialog.category_submitted.connect(self.rename_old_tsne)
            self.dialog.exec()

    def rename_old_tsne(self, event):
        self.dict0[event + "dim1"] = self.dim1old
        self.dict0[event + "dim2"] = self.dim2old
        self.lowdims.append(event + "dim1")
        self.lowdims.append(event + "dim2")
        self.update_comboboxes(reset=True, update_geom=False)
        self.fig.canvas.draw_idle()
        self.lowdims.remove("t-SNE dim1")
        self.lowdims.remove("t-SNE dim2")
        self.update_comboboxes(reset=True, update_geom=False)

    def save_dict0(self, event):
        """Save data to a file."""
        filename, _ = QFileDialog.getSaveFileName(
            None, "Save file", "", "Pickle files (*.pkl)"
        )
        if filename:
            pkl.dump(self.dict0, open(filename, "wb"))

    def save_plot(self, event):
        """Save the current plot to a svg file."""
        filename, _ = QFileDialog.getSaveFileName(
            None, "Save file", "", "SVG files (*.svg)"
        )
        if filename:
            self.fig.savefig(filename, format="svg")

    def init_checkboxes(self):
        for n, box in enumerate(self.checkboxes):
            box[1].disconnect_events()
            box[1].ax.remove()
        self.checkboxes.clear()
        labelindices = [x[0] for x in self.dict0["active_categories_labels"]]
        labels = [x[1] for x in self.dict0["active_categories_labels"]]
        for n in range(12):
            if n in labelindices:
                i = labelindices.index(n)
                if n in [10, 11]:
                    self.create_checkbox(n=n, checked=False, label=labels[i])
                else:
                    self.create_checkbox(n=n, checked=True, label=labels[i])
        self.update_positions()
        self.ax[0].cla()

    def save_lowdim(self, event):
        """Save low-dimensional data to a file."""
        filename, _ = QFileDialog.getSaveFileName(
            None, "Save file", "", "Pickle files (*.pkl)"
        )
        self.dataset_lowdim = np.concatenate(
            self.dataset_lowdim1.reshape(-1, 1),
            self.dataset_lowdim2.reshape(-1, 1),
            axis=1,
        )
        if filename:
            pkl.dump(self.dataset_lowdim, open(filename, "wb"))
            for n in range(self.dataset_lowdim.shape[0]):
                filename = filename.split("/")[-1]
                filename = filename.split(".")[0]
                self.dict0[filename + "dim_" + str(n)] = self.dataset_lowdim[n, :]

    def load_lowdim(self, event):
        """Load low-dimensional data from a file."""
        filename, _ = QFileDialog.getOpenFileName(
            None, "Open file", "", "Pickle files (*.pkl)"
        )
        if filename:
            self.dataset_lowdim = pkl.load(open(filename, "rb"))
            self.dataset_lowdim = np.ma.masked_array(
                self.dataset_lowdim,
                mask=np.zeros(self.dataset_lowdim.shape, dtype=bool),
            )
            if len(self.dict0["traces_processed"]) != len(self.dataset_lowdim):
                print("Length of traces_processed doesn't match length of lowdim")
                return
            else:
                filename = filename.split("/")[-1]
                filename = filename.split(".")[0]
                for n in range(self.dataset_lowdim.shape[0]):
                    self.dict0[filename + "dim_" + str(n)] = self.dataset_lowdim[n, :]
                for i in self.dict0["11"] + self.dict0["10"]:
                    self.dataset_lowdim.mask[i] = True
        self.dict0[filename + "_dim1"] = self.dataset_lowdim[:, 0]
        self.dict0[filename + "_dim2"] = self.dataset_lowdim[:, 1]
        self.lowdims.append(filename + "_dim1")
        self.lowdims.append(filename + "_dim2")
        self.dataset_lowdim1 = self.dict0[filename + "_dim1"]
        self.dataset_lowdim2 = self.dict0[filename + "_dim2"]
        self.labeldim1 = filename + "_dim1"
        self.labeldim2 = filename + "_dim2"

        self.update_comboboxes()

        if len(self.dict0.keys()) > 2:
            self.setup_plots()

    def resetcats(self, fullreset=False):
        for n in range(12):
            if n == 0:
                self.dict0[str(n)] = [n for n in range(self.dict0["numfiles"])]
            elif n == 11:
                if fullreset:
                    for nn in self.dict0["11"]:
                        self.dict0["0"].remove(nn)
                else:
                    for nn in self.dict0["10"] + self.dict0["11"]:
                        self.dict0["0"].remove(nn)
            else:
                if not ((fullreset and n == 10) or n == 11):
                    self.dict0[str(n)] = []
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

    def set_axes(self, event=None, cust_xlim=None, cust_ylim=None):
        if cust_xlim is None:
            minx, maxx = np.min(self.dataset_lowdim1), np.max(self.dataset_lowdim1)
        else:
            minx, maxx = cust_xlim
        if cust_ylim is None:
            miny, maxy = np.min(self.dataset_lowdim2), np.max(self.dataset_lowdim2)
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

    def show(self):
        """Display the plot."""
        plt.show()
