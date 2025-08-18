import numpy as np
import pickle
import tables as tb
import pandas as pd
from PyQt6.QtWidgets import QWidget, QFileDialog, QComboBox, QVBoxLayout, QInputDialog
from PyQt6.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
import matplotlib.text as mtext
import sys
from math import ceil


sys.path.append("../")
import peaks
import misc  # Assuming this is the custom module you mentioned
import time


class ClassVisualizer(FigureCanvas):
    def __init__(self, parent=None):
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
        super().__init__(self.fig)

        # Layout / figure settings
        self.ax0.set_position([0.1, 0.1, 0.8, 0.8])
        self.ax0.set_axis_off()
        self.fig.set_dpi(30)

        # For selected events, category logic, etc.
        self.sqrtnum_traces_to_show = 4
        self.current_page = 0
        self.total_traces = 0
        self.traceoffset = 0

        # We'll store the numeric code of the currently displayed category
        self.current_category = 0
        self.clickaxindex = 0

        self.checkboxes = []  # For "same scale x", "same scale y", etc.
        self.buttons = []  # For page flipping or other UI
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

        # Initialize
        self.setup_interactive_controls()
        self.current_category = 0
        self.re_init()
        parent.tab3active = True
        # Ensure keyboard focus
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFocus()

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
        if peak_df_from_tab4:
            self.peak_df_name = peak_df_from_tab4
            with pd.HDFStore(self.parent.hdf_filepath, mode="r") as store:
                df = store[f"/peak_data/{self.peak_df_name}"]
                self.peak_df = df
                print("Loaded peak_df from Tab4 into Tab3.")
        if loadname == "Raw traces":
            self.traces = self.parent.load_raw_traces()
        else:
            hdf_filepath = self.parent.hdf_filepath
            # Open the file in read mode
            traces = {}
            with tb.open_file(hdf_filepath, mode="r") as f:
                # Navigate to the raw_traces group
                denoised_traces_grp = f.root.trace_data.denoised_traces
                for denoised_traces in denoised_traces_grp:
                    if denoised_traces._v_name == loadname:

                        # List all traces
                        trace_names = [
                            node._v_name for node in denoised_traces._f_list_nodes()
                        ]

                        # Load each trace as a numpy array
                        for name in trace_names:
                            trace = denoised_traces._f_get_child(name)
                            traces[name] = trace.read()  # Load data as a numpy array
                self.traces = traces
        if self.metadata_df is None or len(self.metadata_df) == 0:
            self.warning("No DF found in re_init for Tab3.")
            return
        if self.traces is None:
            self.warning("No processed traces found in re_init for Tab3.")
            return

        # Re-setup categories
        # Possibly remove old catbuttons first
        for b in self.catbuttons:
            b.disconnect_events()
            b.ax.remove()
        self.catbuttons = []
        self.setup_category_buttons()
        # Re-display
        self.display_traces()
        # Ensure keyboard focus
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFocus()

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
                if not hasattr(f.root, "denoising_attributes"):
                    return False
                if not hasattr(f.root.trace_data, "denoised_traces"):
                    return False
                else:
                    self.denoised_list = ["Filtered traces"]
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
        Creates checkboxes for 'Same Scale x'/'Same Scale y', a padding text box,
        page flipping buttons, etc.
        (like the old approach, but no references to shared_dict).
        """
        # Example:
        self.ax_same_scale_x = self.fig.add_axes([0.33, 0.955, 0.11, 0.04])
        self.same_scale_x_checkbox = widgets.CheckButtons(
            self.ax_same_scale_x, ["Same Scale x"], [True]
        )
        self.same_scale_x_checkbox.on_clicked(self.display_traces)
        self.checkboxes.append(self.same_scale_x_checkbox)

        self.ax_same_scale = self.fig.add_axes([0.48, 0.955, 0.11, 0.04])
        self.same_scale_checkbox = widgets.CheckButtons(
            self.ax_same_scale, ["Same Scale y"], [True]
        )
        self.same_scale_checkbox.on_clicked(self.display_traces)
        self.checkboxes.append(self.same_scale_checkbox)

        # padding
        self.ax_padding = self.fig.add_axes([0.7, 0.955, 0.15, 0.04])
        self.padding_textbox = widgets.TextBox(
            self.ax_padding, r"Padding (#points):", initial="50"
        )
        self.padding_textbox.on_submit(self.display_traces)
        self.buttons.append(self.padding_textbox)

        self.ax_recalc = self.fig.add_axes([0.53, 0.05, 0.07, 0.04])
        self.recalc_button = widgets.Button(self.ax_recalc, "Recalculate\nmetadata")
        self.recalc_button.on_clicked(self.recalculate_metadata)
        self.buttons.append(self.recalc_button)

        # Increase/Decrease
        self.ax_increase = self.fig.add_axes([0.62, 0.05, 0.05, 0.04])
        self.increase_button = widgets.Button(
            self.ax_increase, f"show {(self.sqrtnum_traces_to_show+1)**2}\ntraces"
        )
        self.increase_button.on_clicked(self.increase_traces)
        self.buttons.append(self.increase_button)

        self.ax_decrease = self.fig.add_axes([0.69, 0.05, 0.05, 0.04])
        self.decrease_button = widgets.Button(
            self.ax_decrease, f"show {(self.sqrtnum_traces_to_show-1)**2} \ntraces"
        )
        self.decrease_button.on_clicked(self.decrease_traces)
        self.buttons.append(self.decrease_button)

        # Page flipping
        self.ax_prev = self.fig.add_axes([0.75, 0.05, 0.05, 0.04])
        self.prev_button = widgets.Button(self.ax_prev, "Prev Page \n (Q/<-)")
        self.prev_button.on_clicked(self.prev_page)
        self.buttons.append(self.prev_button)

        self.ax_next = self.fig.add_axes([0.82, 0.05, 0.05, 0.04])
        self.next_button = widgets.Button(self.ax_next, "Next Page \n (E/->)")
        self.next_button.on_clicked(self.next_page)
        self.buttons.append(self.next_button)

        # Save figure if needed
        self.ax_save_fig = self.fig.add_axes([0.9, 0.955, 0.08, 0.04])
        self.save_fig_button = widgets.Button(self.ax_save_fig, "Save Fig")
        self.save_fig_button.on_clicked(self.save_fig)
        self.buttons.append(self.save_fig_button)

        self.ax_peak = self.fig.add_axes([0.03, 0.05, 0.1, 0.04])
        self.peak_button = widgets.Button(self.ax_peak, "Peak detection (P)")
        self.peak_button.on_clicked(self.run_peak_detection)
        self.buttons.append(self.peak_button)

        self.ax_denoise = self.fig.add_axes([0.9, 0.05, 0.07, 0.04])
        self.denoisechoose_btn = widgets.Button(self.ax_denoise, "Change to\ndenoised")
        self.denoisechoose_btn.on_clicked(self.on_denoisechoose_click)
        self.buttons.append(self.denoisechoose_btn)

        # add button for loading peaks
        self.ax_load_peaks = self.fig.add_axes([0.2, 0.05, 0.08, 0.04])
        self.load_peaks_button = widgets.Button(self.ax_load_peaks, "Load Peaks (L)")
        self.load_peaks_button.on_clicked(self.load_peaks)
        self.buttons.append(self.load_peaks_button)

        # add checkbox for color peaks
        self.ax_color_peaks = self.fig.add_axes([0.3, 0.05, 0.1, 0.04])
        self.color_peaks_checkbox = widgets.CheckButtons(
            self.ax_color_peaks, ["Color Peaks"], [True]
        )
        self.color_peaks_checkbox.on_clicked(self.display_traces)
        self.checkboxes.append(self.color_peaks_checkbox)

        self.ax_eventduration = self.fig.add_axes([0.41, 0.05, 0.1, 0.04])
        self.shade_duration_checkbox = widgets.CheckButtons(
            self.ax_eventduration, ["shade duration"], [True]
        )
        self.shade_duration_checkbox.on_clicked(self.display_traces)
        self.checkboxes.append(self.shade_duration_checkbox)

        # scale up the checkboxes, etc.
        for box in self.checkboxes:
            misc.increase_checkboxsize(box)

    def setup_category_buttons(self):
        """
        Builds a row (or column) of buttons, one for each category in HDF.
        We'll read them from self.parent.get_categories().
        Then we label the first one as the default and call self.display_traces().
        """
        cat_list = self.parent.get_categories()
        if not cat_list:
            self.warning("No categories found. Check your HDF file.")
            return

        # remove old catbuttons if any
        for b in self.catbuttons:
            b.disconnect_events()
            b.ax.remove()
        self.catbuttons = []

        # We'll place them vertically
        cat_index = 0
        for i, (cat_id, disp_name, is_active) in enumerate(cat_list):
            cat_count = (self.metadata_df["category"] == cat_id).sum()
            catbuttonax = self.fig.add_axes([0.005, 0.9 - 0.05 * i, 0.16, 0.04])
            button = widgets.Button(
                catbuttonax,
                disp_name + f"(n={cat_count})",
                color="white",
                hovercolor="lightgrey",
            )
            # event => we set self.current_category = cat_id, re-draw
            button.on_clicked(lambda evt, c=cat_id: self.on_change_category(c))
            self.catbuttons.append(button)
            self.fig.canvas.draw()
            if cat_id == self.current_category:
                cat_index = i

        # highlight the current category's button if you want
        if len(self.catbuttons) > 0:
            self.catbuttons[cat_index].color = "lightgrey"

    def empty_category(self):
        self.clear_axes()
        self.fig.canvas.draw()

    ##############################
    # UI Interaction
    ##############################

    def connect_events(self):
        """
        Connect mouse, keyboard, resize, and trace-click events.
        """
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.fig.canvas.mpl_connect("key_release_event", self.on_key_release)
        self.fig.canvas.mpl_connect("resize_event", self.resize_font)
        self.fig.canvas.mpl_connect("button_press_event", self.on_trace_click)

    def on_key_press(self, event):
        """
        Key press logic:
        - SHIFT/CTRL toggling
        - 'p' -> print self.parent.selected
        - 'l' -> print len(self.parent.selected)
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

        import string

        if isinstance(event.inaxes, widgets.TextBox):
            return  # skip if user is typing in a text box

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
                cat_code = 11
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
            plot = True
        elif key == "e" or key == "right":
            self.next_page(event)
            plot = True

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
                    self.catbuttons[i].label.set_text(disp_name + f"(n={cat_count})")

        if plot:
            self.display_traces()
            self.fig.canvas.draw_idle()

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
        self.fig.canvas.draw_idle()

    def on_change_category(self, cat_id):
        """
        Called when user clicks a category button.
        Re-color the old cat button, highlight the new one, reset pagination,
        then display the new category's traces.
        """
        oldcat = self.current_category
        self.current_category = cat_id

        # Re-color old/new category buttons
        cat_list = self.parent.get_categories()
        cat_ids = [c[0] for c in cat_list]
        if oldcat in cat_ids:
            old_i = cat_ids.index(oldcat)
            self.catbuttons[old_i].color = "white"
        if cat_id in cat_ids:
            new_i = cat_ids.index(cat_id)
            self.catbuttons[new_i].color = "lightgrey"

        self.current_page = 0
        if self.current_category == 11 or self.current_category == 12:
            scalebar = False
        else:
            scalebar = True
        self.display_traces(scalebar=scalebar)
        self.fig.canvas.draw_idle()

    def on_denoisechoose_click(self, event):
        """
        Opens a dropdown menu to choose one of the groups of denoised traces or the original processed traces.
        """
        if self.is_data_denoised():
            loadname, ok = QInputDialog.getItem(
                None,
                "Select trace group",
                "Choose group of traces",
                self.denoised_list,
                0,
            )
            if ok:
                self.re_init(loadname=loadname)

        else:
            loadname, ok = QInputDialog.getItem(
                None,
                "Select trace group",
                "Choose group of traces",
                ["Filtered traces"],
                0,
            )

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
        self.increase_button.label.set_text(
            f"show {(self.sqrtnum_traces_to_show+1)**2}\ntraces"
        )
        self.decrease_button.label.set_text(
            f"show {(self.sqrtnum_traces_to_show-1)**2}\ntraces"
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
            self.display_traces()

    def prev_page(self, event):
        if self.current_page > 0:
            self.current_page -= 1
            self.display_traces()
        elif self.current_page == 0 and self.traceoffset > 0:
            self.traceoffset = 0
            self.display_traces()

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
            f"Traces {lowerbound}-{upperbound} out of {self.total_traces}",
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
        if self.same_scale_checkbox.get_status()[0]:
            self.set_same_scale_y()  # sets self.miny, self.maxy across all displayed traces

        # 6) Same-scale logic for X
        if self.same_scale_x_checkbox.get_status()[0]:
            self.minx = 0
            lengths_to_display = [len(trace) for trace in self.traces_to_display]
            self.maxx = np.max(lengths_to_display)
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
        self.fig.canvas.draw()

    def prepare_traces_to_display(self):
        """
        Based on self.current_category, we gather row indices from self.metadata_df where df["category"] == self.current_category.
        Then we do page slicing based on self.current_page, self.sqrtnum_traces_to_show, etc.
        We store the waveforms in self.traces_to_display, also track their length in self.lengths_to_display if needed.
        We also create self.indices_to_display for referencing them in on_trace_click.
        """
        if (
            not hasattr(self, "metadata_df")
            or self.metadata_df is None
            or not hasattr(self, "traces")
        ):
            self.warning("No data to display. Possibly not loaded or in memory.")
            return

        # 1) Find the subset of row indices for the chosen category
        cat_indices = self.metadata_df.index[
            self.metadata_df["category"] == self.current_category
        ]
        cat_indices = cat_indices.to_list()  # convert to a Python list
        self.total_traces = len(cat_indices)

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
        # load the traces from the hdf5 file, stored in the raw_traces group
        # in the trace_data group
        # 4) sub-list for the waveforms
        self.traces_to_display = [self.traces[f"trace_{i}"] for i in indices_to_display]

        # store the actual row indices that correspond to these waveforms
        self.indices_to_display = cat_indices[lowind:highind]

    def clear_axes(self):
        """
        Remove all old subplots from the axcontainer.
        """
        if len(self.axcontainer) > 0:
            for axarray in self.axcontainer:
                for ax in axarray:
                    if isinstance(ax, plt.Axes):
                        ax.remove()
        self.axcontainer = np.zeros(
            (self.sqrtnum_traces_to_show, self.sqrtnum_traces_to_show), dtype=object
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
        for ny in range(ns):
            for nx in range(ns):
                if counter < self.countcap:
                    if replot_only:
                        ax = self.axcontainer[nx, ny]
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
                        start=start_idx,
                        stop=stop_idx,
                        same_scale_x=self.same_scale_x_checkbox.get_status()[0],
                        same_scale_y=self.same_scale_checkbox.get_status()[0],
                        index=True,
                        indexnumber=trace_idx,
                        spinecolor=spinecolor,
                        scalebar=scalebar,
                    )
                    # check if the color peaks checkbox is active
                    cat = self.current_category
                    if cat != 11 and cat != 12:
                        if self.color_peaks_checkbox.get_status()[0] and hasattr(
                            self, "peak_df"
                        ):
                            self.color_peaks(rawtrace, trace_idx, ax)
                        if self.shade_duration_checkbox.get_status()[0]:
                            self.shade_duration(rawtrace, trace_idx, ax)
                    counter += 1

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
        top_values = np.zeros(len(x_vals))
        ax.fill_between(
            x_vals,
            rawtrace[leftindex : rightindex + 1],
            top_values,
            color="lightgrey",
            alpha=0.4,
        )

    def color_peaks(self, rawtrace, trace_idx, ax):
        """
        Color the peaks in the trace based on the peak_df.
        """
        # get the indices where trace_idx is present in the trace_id column in df
        peak_indices = self.peak_df.index[self.peak_df["trace_id"] == trace_idx]  #
        offset = self.metadata_df.at[trace_idx, "cut_start"]
        import matplotlib.cm as cm

        colors = cm.rainbow(np.linspace(0, 1, len(peak_indices)))
        for i, p in enumerate(peak_indices):
            leftindex = int(self.peak_df.at[p, "left_index"] + offset)
            rightindex = int(self.peak_df.at[p, "right_index"] + offset)
            # Get the values at the left and right indices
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
                alpha=0.5,
            )

    def create_single_subplot(self, nx, ny):
        """
        Creates one sub-Axes using inset_axes, positions it in a grid.
        Returns the new Axes object. We store it in self.axcontainer[nx, ny].
        """
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes

        xoffset = 0.1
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
        start,
        stop,
        same_scale_x=False,
        same_scale_y=False,
        index=False,
        indexnumber=None,
        normalbuffer=250,
        average_rawtrace_init=100,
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

        padding = int(self.padding_textbox.text)
        if (start - stop + 2 * padding) > len(rawtrace):
            self.warning("Padding too large for trace. Please reduce padding.")

        # optional baseline shift
        if average_rawtrace_init > 0 and len(rawtrace) > average_rawtrace_init:
            shift = np.mean(rawtrace[:average_rawtrace_init])
            rawtrace = rawtrace - shift

        if (stop - start) == 0:
            # fallback
            start = normalbuffer
            stop = len(rawtrace) - normalbuffer

        # slice + pad
        rawtrace_cut = rawtrace[
            max(0, start - padding) : min(stop + padding, len(rawtrace))
        ]

        x = np.arange(len(rawtrace))
        xcut = x[max(0, start - padding) : min(stop + padding, len(rawtrace))]

        ax.plot(xcut, rawtrace_cut, color="black")
        ax.set_ylim(
            np.abs(self.miny * 1.05) * np.sign(self.miny) * forexportfactor,
            np.abs(self.maxy * 1.05) * np.sign(self.maxy),
        )

        if len(xcut) > 0:
            if same_scale_x:
                # e.g. we define offset = (self.maxx - len(rawtrace)) / 2
                offset = (self.maxx - len(rawtrace)) / 2
                x0 = padding - 50 - offset
                x1 = self.maxx + 50 - padding - offset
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
                0.95,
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
        self.fig.canvas.draw_idle()

    def save_fig(self, event):
        dialog = misc.SaveFigureDialog(
            self, self.indices_to_display, self.parent.selected
        )
        if dialog.exec():
            print("File saved.")

    def run_peak_detection(self, event):
        dialog = peaks.PeakAnalysisDialog(self)
        if dialog.exec():
            print("Peak detection done.")
            # toggle the peak checkbox
            self.color_peaks_checkbox.set_active(0)

    def load_peaks(self, event=None):
        # open dialog which has a button for every dataframe that exists in
        # the peak folder in the hdf file
        dialog = peaks.LoadPeaksDialog(self)
        x = dialog.run(peakbutton=True)
        if x == "Load2" or x == "Load1":
            self.color_peaks_checkbox.set_active(0)
            if x == "Load2":
                dialog.exec()

    def recalculate_metadata(self, event=None):
        for i in range(len(self.metadata_df)):
            # check for category
            cat = self.metadata_df.at[i, "category"]
            if cat == 11 or cat == 12:
                continue
            # get current start and end

            start = self.metadata_df.at[i, "start"]
            end = self.metadata_df.at[i, "stop"]
            if not np.isnan(start) and not np.isnan(end):
                start = int(start)
                end = int(end)
                trace = self.traces[f"trace_{i}"]
                cut_trace = trace[start:end]
                mean_ = cut_trace.mean()
                peak_ = cut_trace.min()
                ECD = -(end - start) * mean_
                self.metadata_df.at[i, "Mean event current (nA)"] = mean_
                self.metadata_df.at[i, "Peak current value (nA)"] = peak_
                self.metadata_df.at[i, "Event charge deficit (fC)"] = ECD
        print(
            "Successfully recalculated metadata (Mean/peak event current (nA), Event charge deficit (ECD))"
        )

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
        Exports a grid of subplots, each containing one trace from 'indices',
        to a PNG/SVG/PDF file (depending on extension).
        We do not reference shared_dict; we rely on:
        - self.traces[trace_index] for the waveform
        - self.metadata_df['start_idx'][trace_index], self.metadata_df['stop_idx'][trace_index] if needed
        - self.plot_trace(...) to do the actual plotting logic
        """
        import matplotlib.pyplot as plt
        from math import ceil

        num_plots = len(indices)
        grid_size = ceil(num_plots**0.5)

        # Create the figure for saving
        fig, axes = plt.subplots(
            grid_size, grid_size, figsize=(8 * stretching_factor, 8), squeeze=False
        )
        axes = axes.flatten()

        for idx, trace_index in enumerate(indices):
            ax = axes[idx]

            # 1) Load the waveform from self.traces
            if trace_index < 0 or trace_index >= len(self.traces):
                print(f"Skipping invalid trace index {trace_index}")
                continue
            rawtrace = self.traces[f"trace_{trace_index}"]

            # 2) Determine start/stop if you store them in the df
            if (
                "start_idx" in self.metadata_df.columns
                and "stop_idx" in self.metadata_df.columns
            ):
                start = int(self.metadata_df.at[trace_index, "start_idx"])
                stop = int(self.metadata_df.at[trace_index, "stop_idx"])
            else:
                start = 0
                stop = len(rawtrace)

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
                start,
                stop,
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
        self.parent.save_hdf()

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
            self.parent.tab_widget.setCurrentIndex(3)
            self.parent.plot4.re_init(traceindex, 2, initial_init=True)
        else:
            # switch to tab 4
            self.parent.tab_widget.setCurrentIndex(3)
            self.parent.plot4.re_init(traceindex, 2, initial_init=True)
