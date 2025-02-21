import numpy as np
import pickle
import tables as tb
import pandas as pd
from PyQt6.QtWidgets import QWidget, QFileDialog, QComboBox, QVBoxLayout
from PyQt6.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
import matplotlib.text as mtext
import sys
from math import ceil

sys.path.append("./FTV/")
import misc  # Assuming this is the custom module you mentioned


class ClassVisualizer(FigureCanvas):
    def __init__(self, parent=None):
        # We'll do minimal setup, then call initial_init() if data is processed
        self.parent = parent
        self.ctrl_is_pressed = False
        self.shift_is_pressed = False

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
        self.selected = []
        self.sqrtnum_traces_to_show = 4
        self.current_page = 0
        self.total_traces = 0
        self.traceoffset = 0

        # We'll store the numeric code of the currently displayed category
        self.current_category = 0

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
        self.initial_init()
        parent.tab3active = True
        # Ensure keyboard focus
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFocus()

    ##############################
    # Initialization and setup
    ##############################

    def initial_init(self):
        """
        Called once if data is processed. We load the DataFrame and the processed traces,
        build the UI controls, and pick a default category to display.
        """
        # 2) Setup the interactive controls for scale checkboxes, page flipping, etc.
        self.setup_interactive_controls()
        self.current_category = 0
        self.re_init()
        self.initiated = True

    def re_init(self):
        """
        Called every time we return to Tab3 from another tab.
        We re-load the DF and the processed traces,
        re-setup the category buttons if needed,
        and re-display the current category.
        """
        self.df = self.parent.load_metadata_df()
        self.traces = self.parent.load_raw_traces()
        if self.df is None or len(self.df) == 0:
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

        # Increase/Decrease
        self.ax_increase = self.fig.add_axes([0.55, 0.05, 0.05, 0.04])
        self.increase_button = widgets.Button(
            self.ax_increase, f"show {(self.sqrtnum_traces_to_show+1)**2}\ntraces"
        )
        self.increase_button.on_clicked(self.increase_traces)
        self.buttons.append(self.increase_button)

        self.ax_decrease = self.fig.add_axes([0.62, 0.05, 0.05, 0.04])
        self.decrease_button = widgets.Button(
            self.ax_decrease, f"show {(self.sqrtnum_traces_to_show-1)**2} \ntraces"
        )
        self.decrease_button.on_clicked(self.decrease_traces)
        self.buttons.append(self.decrease_button)

        # Page flipping
        self.ax_prev = self.fig.add_axes([0.75, 0.05, 0.05, 0.04])
        self.prev_button = widgets.Button(self.ax_prev, "<")
        self.prev_button.on_clicked(self.prev_page)
        self.buttons.append(self.prev_button)

        self.ax_next = self.fig.add_axes([0.82, 0.05, 0.05, 0.04])
        self.next_button = widgets.Button(self.ax_next, ">")
        self.next_button.on_clicked(self.next_page)
        self.buttons.append(self.next_button)

        # Save figure if needed
        self.ax_save_fig = self.fig.add_axes([0.9, 0.955, 0.08, 0.04])
        self.save_fig_button = widgets.Button(self.ax_save_fig, "Save Fig")
        self.save_fig_button.on_clicked(
            lambda x: misc.SaveFigureDialog(
                self, self.indices_to_display, self.selected
            )
        )
        self.buttons.append(self.save_fig_button)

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
        for i, (cat_id, disp_name, is_active) in enumerate(cat_list):
            cat_count = (self.df["category"] == cat_id).sum()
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

        # highlight the first category's button if you want
        if len(self.catbuttons) > 0:
            self.catbuttons[self.current_category].color = "lightgrey"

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
        - 'p' -> print self.selected
        - 'l' -> print len(self.selected)
        - 'delete' -> set category=10 for selected (remove them)
        - digits (0..9) -> re-assign selected events to that category
        - 'r' -> clear selection
        We then re-display the traces if needed.
        """
        if not hasattr(self, "df") or self.df is None or len(self.df) == 0:
            self.warning("Data not loaded. Please load data first.")
            return

        import string
        from matplotlib.widgets import TextBox

        if isinstance(event.inaxes, TextBox):
            return  # skip if user is typing in a text box

        key = event.key
        assign = False
        plot = False

        # SHIFT/CTRL
        if key == "control":
            self.ctrl_is_pressed = True
        if key == "shift":
            self.shift_is_pressed = True

        # Print info
        if key == "p":
            print("Selected indices:", self.selected)
        if key == "l":
            print("Number of selected:", len(self.selected))

        # Delete -> remove selected => set category=10
        if key == "delete":
            if len(self.selected) > 0:
                self.remove_selected()
                plot = True

        # 'r' => clear selection
        if key == "r":
            self.selected.clear()
            plot = True

        # If user pressed 0..9 => assign category
        if key in string.digits:
            cat_code = int(key)
            assign = True
            plot = True

        if assign and len(self.selected) > 0:
            self.assign_category_to_selected(cat_code)
            # If cat_code not in known categories, open a creation dialog if you want
            known_cat_ids = [c[0] for c in self.parent.get_categories()]  # from HDF
            if cat_code not in known_cat_ids:
                self.open_category_dialog_tab3(cat_code)
            # If you want to update label logic, do so here
        cat_list = self.parent.get_categories()
        for i, (cat_id, disp_name, is_active) in enumerate(cat_list):
            cat_count = (self.df["category"] == cat_id).sum()
            self.catbuttons[i].label.set_text(disp_name + f"(n={cat_count})")
        if plot:
            self.display_traces()
            self.fig.canvas.draw_idle()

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
        Re-assigns category=cat_code to each selected row in self.df.
        If you still have 'nonremovable_categories', skip them if needed.
        """
        if (
            hasattr(self, "nonremovable_categories")
            and cat_code in self.nonremovable_categories
        ):
            print(f"Category {cat_code} is non-removable.")
            return

        for idx in self.selected:
            # Make sure idx is valid
            if idx < 0 or idx >= len(self.df):
                continue
            self.df.at[idx, "category"] = cat_code
        # update the category button labels

    def remove_selected(self):
        """
        'Removing' selected => set category=10 (or any code you consider removed).
        """
        if len(self.selected) == 0:
            return
        for idx in self.selected:
            if idx >= 0 and idx < len(self.df):
                self.df.at[idx, "category"] = 10  # 10 => removed
        self.selected.clear()

    def on_trace_click(self, event):
        """
        If user clicks on a subplot's Axes, toggle that trace's selection.
        If ctrl isn't pressed, we clear selection first.
        """
        if event.inaxes is None or len(self.axcontainer) == 0:
            return
        if not self.ctrl_is_pressed:
            self.selected.clear()

        # We rely on self.indices_to_display from e.g. display_traces
        for nx in range(self.sqrtnum_traces_to_show):
            for ny in range(self.sqrtnum_traces_to_show):
                ax = self.axcontainer[nx, ny]
                if isinstance(ax, plt.Axes):
                    # which trace is in this Axes?
                    if nx * self.sqrtnum_traces_to_show + ny < len(
                        self.indices_to_display
                    ):
                        trace_index = self.indices_to_display[
                            ny * self.sqrtnum_traces_to_show + nx
                        ]
                        if ax == event.inaxes:
                            if trace_index in self.selected:
                                self.selected.remove(trace_index)
                            else:
                                self.selected.append(trace_index)
                        color = "red" if trace_index in self.selected else "white"
                        self.update_spine_color(nx, ny, color)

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
        self.display_traces()
        self.fig.canvas.draw_idle()

    def resize_font(self, event):
        fig_width, fig_height = self.fig.get_size_inches()
        base_font_size = 4  # Base font size for a standard figure size
        scaling_factor = 6  # Adjust this factor to scale the font size
        new_font_size = base_font_size * (fig_width / scaling_factor)
        for txt in self.fig.findobj(lambda x: isinstance(x, mtext.Text)):
            txt.set_fontsize(new_font_size)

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

    def display_traces(self, samescale=None, replot_only=False):
        """
        Display the sub-grid of traces for the currently selected category.
        Respects the 'same_scale_x'/'same_scale_y' checkboxes for x/y axis scaling.
        """
        # If we haven't set a current_category, or no DF/traces loaded, just return
        if self.current_category is None:
            return

        # 1) Check how many events belong to self.current_category
        cat_indices = self.df.index[self.df["category"] == self.current_category]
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
        self.create_subplots(replot_only)

        # 8) Show how many are displayed vs. total
        self.shown_numbers()

        # 9) Optionally resize fonts
        self.resize_font(None)

        # 10) Force a re-draw
        self.fig.canvas.draw()

    def prepare_traces_to_display(self):
        """
        Based on self.current_category, we gather row indices from self.df where df["category"] == self.current_category.
        Then we do page slicing based on self.current_page, self.sqrtnum_traces_to_show, etc.
        We store the waveforms in self.traces_to_display, also track their length in self.lengths_to_display if needed.
        We also create self.indices_to_display for referencing them in on_trace_click.
        """
        if not hasattr(self, "df") or self.df is None or not hasattr(self, "traces"):
            self.warning("No data to display. Possibly not loaded or in memory.")
            return

        # 1) Find the subset of row indices for the chosen category
        cat_indices = self.df.index[self.df["category"] == self.current_category]
        cat_indices = cat_indices.to_list()  # convert to a Python list
        self.total_traces = len(cat_indices)

        # 3) page slicing
        ns = self.sqrtnum_traces_to_show
        lowind = self.current_page * (ns**2) + self.traceoffset
        highind = min(
            self.total_traces, (self.current_page + 1) * (ns**2) + self.traceoffset
        )
        # get indices of all traces in this category from the dataframe
        indices = self.df.index[self.df["category"] == self.current_category]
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

    def create_subplots(self, replot_only=False):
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
                    if "start_idx" in self.df.columns and "stop_idx" in self.df.columns:
                        start_idx = self.df.at[trace_idx, "start_idx"]
                        stop_idx = self.df.at[trace_idx, "stop_idx"]

                    # highlight the spine if it's selected
                    spinecolor = trace_idx in self.selected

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
                    )
                    counter += 1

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
            np.abs(self.miny * 1.05) * np.sign(self.miny),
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
            t = ax.text(
                0.5,
                0.95,
                str(indexnumber),
                horizontalalignment="center",
                verticalalignment="center",
                transform=ax.transAxes,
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
    ):
        """
        Exports a grid of subplots, each containing one trace from 'indices',
        to a PNG/SVG/PDF file (depending on extension).
        We do not reference shared_dict; we rely on:
        - self.traces[trace_index] for the waveform
        - self.df['start_idx'][trace_index], self.df['stop_idx'][trace_index] if needed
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
            rawtrace = self.traces[trace_index]

            # 2) Determine start/stop if you store them in the df
            if "start_idx" in self.df.columns and "stop_idx" in self.df.columns:
                start = int(self.df.at[trace_index, "start_idx"])
                stop = int(self.df.at[trace_index, "stop_idx"])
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
            )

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

    def warning(self, msg):
        """Wrapper to display warning messages."""
        print("Warning:", msg)
        if hasattr(self.parent, "show_warning"):
            self.parent.show_warning(msg)
        else:
            from PyQt6.QtWidgets import QMessageBox

            QMessageBox.warning(None, "Warning", msg)
