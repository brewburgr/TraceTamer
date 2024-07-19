import numpy as np
import pickle
from PyQt6.QtWidgets import QWidget, QFileDialog, QComboBox, QVBoxLayout
from PyQt6.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
import misc  # Assuming this is the custom module you mentioned


class ClassVisualizer(FigureCanvas):
    def __init__(self, dict0, parent=None):
        self.ctrl_is_pressed = False
        self.shift_is_pressed = False
        plt.close("all")
        self.fig, self.ax0 = plt.subplots(1, 1)
        self.axcontainer = [[]]
        self.fig.canvas.mpl_disconnect(self.fig.canvas.manager.key_press_handler_id)
        super().__init__(self.fig)
        self.ax0.set_position([0.1, 0.1, 0.8, 0.8])
        self.ax0.set_axis_off()
        self.fig.set_dpi(30)
        self.dict0 = dict0
        self.parent = parent
        print(len(self.dict0["0"]))
        print(len(self.dict0["3"]))
        print(self.dict0["active_categories_labels"])
        self.selected = []
        self.sqrtnum_traces_to_show = 4
        self.current_page = 0
        self.total_traces = 0
        self.traceoffset = 0
        self.current_category = "0"
        self.checkboxes = []
        self.buttons = []
        self.catbuttons = []
        self.texts = []
        self.scalebartexts = []
        self.plots = []
        self.custom_scale = []
        self.connect_events()
        self.start_point = (0, 0)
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
        if self.dict0["processed"]:
            self.setup_interactive_controls()
            self.parent.tab3active = True
        else:
            self.parent.load_dict(None)
            if self.dict0["processed"]:
                self.setup_interactive_controls()
                self.parent.tab3active = True
            else:
                print("Earlyness")
                self.parent.show_warning(
                    "Data not loaded/not processed. Please load data/dict first."
                )
                self.parent.tab_widget.setCurrentIndex(0)

        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFocus()
        self.nonremovable_categories = []

    def connect_events(self):
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.fig.canvas.mpl_connect("key_release_event", self.on_key_release)
        self.fig.canvas.mpl_connect("resize_event", self.resize_font)
        self.fig.canvas.mpl_connect(
            "button_press_event", lambda event: self.on_trace_click(event)
        )

    def on_key_press(self, event):
        if len(self.dict0) < 2:
            self.parent.show_warning(
                "Data not loaded/not processed. Please load data/dict first."
            )
            return
        if isinstance(event.inaxes, widgets.TextBox):
            return
        key = event.key
        assign = False
        plot = False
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
            plot = True
        if key == "r":
            self.selected = []
        if key.isdigit():
            n = int(key)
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
                if n not in [x[0] for x in self.dict0["active_categories_labels"]]:
                    self.open_category_dialog_tab3()
                self.update_labels()
        if plot:
            self.display_traces()
            self.fig.canvas.draw_idle()

    def on_key_release(self, event):
        key = event.key
        if key == "control":
            self.ctrl_is_pressed = False
        if key == "shift":
            self.shift_is_pressed = False
        return True

    def remove_selected(self):
        if self.selected:
            for s in self.selected:
                if s not in self.dict0["removed_traces"]:
                    self.dict0["removed_traces"].append(s)
                    self.dataset_lowdim.mask[s] = np.ones(
                        self.dataset_lowdim.shape[1], dtype=bool
                    )
                    self.dict0["traces_processed"].mask[s] = np.ones(
                        self.dict0["traces_processed"].shape[1], dtype=bool
                    )
            self.selected.clear()

    def update_init_combo(self):
        texts = [x[1] for x in self.dict0["active_categories_labels"]]
        textsshort = [x[:2] for x in texts]
        for i in range(len(texts)):
            if self.combo.itemText(i)[:2] not in textsshort:
                self.combo.addItem(texts[i])
        self.update_combobox_geometry(0.2, 0.05, 0, 0)
        self.combo.show()
        self.combo.currentIndexChanged.connect(self.on_change)

    def setup_interactive_controls(self):
        self.ax_same_scale = self.fig.add_axes([0.45, 0.955, 0.11, 0.04])
        self.same_scale_checkbox = widgets.CheckButtons(
            self.ax_same_scale, ["Same Scale"], [True]
        )
        self.same_scale_checkbox.on_clicked(self.display_traces)
        self.checkboxes.append(self.same_scale_checkbox)

        self.ax_padding = self.fig.add_axes([0.7, 0.955, 0.15, 0.04])
        self.padding_textbox = widgets.TextBox(
            self.ax_padding, r"Padding (#points):", initial="50"
        )
        self.padding_textbox.on_submit(self.display_traces)
        self.buttons.append(self.padding_textbox)

        self.ax_increase = self.fig.add_axes([0.55, 0.05, 0.05, 0.04])
        self.increase_button = widgets.Button(self.ax_increase, "+")
        self.increase_button.on_clicked(self.increase_traces)
        self.buttons.append(self.increase_button)

        self.ax_decrease = self.fig.add_axes([0.62, 0.05, 0.05, 0.04])
        self.decrease_button = widgets.Button(self.ax_decrease, "-")
        self.decrease_button.on_clicked(self.decrease_traces)
        self.buttons.append(self.decrease_button)

        self.ax_prev = self.fig.add_axes([0.75, 0.05, 0.05, 0.04])
        self.prev_button = widgets.Button(self.ax_prev, "<")
        self.prev_button.on_clicked(self.prev_page)
        self.buttons.append(self.prev_button)

        self.ax_next = self.fig.add_axes([0.82, 0.05, 0.05, 0.04])
        self.next_button = widgets.Button(self.ax_next, ">")
        self.next_button.on_clicked(self.next_page)
        self.buttons.append(self.next_button)

        self.ax_load = self.fig.add_axes([0.25, 0.955, 0.08, 0.04])
        self.load_button = widgets.Button(self.ax_load, "Load Dict")
        self.load_button.on_clicked(self.load_dict)
        self.buttons.append(self.load_button)

        self.ax_save = self.fig.add_axes([0.35, 0.955, 0.08, 0.04])
        self.save_button = widgets.Button(self.ax_save, "Save Dict")
        self.save_button.on_clicked(self.save_dict)
        self.buttons.append(self.save_button)

        self.setup_category_buttons()

        for box in self.checkboxes:
            misc.increase_checkboxsize(box)

    def setup_category_buttons(self):
        active_category_indices = [x[0] for x in self.dict0["active_categories_labels"]]
        active_category_labels = [x[1] for x in self.dict0["active_categories_labels"]]
        for i in range(len(self.catbuttons)):
            self.catbuttons[i].ax.remove()
        self.catbuttons = np.zeros((len(active_category_indices),), dtype=object)
        for i, n in enumerate(active_category_indices):
            catbuttonax = self.fig.add_axes([0.005, 0.9 - 0.05 * i, 0.16, 0.04])
            button = widgets.Button(
                catbuttonax,
                active_category_labels[i],
                color="white",
                hovercolor="lightgrey",
            )

            button.label.set_ha("left")
            button.label.set_x(0.02)
            button.on_clicked(
                lambda event, get_text=str(n): self.on_change(event, get_text)
            )
            self.catbuttons[i] = button
            self.fig.canvas.draw()
        self.catbuttons[0].color = "lightgrey"
        self.current_category = "0"
        self.display_traces()

    def update_combobox_geometry(self, x_width, y_width, x_start, y_start):
        canvas_width = self.width()
        canvas_height = self.height()
        combo_width = int(canvas_width * x_width)
        combo_height = int(canvas_height * y_width)
        combo_x = int(canvas_width * x_start)
        combo_y = int(canvas_height * y_start)
        self.combo.setGeometry(combo_x, combo_y, combo_width, combo_height)

    def run_code(self, text):
        exec(text)

    def resize_font(self, event):
        fig_width, fig_height = self.fig.get_size_inches()
        base_font_size = 4
        scaling_factor = 5
        new_font_size = base_font_size * (fig_width / scaling_factor)
        for axarray in self.axcontainer:
            for axx in axarray:
                if isinstance(axx, plt.Axes):
                    axx.xaxis.label.set_size(new_font_size)
                    axx.yaxis.label.set_size(new_font_size)
                    axx.title.set_size(new_font_size)
                    for label in axx.get_xticklabels() + axx.get_yticklabels():
                        label.set_size(new_font_size)
                    if (
                        axx.get_legend() is not None
                        and len(axx.get_legend().get_texts()) > 0
                    ):
                        axx.legend().get_texts()[0].set_size(new_font_size)
        for btn in self.buttons:
            btn.label.set_fontsize(new_font_size)
            if isinstance(btn, widgets.TextBox):
                btn.text_disp.set_fontsize(new_font_size)
        for btn in self.catbuttons:
            btn.label.set_fontsize(new_font_size * 0.7)
        for box in self.checkboxes:
            if isinstance(box, tuple):
                box[1].labels[0].set_size(new_font_size)
            else:
                box.labels[0].set_size(new_font_size)
        for txt in self.texts:
            txt.set_fontsize(new_font_size)
        for txt in self.scalebartexts:
            txt.set_fontsize(new_font_size * 0.7)
        self.draw()

    def open_category_dialog_tab3(self):
        self.dialog = misc.CategoryDialog()
        self.dialog.category_submitted.connect(self.create_category)
        self.dialog.exec()

    def create_category(self, label=None, n=None, checked=True):
        if n is None:
            n = self.n
        if n in [x[0] for x in self.dict0["active_categories_labels"]]:
            return
        else:
            label = str(n) + ": " + label
            inserted = False
            for i, nn in enumerate(
                [x[0] for x in self.dict0["active_categories_labels"]]
            ):
                if not inserted:
                    if n < nn:
                        self.dict0["active_categories_labels"].insert(i, (n, label))
                        inserted = True
        if not inserted:
            self.dict0["active_categories_labels"].append(n, label)
        self.setup_category_buttons()

    def update_labels(self):
        for i, n in enumerate([x[0] for x in self.dict0["active_categories_labels"]]):
            newlabelend = " (n=" + str(len(self.dict0[str(n)])) + ")"
            newlabel = (
                self.dict0["active_categories_labels"][i][1].split(" (n=")[0]
                + newlabelend
            )
            self.dict0["active_categories_labels"][i] = (n, newlabel)
            self.catbuttons[i].label.set_text(newlabel)

    def on_change(self, event, get_text="combo_changed"):
        oldcat = self.current_category
        if get_text == "combo_changed":
            selected_item = self.combo.currentText()
            selected_cat = selected_item.split(":")[0].split(" ")[0]
            self.current_category = selected_cat
        else:
            selected_cat = get_text
        if oldcat != selected_cat:
            indices = [x[0] for x in self.dict0["active_categories_labels"]]
            oldindex = indices.index(int(oldcat))
            newindex = indices.index(int(selected_cat))
            self.catbuttons[oldindex].color = "white"
            self.catbuttons[newindex].color = "lightgrey"
            self.current_category = selected_cat
            self.current_page = 0
            self.sqrtnum_traces_to_show = min(
                int(np.sqrt(len(self.dict0[selected_cat]))) + 1, 4
            )
            if len(self.dict0[selected_cat]) == 0:
                self.empty_category()
            else:
                self.display_traces()
                if hasattr(self, "emptytext"):
                    self.texts.remove(self.emptytext)
                    self.emptytext.remove()
        self.fig.canvas.draw()

    def empty_category(self):
        self.clear_axes()
        if hasattr(self, "emptytext"):
            self.texts.remove(self.emptytext)
            self.emptytext.remove()
        self.emptytext = self.fig.text(
            0.5, 0.5, "No traces in this category", ha="center"
        )
        self.texts.append(self.emptytext)
        self.fig.canvas.draw()

    def customscale(self, text):
        if self.current_category is None:
            return
        t2 = text.replace("[", "")
        splittext = t2.split(",")
        if len(splittext) != 4:
            print(
                "Please enter 4 numbers in the format [xmin = 0 , xmax = 1000 , ymin = -1  , ymax = 0.1 ]"
            )
            return
        processednumbers = [
            float(
                t.replace(" ", "")
                .replace("xmin=", "")
                .replace("xmax=", "")
                .replace("ymin=", "")
                .replace("ymax=", "")
            )
            for t in splittext
        ]
        self.custom_scale = processednumbers
        self.display_traces()

    def display_traces(self, samescale=None):
        if self.current_category is None:
            return
        if len(self.dict0[self.current_category]) == 0:
            return
        self.scalebartexts = []
        self.prepare_traces_to_display()
        self.clear_axes()
        if self.same_scale_checkbox.get_status()[0]:
            self.set_custom_scale()
        self.create_subplots()
        self.shown_numbers()
        self.resize_font(None)
        self.fig.canvas.draw()

    def shown_numbers(self):
        if hasattr(self, "numbertext"):
            self.texts.remove(self.numbertext)
            self.numbertext.remove()
        lowerbound = (
            self.current_page * self.sqrtnum_traces_to_show**2 + 1 + self.traceoffset
        )
        upperbound = min(lowerbound + self.countcap - 1, self.total_traces)
        self.numbertext = self.fig.text(
            0.81,
            0.02,
            f"Traces {lowerbound}-{upperbound} out of {self.total_traces}",
            ha="center",
        )
        self.texts.append(self.numbertext)

    def prepare_traces_to_display(self):
        ns = self.sqrtnum_traces_to_show
        lowind = self.current_page * ns**2 + self.traceoffset
        highind = min(
            len(self.dict0[self.current_category]),
            (self.current_page + 1) * ns**2 + self.traceoffset,
        )
        self.countcap = highind - lowind
        traces_category = [
            self.dict0["traces"][n0] for n0 in self.dict0[self.current_category]
        ]
        lengths_category = self.dict0["lengths"][self.dict0[self.current_category]]
        self.total_traces = len(traces_category)
        self.traces_to_display = traces_category[lowind:highind]
        self.lengths_to_display = lengths_category[lowind:highind]
        self.indices_to_display = self.dict0[self.current_category][lowind:highind]

    def clear_axes(self):
        if len(self.axcontainer) > 0:
            for axarray in self.axcontainer:
                for ax in axarray:
                    if isinstance(ax, plt.Axes):
                        ax.remove()
        self.axcontainer = np.zeros(
            (self.sqrtnum_traces_to_show, self.sqrtnum_traces_to_show), dtype=object
        )

    def set_custom_scale(self):
        if len(self.custom_scale) == 4:
            self.minx, self.maxx, self.miny, self.maxy = self.custom_scale
        else:
            self.miny = min([np.min(trace) for trace in self.traces_to_display])
            self.maxy = max([np.max(trace) for trace in self.traces_to_display])
            self.minx = 0
            self.maxx = np.max(self.lengths_to_display)

    def create_subplots(self):
        ns = self.sqrtnum_traces_to_show
        counter = 0
        for ny in range(ns):
            for nx in range(ns):
                if counter < self.countcap:
                    ax = self.create_single_subplot(nx, ny)
                    self.plot_trace(ax, self.traces_to_display[counter], counter)
                    counter += 1

    def create_single_subplot(self, nx, ny):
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

    def plot_trace(self, ax, rawtrace, counter, index=True):
        if not self.same_scale_checkbox.get_status()[0]:
            self.miny = np.min(rawtrace)
            self.maxy = np.max(rawtrace)
            self.minx = 0
            self.maxx = len(rawtrace)
        padding = int(self.padding_textbox.text)
        start, stop = self.dict0["startstopindices"][self.indices_to_display[counter]]
        if start - stop + 2 * padding > len(rawtrace):
            self.parent.show_warning(
                "Padding too large for trace. Please reduce padding."
            )
        rawtrace_cut = rawtrace[start - padding : stop + padding]
        x = np.linspace(self.minx, self.maxx, len(rawtrace))
        xcut = x[start - padding : stop + padding]
        ax.plot(xcut, rawtrace_cut, color="black")
        ax.set_ylim(
            np.abs(self.miny * 1.05) * np.sign(self.miny),
            np.abs(self.maxy * 1.05) * np.sign(self.maxy),
        )
        ax.set_xlim(xcut[0], xcut[-1])
        textx, texty = misc.get_plot_scale_bar(
            rawtrace_cut,
            ax,
            Y0_float=0.9,
            X0_float=0.45,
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
                str(self.indices_to_display[counter]),
                horizontalalignment="center",
                verticalalignment="center",
                transform=ax.transAxes,
            )
            self.texts.append(t)
        if self.indices_to_display[counter] in self.selected:
            for spine in ax.spines.values():
                spine.set_edgecolor("red")
                spine.set_linewidth(2)
                spine.set_linestyle("-")
        else:
            for spine in ax.spines.values():
                spine.set_edgecolor("white")

    def on_trace_click(self, event):
        if event.inaxes is None or len(self.axcontainer) == 0:
            return
        if not self.ctrl_is_pressed:
            self.selected.clear()
        for nx in range(self.sqrtnum_traces_to_show):
            for ny in range(self.sqrtnum_traces_to_show):
                ax = self.axcontainer[nx, ny]
                if isinstance(ax, plt.Axes):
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

    def update_spine_color(self, nx, ny, color):
        for spine in self.axcontainer[nx, ny].spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2 if color == "red" else 1)
        self.fig.canvas.draw_idle()

    def change_page_offset(self, type):
        minindex = self.sqrtnum_traces_to_show**2 * self.current_page + self.traceoffset
        if type == "increase":
            self.sqrtnum_traces_to_show += 1
            self.traceoffset = minindex % self.sqrtnum_traces_to_show**2
            self.current_page = minindex // self.sqrtnum_traces_to_show**2
        elif type == "decrease":
            self.sqrtnum_traces_to_show -= 1
            self.traceoffset = minindex % self.sqrtnum_traces_to_show**2
            self.current_page = minindex // self.sqrtnum_traces_to_show**2

    def increase_traces(self, event):
        self.change_page_offset(type="increase")
        self.display_traces()

    def decrease_traces(self, event):
        self.change_page_offset(type="decrease")
        self.display_traces()

    def next_page(self, event):
        if (
            self.current_page + 1
        ) * self.sqrtnum_traces_to_show**2 + self.traceoffset < self.total_traces:
            self.current_page += 1
            self.display_traces()

    def prev_page(self, event):
        if self.current_page > 0:
            self.current_page -= 1
            self.display_traces()
        elif self.current_page == 0 and self.traceoffset > 0:
            self.traceoffset = 0
            self.display_traces()

    def load_dict(self, event):
        filename, _ = QFileDialog.getOpenFileName(
            None, "Open file", "", "Pickle files (*.pkl)"
        )
        if filename:
            with open(filename, "rb") as file:
                self.dict0 = pickle.load(file)
            self.on_change(event=None, get_text="0")

    def save_dict(self, event):
        filename, _ = QFileDialog.getSaveFileName(
            None, "Save file", "", "Pickle files (*.pkl)"
        )
        if filename:
            with open(filename, "wb") as file:
                pickle.dump(self.dict0, file)
