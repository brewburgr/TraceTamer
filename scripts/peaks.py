# Standard Library Imports
import inspect
import numpy as np
import pandas as pd
import misc

from PyQt6.QtWidgets import (
    QDialog,
    QLabel,
    QComboBox,
    QLineEdit,
    QPushButton,
    QMessageBox,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
    QScrollArea,
    QMainWindow,
    QCheckBox,
    QProgressDialog,
    QGridLayout,
    QGroupBox,
)
from PyQt6.QtCore import Qt, QEvent
from PyQt6.QtWidgets import QApplication
import tables as tb
import scipy
import pyqtgraph as pg

#
# SciPy for peak detection algorithm
from scipy.signal import find_peaks

'''
Rorys code
@dataclass
class Algorithm:
    name: str
    function: Callable
    args: Dict[str, Any]
    description: str
    dialog_options: Dict[str, Any]

def new_algorithm_dialog(algorithm: Algorithm):
    ...

    for opt in algorithm.dialog_options:
        if opt == "dropdown":
            dialog.add_dropdown(opt, algorithm.dialog_options[opt])
        elif opt == "number":
            ...
        elif opt == "dropdown":
            ...

    return Qdialog

    def test_create_hdf(self):
        """Test function to create a new HDF5 file."""
        self.create_hdf()
        self.unlock_tabs()
        assert 
'''


class PeakAnalysisDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.setWindowTitle("Peak analysis")
        self.setMinimumWidth(900)
        self.main_layout = QGridLayout(self)

        # Column 1: scope and trace source.
        selection_widget = QWidget()
        selection_layout = QVBoxLayout(selection_widget)
        self.selection_label = QLabel("Run peak analysis on on")
        self.selection_dropdown = QComboBox()
        self.selection_dropdown.addItems(
            ["Current Category", "Selected traces", "All traces"]
        )
        selection_layout.addWidget(self.selection_label)
        selection_layout.addWidget(self.selection_dropdown)

        self.traces_label = QLabel("Traces")
        self.traces_dropdown = QComboBox()
        self.refresh_trace_sources()
        selection_layout.addWidget(self.traces_label)
        selection_layout.addWidget(self.traces_dropdown)

        self.maxpeak_label = QLabel("Maximum number of peaks:")
        self.maxpeak_input = QLineEdit("None")
        selection_layout.addWidget(self.maxpeak_label)
        selection_layout.addWidget(self.maxpeak_input)

        self.preview_scope_label = QLabel("Preview traces")
        self.preview_scope_dropdown = QComboBox()
        self.preview_scope_dropdown.addItems(["Current category", "All traces"])
        selection_layout.addWidget(self.preview_scope_label)
        selection_layout.addWidget(self.preview_scope_dropdown)
        selection_layout.addStretch()
        self.main_layout.addWidget(selection_widget, 0, 0)

        # Column 2: scipy.find_peaks and its collapsible parameters.
        self.algorithm_group = QGroupBox("Peak algorithm")
        algorithm_layout = QVBoxLayout(self.algorithm_group)
        self.filetype_label = QLabel("Algorithm:")
        self.filetype_dropdown = QComboBox()
        self.filetype_dropdown.addItem("scipy.find_peaks")
        algorithm_layout.addWidget(self.filetype_label)
        algorithm_layout.addWidget(self.filetype_dropdown)

        self.algorithm = find_peaks
        self.args = self.get_args()
        self.lineedits = []
        self.algorithm_more_widget = QWidget()
        algorithm_more_layout = QGridLayout(self.algorithm_more_widget)
        algorithm_more_layout.setContentsMargins(0, 0, 0, 0)
        visible_algorithm_layout = QGridLayout()
        visible_row = 0
        advanced_row = 0
        defaults = {"height": 0.1, "prominence": 0.05, "width": 5, "rel_height": 0.3}
        for arg, default in self.args:
            arg_label = QLabel(arg.replace("_", " ").title())
            arg_input = QLineEdit(str(defaults.get(arg, default)))
            arg_input.setObjectName(arg)
            self.lineedits.append(arg_input)
            if arg in {"prominence", "width"}:
                visible_algorithm_layout.addWidget(arg_label, visible_row, 0)
                visible_algorithm_layout.addWidget(arg_input, visible_row, 1)
                visible_row += 1
            else:
                algorithm_more_layout.addWidget(arg_label, advanced_row, 0)
                algorithm_more_layout.addWidget(arg_input, advanced_row, 1)
                advanced_row += 1
        algorithm_layout.addLayout(visible_algorithm_layout)
        self.algorithm_more_widget.setVisible(False)
        algorithm_layout.addWidget(self.algorithm_more_widget)
        self.algorithm_more_button = QPushButton("▼ More parameters")
        self.algorithm_more_button.clicked.connect(self.toggle_algorithm_parameters)
        algorithm_layout.addWidget(self.algorithm_more_button)
        algorithm_layout.addStretch()
        self.main_layout.addWidget(self.algorithm_group, 0, 1)

        # Column 3: custom peak-width calculation and advanced settings.
        self.peakwidth_group = QGroupBox("Peak-width calculation")
        peakwidth_layout = QVBoxLayout(self.peakwidth_group)
        self.run_peakwidth_checkbox = QCheckBox("Custom peakwidth calculation")
        self.run_peakwidth_checkbox.setChecked(True)
        peakwidth_layout.addWidget(self.run_peakwidth_checkbox)

        self.peakwidth_maxsteps_label = QLabel("Peak-width maximum steps:")
        self.peakwidth_maxsteps_input = QLineEdit("80")
        peakwidth_layout.addWidget(self.peakwidth_maxsteps_label)
        peakwidth_layout.addWidget(self.peakwidth_maxsteps_input)

        self.peakwidth_tolerance_label = QLabel("Peak-width number of strides:")
        self.peakwidth_tolerance_input = QLineEdit("2")
        peakwidth_layout.addWidget(self.peakwidth_tolerance_label)
        peakwidth_layout.addWidget(self.peakwidth_tolerance_input)

        self.peakwidth_more_widget = QWidget()
        peakwidth_more_layout = QVBoxLayout(self.peakwidth_more_widget)
        peakwidth_more_layout.setContentsMargins(0, 0, 0, 0)

        self.maxpeakwidth_label = QLabel("Recalculate peak width if larger than:")
        self.maxpeakwidth_input = QLineEdit("100")
        peakwidth_more_layout.addWidget(self.maxpeakwidth_label)
        peakwidth_more_layout.addWidget(self.maxpeakwidth_input)

        self.peakwidth_smoothing_label = QLabel("Peak-width smoothing:")
        self.peakwidth_smoothing_input = QLineEdit("5")
        peakwidth_more_layout.addWidget(self.peakwidth_smoothing_label)
        peakwidth_more_layout.addWidget(self.peakwidth_smoothing_input)
        self.duplicate_tolerance_label = QLabel("Duplicate peak tolerance:")
        self.duplicate_tolerance_input = QLineEdit("10")
        peakwidth_more_layout.addWidget(self.duplicate_tolerance_label)
        peakwidth_more_layout.addWidget(self.duplicate_tolerance_input)
        self.peakwidth_more_widget.setVisible(False)
        peakwidth_layout.addWidget(self.peakwidth_more_widget)
        self.peakwidth_more_button = QPushButton("▼ More parameters")
        self.peakwidth_more_button.clicked.connect(self.toggle_peakwidth_parameters)
        peakwidth_layout.addWidget(self.peakwidth_more_button)
        peakwidth_layout.addStretch()
        self.main_layout.addWidget(self.peakwidth_group, 0, 2)

        self.parameter_explanation_button = QPushButton("Parameter explanation")
        self.parameter_explanation_button.clicked.connect(
            self.show_parameter_explanation
        )
        self.main_layout.addWidget(self.parameter_explanation_button, 1, 1, 1, 2)

        self.preview_plot = pg.PlotWidget(title="Peak preview")
        self.preview_plot.setMinimumHeight(300)
        self.preview_plot.setBackground("w")
        preview_item = self.preview_plot.getPlotItem()
        preview_item.setLabel("left", "Current (nA)", color="k")
        preview_item.setLabel("bottom", "Data points", color="k")
        preview_item.getAxis("left").setPen("k")
        preview_item.getAxis("bottom").setPen("k")
        preview_item.getAxis("left").setTextPen("k")
        preview_item.getAxis("bottom").setTextPen("k")
        self.main_layout.addWidget(self.preview_plot, 2, 0, 1, 3)

        self.previous_preview_button = QPushButton("← Previous trace (Q)")
        self.previous_preview_button.clicked.connect(self.previous_preview_trace)
        self.main_layout.addWidget(self.previous_preview_button, 3, 0)

        self.trial_preview_button = QPushButton("Trial on current trace")
        self.trial_preview_button.clicked.connect(self.trial_on_current_trace)
        self.main_layout.addWidget(self.trial_preview_button, 3, 1)

        self.next_preview_button = QPushButton("Next trace → (E)")
        self.next_preview_button.clicked.connect(self.next_preview_trace)
        self.main_layout.addWidget(self.next_preview_button, 3, 2)

        self.run_button = QPushButton("Run")
        self.run_button.clicked.connect(self.run_analysis)
        self.main_layout.addWidget(self.run_button, 4, 0, 1, 3)
        for column in range(3):
            self.main_layout.setColumnStretch(column, 1)

        self.preview_trace_ids = []
        self.preview_position = 0
        self.preview_scope_dropdown.currentTextChanged.connect(
            self.refresh_preview_indices
        )
        self.traces_dropdown.currentTextChanged.connect(self.update_preview_trace)
        self.refresh_preview_indices()
        self.installEventFilter(self)
        for child in self.findChildren(QWidget):
            child.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.KeyPress:
            if event.key() == Qt.Key.Key_Q:
                self.previous_preview_trace()
                return True
            if event.key() == Qt.Key.Key_E:
                self.next_preview_trace()
                return True
            # trial peak when pressing spacebar
            if event.key() == Qt.Key.Key_Space:
                self.trial_on_current_trace()
                return True
        return super().eventFilter(watched, event)

    def refresh_trace_sources(self):
        """Mirror Tab 3's raw/denoised trace-source choices."""
        current_source = self.traces_dropdown.currentText() or "Raw traces"
        sources = ["Raw traces"]
        if self.parent.is_data_denoised():
            sources.extend(
                name for name in self.parent.denoised_list if name != "Raw traces"
            )

        self.traces_dropdown.clear()
        self.traces_dropdown.addItems(sources)
        if current_source in sources:
            self.traces_dropdown.setCurrentText(current_source)

    def load_selected_trace_source(self, source, indices):
        """Load only the requested event IDs from the selected HDF trace source."""
        trace_ids = [int(index) for index in indices]
        if source == "Raw traces":
            return self.parent.parent.load_raw_traces(mode="selected", ids=trace_ids)

        hf_path = self.parent.parent.hdf_filepath
        traces = {}
        with tb.open_file(hf_path, mode="r") as f:
            denoised_root = f.root.trace_data.denoised_traces
            if not hasattr(denoised_root, source):
                raise ValueError(f"Trace source no longer exists: {source}")
            source_group = denoised_root._f_get_child(source)
            for trace_id in trace_ids:
                node_name = f"trace_{trace_id}"
                if hasattr(source_group, node_name):
                    traces[node_name] = source_group._f_get_child(node_name).read()
        return traces

    def refresh_preview_indices(self, *_args):
        """Build the navigable event list for the selected preview scope."""
        if self.preview_scope_dropdown.currentText() == "Current category":
            category = self.parent.current_category
            indices = self.parent.metadata_df.index[
                self.parent.metadata_df["category"] == category
            ]
        else:
            indices = self.parent.metadata_df.index[
                ~self.parent.metadata_df["category"].isin([11, 12])
            ]

        self.preview_trace_ids = [int(index) for index in indices]
        self.preview_position = 0
        self.update_preview_trace()

    def current_preview_trace_id(self):
        if not self.preview_trace_ids:
            return None
        self.preview_position %= len(self.preview_trace_ids)
        return self.preview_trace_ids[self.preview_position]

    def previous_preview_trace(self):
        if self.preview_trace_ids:
            self.preview_position = (self.preview_position - 1) % len(
                self.preview_trace_ids
            )
            self.update_preview_trace()

    def next_preview_trace(self):
        if self.preview_trace_ids:
            self.preview_position = (self.preview_position + 1) % len(
                self.preview_trace_ids
            )
            self.update_preview_trace()

    def update_preview_trace(self, *_args, run_trial=False):
        """Display the current trace, optionally with trial peak shading."""
        self.preview_plot.clear()
        trace_id = self.current_preview_trace_id()
        if trace_id is None:
            self.preview_plot.setTitle("Peak preview — no traces in this scope")
            return

        source = self.traces_dropdown.currentText()
        try:
            traces = self.load_selected_trace_source(source, [trace_id])
            trace = np.asarray(traces[f"trace_{trace_id}"], dtype=float)
        except (
            KeyError,
            AttributeError,
            FileNotFoundError,
            ValueError,
            tb.NoSuchNodeError,
        ):
            self.preview_plot.setTitle(
                f"Peak preview — trace {trace_id} unavailable in {source}"
            )
            return

        plot_item = self.preview_plot.getPlotItem()
        plot_item.plot(np.arange(len(trace)), trace, pen=pg.mkPen("k", width=1))
        plot_item.setTitle(
            f"Peak preview — event {trace_id} "
            f"({self.preview_position + 1}/{len(self.preview_trace_ids)})"
        )

        if not run_trial:
            plot_item.autoRange()
            return

        try:
            args = self.get_algorithm_arguments()
            cut_start = self.parent.metadata_df.at[trace_id, "cut_start"]
            offset = 0 if pd.isna(cut_start) else max(0, int(cut_start))
            analysis_trace = trace[offset:].copy()
            peak_data, _ = self.run_findpeaks(
                analysis_trace,
                args,
                trace_id,
                source,
                return_labels=True,
            )

            if self.run_peakwidth_checkbox.isChecked():
                for peak in peak_data:
                    left = self.find_peak_lims(analysis_trace, peak[5], mode="left")
                    right = self.find_peak_lims(analysis_trace, peak[6], mode="right")
                    if abs(left - peak[5]) < 150 and abs(right - peak[6]) < 150:
                        peak[5], peak[6] = left, right

            peak_count = len(peak_data)
            for number, peak in enumerate(peak_data):
                left = max(0, int(peak[5]) + offset)
                right = min(len(trace) - 1, int(peak[6]) + offset)
                if right <= left:
                    continue
                x_values = np.arange(left, right + 1)
                y_bottom = trace[left : right + 1]
                y_top = np.interp(
                    x_values,
                    [left, right],
                    [y_bottom[0], y_bottom[-1]],
                )
                bottom_curve = pg.PlotDataItem(x_values, y_bottom)
                top_curve = pg.PlotDataItem(x_values, y_top)
                color = pg.intColor(number, hues=max(peak_count, 1), alpha=120)
                plot_item.addItem(
                    pg.FillBetweenItem(
                        bottom_curve,
                        top_curve,
                        brush=pg.mkBrush(color),
                    )
                )

            plot_item.setTitle(f"Peak preview — event {trace_id}: {peak_count} peak(s)")
            plot_item.autoRange()
        except Exception as exc:
            QMessageBox.warning(self, "Preview failed", str(exc))

    def trial_on_current_trace(self):
        self.update_preview_trace(run_trial=True)

    def toggle_algorithm_parameters(self):
        expanded = not self.algorithm_more_widget.isVisible()
        self.algorithm_more_widget.setVisible(expanded)
        self.algorithm_more_button.setText(
            "▲ Fewer parameters" if expanded else "▼ More parameters"
        )

    def toggle_peakwidth_parameters(self):
        expanded = not self.peakwidth_more_widget.isVisible()
        self.peakwidth_more_widget.setVisible(expanded)
        self.peakwidth_more_button.setText(
            "▲ Fewer parameters" if expanded else "▼ More parameters"
        )

    def show_parameter_explanation(self):
        """Explain peak detection and peak-width settings in simple language."""
        text = (
            "SCIPY PEAK DETECTION\n\n"
            "Prominence\n"
            "How far a peak must stand out from the signal around it. Increasing it "
            "removes small bumps and keeps clearer peaks. Sensible range: 0.01-0.5; "
            "0.05-0.15 is a useful starting range.\n\n"
            "Width\n"
            "Minimum peak width in data points. Increase it to ignore narrow spikes; "
            "decrease it to retain short peaks. Sensible range: 1-50; default 5.\n\n"
            "Height\n"
            "Minimum peak height after the trace is inverted. Increase it to keep only "
            "deeper events. Sensible values depend on signal scale; start near 0.1.\n\n"
            "Threshold\n"
            "Required vertical difference from neighbouring points. Use None normally, "
            "or a small positive value to reject locally flat peaks.\n\n"
            "Distance\n"
            "Minimum gap between peaks in points. Closer peaks are merged by keeping "
            "the stronger one. Use None or roughly the shortest expected peak spacing.\n\n"
            "wlen\n"
            "Window used to measure prominence. Use None for the whole trace, or an odd "
            "number wider than a typical peak to make the measurement more local.\n\n"
            "Relative height\n"
            "Level used by SciPy to measure width. Range: 0-1; 0.5 measures near "
            "half-prominence, while larger values produce wider measurements.\n\n"
            "Plateau size\n"
            "Allowed length of a flat peak top. Usually use None; set a point range only "
            "when flat-topped peaks should be selected.\n\n"
            "CUSTOM PEAK-WIDTH CALCULATION\n\n"
            "Run Max' peakwidth\n"
            "Enables the custom boundary search after SciPy finds each peak. Turn it off "
            "to keep SciPy's original left and right width positions.\n\n"
            "Recalculate if larger than\n"
            "Widths above this many points are recalculated with a wider search. "
            "Sensible range: 50-300; default 100.\n\n"
            "Maximum steps\n"
            "Maximum distance searched from a peak for each boundary. Increase it for "
            "wide peaks, at the cost of more computation. Sensible range: 10-100.\n\n"
            "Number of strides\n"
            "How many consecutive gradient checks confirm a boundary. Increase it for "
            "smoother, wider boundaries. Sensible range: 1-10; default 2.\n\n"
            "Smoothing\n"
            "Amount of smoothing used during the boundary search. Increase it for noisy "
            "traces, but large values can hide short features. Sensible range: 1-15.\n\n"
            "Duplicate peak tolerance\n"
            "Peaks closer than this many points are treated as duplicates. Increase it "
            "to merge nearby detections. Sensible range: 1-50; default 10."
        )
        algorithm_marker = "SCIPY PEAK DETECTION\n\n"
        peakwidth_marker = "CUSTOM PEAK-WIDTH CALCULATION\n\n"
        algorithm_text, peakwidth_text = text.split(peakwidth_marker, maxsplit=1)
        algorithm_text = algorithm_text.removeprefix(algorithm_marker)

        dialog = QDialog(self)
        dialog.setWindowTitle("Peak parameter explanation")
        dialog.resize(950, 600)
        dialog_layout = QGridLayout(dialog)

        explanation_columns = (
            ("SciPy peak detection", algorithm_text),
            ("Custom peak-width calculation", peakwidth_text),
        )
        for column, (title, explanation) in enumerate(explanation_columns):
            group = QGroupBox(title)
            group_layout = QVBoxLayout(group)

            explanation_label = QLabel(explanation)
            explanation_label.setWordWrap(True)
            explanation_label.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
            )
            explanation_label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )

            scroll_area = QScrollArea()
            scroll_area.setWidgetResizable(True)
            scroll_area.setFrameShape(QScrollArea.Shape.NoFrame)
            scroll_area.setWidget(explanation_label)
            group_layout.addWidget(scroll_area)

            dialog_layout.addWidget(group, 0, column)
            dialog_layout.setColumnStretch(column, 1)

        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.accept)
        dialog_layout.addWidget(close_button, 1, 0, 1, 2)
        dialog.exec()

    def get_args(self):
        sig = inspect.signature(self.algorithm)
        all_args = []
        for name, param in sig.parameters.items():
            all_args.append(
                (name, param.default)
                if param.default is not inspect.Parameter.empty
                else (name, None)
            )
        # remove x from arguments
        all_args = all_args[1:]
        return all_args

    def get_algorithm_arguments(self):
        """Read the currently visible and advanced SciPy parameter fields."""
        args = {}
        for arg, default in self.args:
            arg_input = self.findChild(QLineEdit, arg)
            if arg_input is None:
                args[arg] = default
                continue
            value = arg_input.text()
            try:
                value = float(value)
            except ValueError:
                pass
            if value == "None":
                value = None
            args[arg] = value
        return args

    def run_analysis(self):
        args = self.get_algorithm_arguments()

        print(args)
        # run algorithm
        if self.selection_dropdown.currentText() == "Current Category":
            # get categories of dataframe
            c = self.parent.current_category
            indices = self.parent.metadata_df[
                self.parent.metadata_df["category"] == c
            ].index
        elif self.selection_dropdown.currentText() == "Selected traces":
            indices = self.parent.parent.selected
        elif self.selection_dropdown.currentText() == "All traces":
            indices = self.parent.metadata_df[
                self.parent.metadata_df["category"] != 11
            ].index
        indices = [int(index) for index in indices]
        if not indices:
            QMessageBox.warning(self, "No traces", "No traces were selected.")
            return

        dataset = self.traces_dropdown.currentText()
        try:
            traces = self.load_selected_trace_source(dataset, indices)
        except (
            AttributeError,
            FileNotFoundError,
            ValueError,
            tb.NoSuchNodeError,
        ) as exc:
            QMessageBox.warning(
                self, "Unable to load traces", f"Could not load {dataset}: {exc}"
            )
            return
        # create df to store peak data in easy append mode
        allpeaks_global = []
        labels = None

        # Create and configure progress dialog
        progress = QProgressDialog(
            "Analyzing peaks...", "Cancel", 0, len(indices), self
        )
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)  # Show immediately
        progress.setValue(0)

        # Track if user cancelled
        cancelled = False

        for n, i in enumerate(indices):
            # Update progress dialog
            progress.setValue(n)
            progress.setLabelText(f"Processing trace {n+1} of {len(indices)} (ID: {i})")

            # Process events to update the dialog and check for cancellation
            QApplication.processEvents()

            # Check if user cancelled
            if progress.wasCanceled():
                cancelled = True
                break

            trace_name = f"trace_{i}"
            if trace_name not in traces:
                print(f"Skipping missing trace {i} in {dataset}")
                continue
            trace = np.asarray(traces[trace_name], dtype=float).copy()
            tracestart = self.parent.metadata_df.at[i, "cut_start"]
            if pd.isna(tracestart) and "start" in self.parent.metadata_df:
                tracestart = self.parent.metadata_df.at[i, "start"]
            offset = 0 if pd.isna(tracestart) else max(0, int(tracestart))
            if offset >= len(trace):
                print(f"Skipping trace {i}: cut_start {offset} is outside the trace")
                continue
            trace = trace[offset:]
            # all data is stored in format "trace_id", "peak_id", "peak_position", "peak_heights", "prominences", "left_index", "right_index"
            if self.algorithm == find_peaks:
                if labels is None:
                    data, labels = self.run_findpeaks(
                        trace, args, i, dataset, return_labels=True
                    )
                else:
                    data = self.run_findpeaks(trace, args, i, dataset)
                if len(data) == 0:
                    print(f"No peaks found in trace {i}")
                elif len(labels) != len(data[0]):
                    print("Length not matching")
                    print(i, labels, data[0])
                # if checkbox is checked, run peakwidth
                if self.run_peakwidth_checkbox.isChecked():
                    for nn, d in enumerate(data):
                        left = self.find_peak_lims(trace, d[5], mode="left")
                        right = self.find_peak_lims(trace, d[6], mode="right")
                        # print(data[nn], left, right)
                        if (
                            abs(left - data[nn][5]) < 150
                            and abs(right - data[nn][6]) < 150
                        ):
                            data[nn][5] = left
                            data[nn][6] = right
                        # recalculate integral with new left and right limits
                        integral = misc.calc_integral(
                            -trace[int(data[nn][5]) : int(data[nn][6])],
                            misc.us_per_sample(self.parent.parent.sample_rate_khz),
                        )
                        data[nn][7] = integral
            allpeaks_global.extend(data)

        # Close progress dialog
        progress.setValue(len(indices))
        progress.close()

        # If user cancelled, don't proceed with saving
        if cancelled:
            print("Peak analysis cancelled by user.")
            return
        if labels is None:
            QMessageBox.warning(
                self,
                "No traces available",
                f"None of the requested traces were found in {dataset}.",
            )
            return
        # create df from allpeaks_globals with labels
        df = pd.DataFrame(allpeaks_global, columns=labels)
        if hasattr(self.parent, "peak_df"):
            # open saving/appending prompt
            self.prompt_peak_df(df)
        else:
            self.parent.peak_df = df
            self.parent.parent.save_peak_df(object=self)
        # Return a successful dialog result so Tab 3 enables and redraws the
        # peak overlay. QDialog.close() reports a rejected result instead.
        self.accept()

    def check_interpeakdistance(self, peaks, properties):
        # check if peaks are too close to each other
        # get value from textfield
        duplicate_tolerance = self.duplicate_tolerance_input.text().strip()
        if duplicate_tolerance.isdigit():
            duplicate_tolerance = int(duplicate_tolerance)
            if len(peaks) > 1:
                for n in range(len(peaks) - 1, 0, -1):  # Iterate backwards
                    if peaks[n] - peaks[n - 1] < duplicate_tolerance:
                        peaks = np.delete(peaks, n - 1)
                        properties["peak_heights"] = np.delete(
                            properties["peak_heights"], n - 1
                        )
                        properties["prominences"] = np.delete(
                            properties["prominences"], n - 1
                        )
                        if "left_ips" in properties and "right_ips" in properties:
                            properties["left_ips"] = np.delete(
                                properties["left_ips"], n - 1
                            )
                            properties["right_ips"] = np.delete(
                                properties["right_ips"], n - 1
                            )
        return peaks, properties

    def check_peakwidth(self, peaks, properties, trace):
        maxwidth = self.maxpeakwidth_input.text().strip()
        if maxwidth.isdigit():
            maxwidth = int(maxwidth)
            for n, peak in enumerate(peaks):
                if (
                    abs(properties["right_ips"][n] - properties["left_ips"][n])
                    > maxwidth
                ):
                    left, right = self.find_peak_lims(
                        trace, peak, mode="both", maxstepsfactor=2
                    )
                    properties["left_ips"][n] = left
                    properties["right_ips"][n] = right
        return peaks, properties

    def run_findpeaks(
        self, trace, args, i, dataset, return_labels=False, printpeaks=False
    ):
        trace *= -1
        peaks, properties = find_peaks(trace, **args)
        if printpeaks:
            print(peaks)
            print(properties["peak_heights"])
            print(properties["prominences"])
        # delete peaks if they are too close to each other - i.e. for every peak,
        # check if the previous peak is within 10 points of the current peak, and if so
        # delete it
        peaks, properties = self.check_interpeakdistance(peaks, properties)
        # check if peaks are too wide
        peaks, properties = self.check_peakwidth(peaks, properties, trace)
        peaks = np.array(peaks)
        # get integrals of peaks
        # add integrals to properties
        properties.setdefault("integral (fC)", [])
        for n_peak, p in enumerate(peaks):
            # get left and right index of peak
            # offset = self.parent.metadata_df.at[i, "cut_start"]
            left_index = int(properties["left_ips"][n_peak])
            right_index = int(properties["right_ips"][n_peak])
            # calculate integral of peak
            integral = misc.calc_integral(
                -trace[left_index:right_index],
                misc.us_per_sample(self.parent.parent.sample_rate_khz),
            )
            # add integral to properties
            properties["integral (fC)"].append(integral)
        # Choose a metric for sorting peaks: prioritize 'height' then 'prominence'
        # Build the peakdata dictionary with dynamic column names
        if return_labels:
            col_labels = ["trace_id", "peak_id", "peak_position"]
            for key in properties:
                if key in [
                    "peak_heights",
                    "prominences",
                    "left_ips",
                    "right_ips",
                    "integral (fC)",
                ]:
                    if key == "left_ips":
                        col_labels.append("left_index")
                    elif key == "right_ips":
                        col_labels.append("right_index")
                    else:
                        col_labels.append(key)
            col_labels.append("Dataset")
            col_labels.append("modified_tab4")

        if len(peaks) == 0:
            allpeaks = []
        else:
            try:
                if "prominences" in properties and np.any(properties["prominences"]):
                    sort_metric = np.array(properties["prominences"])
                elif "peak_heights" in properties and np.any(
                    properties["peak_heights"]
                ):
                    sort_metric = np.array(properties["peak_heights"])

                # Sort peaks by the chosen metric in descending order
                sorted_idx = np.argsort(sort_metric)[::-1]

                # Get the maximum number of peaks to keep from the QLineEdit input
                try:
                    n_maxpeak = int(self.maxpeak_input.text())
                except ValueError:
                    n_maxpeak = len(peaks)  # fallback if input is not an integer
                if n_maxpeak > len(peaks):
                    n_maxpeak = len(peaks)

                # Select the top n_maxpeak peaks based on the metric
                top_peak_idx = sorted_idx[:n_maxpeak]

                # Re-sort these selected peaks by their actual position in the trace (ascending)
                order_by_position = np.argsort(peaks[top_peak_idx])
                top_peak_idx = top_peak_idx[order_by_position]

                # Loop over the selected peaks: count is the order among selected peaks (starting at 1)
                allpeaks = []
                for count, peak_index in enumerate(top_peak_idx):
                    # Build a list for parts of the column name:
                    # - Trace identifier (you could use a specific trace id; here we use the peak index for simplicity)
                    # - The order (npeak)
                    # - The peak position
                    peaklist = []
                    peaklist.append(i)
                    peaklist.append(count)
                    peaklist.append(peaks[peak_index])
                    # peaklist.append(peak_index)
                    for key in properties:
                        if key in [
                            "peak_heights",
                            "prominences",
                            "left_ips",
                            "right_ips",
                            "integral (fC)",
                        ]:
                            # Append the property value for this peak; rounding can be applied if needed
                            peaklist.append(properties[key][peak_index])
                    peaklist.append(dataset)
                    peaklist.append("Original")
                    allpeaks.append(peaklist)
            except UnboundLocalError:

                allpeaks = []
        if return_labels:
            return allpeaks, col_labels
        else:
            return allpeaks

    def find_peak_lims(self, dt0, peak_loc, mode="both", maxstepsfactor=1):
        strikes_total = 0
        lftdlt = 0
        lftlim = None
        lgrad = 0

        rgtdlt = 0
        rgtlim = None
        rgrad = 0
        if mode == "both":
            rgtdone = False
            lftdone = False
        elif mode == "left":
            rgtdone = True
            lftdone = False
        elif mode == "right":
            rgtdone = False
            lftdone = True
        else:
            self.parent.warning("Invalid peak limit mode. Defaulting to 'both'.")
            rgtdone = False
            lftdone = False
        peak_loc = int(peak_loc)

        # First find left limit
        # get values from textboxes
        peakwidth_tolerance = self.peakwidth_tolerance_input.text().strip()
        peakwidth_smoothing = self.peakwidth_smoothing_input.text().strip()
        peakwidth_maxsteps = self.peakwidth_maxsteps_input.text().strip()

        if not peakwidth_tolerance.isdigit():
            peakwidth_tolerance = 2
            self.warning("Peakwidth tolerance must be an integer. Defaulting to 2.")
        else:
            peakwidth_tolerance = int(peakwidth_tolerance)
        if not peakwidth_smoothing.isdigit():
            peakwidth_smoothing = 5
            self.warning("Peakwidth smoothing must be an integer. Defaulting to 5.")
        else:
            peakwidth_smoothing = int(peakwidth_smoothing)

        if not peakwidth_maxsteps.isdigit():
            peakwidth_maxsteps = None
            self.warning("Peakwidth maxsteps must be an integer. Defaulting to None.")
        else:
            peakwidth_maxsteps = int(peakwidth_maxsteps) * maxstepsfactor
        # perform smoothing
        dt = scipy.ndimage.gaussian_filter(dt0, sigma=peakwidth_smoothing)
        strikes = peakwidth_tolerance
        while not lftdone:
            lftdlt += 1
            if peak_loc - lftdlt <= 0:
                lftlim = 0
                lftdone = True
            else:
                lgradnew = (dt[peak_loc - lftdlt] - dt[peak_loc - lftdlt + 1]) / np.abs(
                    (dt[peak_loc - lftdlt] - dt[peak_loc - lftdlt + 1])
                )
                if lgradnew * lgrad < 0:
                    strikes_total += 1
                    if strikes_total >= strikes:
                        lftlim = peak_loc - lftdlt + 1 + strikes_total
                        lftdone = True
                else:
                    strikes_total = 0
                    lgrad = lgradnew

        strikes_total = 0

        # Finding right limit
        while not rgtdone:
            rgtdlt += 1
            if peak_loc + rgtdlt > (len(dt) - 1):
                rgtlim = len(dt) - 1
                rgtdone = True
            else:
                rgradnew = (dt[peak_loc + rgtdlt] - dt[peak_loc + rgtdlt - 1]) / np.abs(
                    (dt[peak_loc + rgtdlt] - dt[peak_loc + rgtdlt - 1])
                )
                if rgradnew * rgrad < 0:
                    strikes_total += 1
                    if strikes_total >= strikes:
                        rgtlim = peak_loc + rgtdlt - 1 - strikes_total
                        rgtdone = True
                else:
                    strikes_total = 0
                    rgrad = rgradnew
        # check if peakwidth is an integer
        if isinstance(peakwidth_maxsteps, int):
            if mode == "both" or mode == "left":
                if np.abs(lftlim - peak_loc) > int(peakwidth_maxsteps):
                    lftlim = peak_loc - int(peakwidth_maxsteps)
            if mode == "both" or mode == "right":
                if np.abs(rgtlim - peak_loc) > int(peakwidth_maxsteps):
                    rgtlim = peak_loc + int(peakwidth_maxsteps)
        if lftlim == 0:
            lftlim = 5
        if mode == "both":
            return lftlim, rgtlim
        elif mode == "left":
            return lftlim
        elif mode == "right":
            return rgtlim

    def prompt_peak_df(self, new_df):
        # Create a message box
        # check if dataframes have the same columns
        msg_box = QMessageBox()
        msg_box.setWindowTitle("Found existing peak_dataframe")
        # check that both dfs have peak_id, trace_id, left_index, right_index, peak_heights
        columns = [
            "trace_id",
            "peak_id",
            "left_index",
            "right_index",
            "peak_heights",
            "integral (fC)",
        ]
        dfcols = new_df.columns.tolist()
        parentcols = self.parent.peak_df.columns.tolist()
        # check that all columns are in the new_df
        check_columns1 = all([col in dfcols for col in columns])
        # check that all columns are in the old_df
        check_columns2 = all([col in parentcols for col in columns])

        if not check_columns1 or not check_columns2:
            msg_box.setText(
                "How would you like to proceed? \n Merging of dataframes not possible due to central missing columns"
            )
            discard_button = msg_box.addButton(
                "Overwrite old", QMessageBox.ButtonRole.ActionRole
            )
            replace_button = msg_box.addButton(
                "Keep old (choose different name)", QMessageBox.ButtonRole.ActionRole
            )
            reduced = True
        else:
            if len(dfcols) == len(parentcols) and (dfcols == parentcols):
                msg_box.setText("How would you like to proceed?")
            else:
                msg_box.setText(
                    "How would you like to proceed? \n Columns inconsistent, but merging is possible"
                )
            # Add custom buttons
            keep_button = msg_box.addButton(
                "Merge dataframes \n (overwrite indices if duplicate)",
                QMessageBox.ButtonRole.ActionRole,
            )
            keep2_button = msg_box.addButton(
                "Merge dataframes \n (keep old indices if duplicate)",
                QMessageBox.ButtonRole.ActionRole,
            )
            discard_button = msg_box.addButton(
                "Discard old", QMessageBox.ButtonRole.ActionRole
            )
            replace_button = msg_box.addButton(
                "Keep old (choose different name)", QMessageBox.ButtonRole.ActionRole
            )
            reduced = False
        # Show the message box and wait for the user's response
        msg_box.exec()
        # Action: Discard old DataFrame
        if msg_box.clickedButton() == discard_button:
            self.parent.peak_df = new_df
            self.parent.parent.save_peak_df(object=self, name="old")
            print("Old DataFrame discarded. New DataFrame is now active.")
        # Action: Save old DataFrame and replace
        elif msg_box.clickedButton() == replace_button:
            # Save old DataFrame with a timestamp
            # open promt for filename with default text
            self.parent.peak_df = new_df
            self.parent.parent.save_peak_df(object=self)
            # Replace old with new
            print("New DataFrame is now active.")
        if not reduced:
            # Action: Merge and overwrite duplicates
            if msg_box.clickedButton() == keep_button:
                # Remove duplicates from the old DataFrame
                indices = new_df["trace_id"].unique()
                self.parent.peak_df = self.parent.peak_df[
                    ~self.parent.peak_df["trace_id"].isin(indices)
                ]
                # Concatenate new data
                self.parent.peak_df = pd.concat(
                    [self.parent.peak_df, new_df], ignore_index=True, join="outer"
                )
                # sort by trace_id and peak_id
                self.parent.peak_df.sort_values(
                    by=["trace_id", "peak_id"], ignore_index=True, inplace=True
                )
                self.parent.parent.save_peak_df(object=self, name="old")
                print("Merged dataframes (overwritten duplicates).")

            # Action: Merge but keep old duplicates
            elif msg_box.clickedButton() == keep2_button:
                # Keep old duplicates by filtering out new ones that already exist
                indices = self.parent.peak_df["trace_id"].unique()
                new_df = new_df[~new_df["trace_id"].isin(indices)]
                # Concatenate only new non-duplicate data
                self.parent.peak_df = pd.concat(
                    [self.parent.peak_df, new_df], ignore_index=True, join="outer"
                )
                # sort by trace_id and peak_id
                self.parent.peak_df.sort_values(
                    by=["trace_id", "peak_id"], ignore_index=True, inplace=True
                )
                self.parent.parent.save_peak_df(object=self, name="old")
                print("Merged dataframes (kept old duplicates).")


class LoadPeaksDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.path = self.parent.parent.hdf_filepath
        # Open the HDF5 file to check for subgroups

    def run(self, peakbutton=False):
        with tb.open_file(self.path, mode="r") as f:
            if not hasattr(f.root, "peak_data"):
                if peakbutton:
                    QMessageBox.warning(
                        self,
                        "No Peak Data",
                        "No peak_data group found in HDF5. The file is probably corrupt.",
                    )
                # don't open dialog
                self.close()
                return "Load0"

            peak_data_group = f.root.peak_data
            subgroups = list(peak_data_group._v_children.keys())

            if len(subgroups) == 0:
                if peakbutton:
                    QMessageBox.warning(
                        self, "No DataFrames", "No DataFrames found in peak_data."
                    )
                return "Load0"
            elif len(subgroups) == 1:
                # Only one DataFrame, load it automatically
                df_name = subgroups[0]
                self.load_df(df_name)
                return "Load1"
            else:
                # Multiple DataFrames, create buttons for each
                # print("Found multiple subgroups:", subgroups)
                self.setWindowTitle("Load Peaks Data")
                self.setMinimumWidth(400)

                # Main Layout
                layout = QVBoxLayout(self)
                for df_name in subgroups:
                    # Load DataFrame to get details
                    store = pd.HDFStore(self.path, mode="r")
                    df = store[f"/peak_data/{df_name}"]
                    store.close()

                    # Calculate details
                    # get unique indices
                    indices = df["trace_id"].unique()
                    num_indices = len(indices)
                    total_peaks = len(df)
                    # get categories for indices
                    if "category" in df.columns:
                        categories = self.parent.metadata_df.loc[indices, "category"]
                        most_common_category = categories.mode()[0]
                    else:
                        most_common_category = "N/A"
                    # Button with details
                    button = QPushButton(
                        f"{df_name} | Indices: {num_indices} \n Total Peaks: {total_peaks} | Most Common Category: {most_common_category}"
                    )
                    button.clicked.connect(
                        lambda checked, name=df_name: self.load_df(name)
                    )
                    # Add button to layout
                    layout.addWidget(button)
                self.setLayout(layout)
                return "Load2"

    def load_df(self, df_name):
        """Load the selected DataFrame and update parent object"""
        with pd.HDFStore(self.parent.parent.hdf_filepath, mode="r") as store:
            df = store[f"/peak_data/{df_name}"]
            self.parent.peak_df = df
            print(f"Loaded peak DataFrame: {df_name}")
            QMessageBox.information(self, "Loaded", f"Loaded peak DataFrame: {df_name}")
            self.parent.peak_df_name = df_name
            # close qdialog
            self.accept()
