# main.py
import sys
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
    QTabWidget,
    QFileDialog,
    QPushButton,
    QMessageBox,
)
from PyQt6 import QtCore
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import tab1_load_preprocess
import tab2_2Dvisualization
import tab3_classvisualizer
import pickle


class Datahandler:
    """Handles data storage and retrieval."""

    def __init__(self):
        self.data = {}

    def set_data(self, data):
        """Sets the data."""
        self.data = data

    def get_data(self):
        """Retrieves the data."""
        return self.data

    def clear_data(self):
        """Clears the data."""
        self.data = None


class App(QMainWindow):
    """Main application class for the Interactive Plot GUI."""

    def __init__(self):
        super().__init__()
        self.shared_dict = {}  # Create the shared data model
        self.tab2active = False
        self.tab3active = False
        self.initUI()

    def initUI(self):
        """Initializes the UI components."""
        self.setWindowTitle("Interactive Plot GUI")
        self.setGeometry(50, 50, 800, 600)

        main_widget = QWidget(self)
        self.setCentralWidget(main_widget)

        layout = QVBoxLayout(main_widget)
        button_layout = QHBoxLayout()
        layout.addLayout(button_layout)

        self.tab_widget = QTabWidget()
        layout.addWidget(self.tab_widget)

        self.tab1 = QWidget()
        self.tab2 = QWidget()
        self.tab3 = QWidget()

        self.tab_widget.addTab(self.tab1, "Load and Histogram")
        self.tab_widget.addTab(self.tab2, "2D Representation")
        self.tab_widget.addTab(self.tab3, "Class visualization")

        self.load_button = QPushButton("Load Dict")
        self.load_button.clicked.connect(self.load_dict)
        button_layout.addWidget(self.load_button)

        self.save_button = QPushButton("Save Dict")
        self.save_button.clicked.connect(self.save_dict)
        button_layout.addWidget(self.save_button)

        self.flip_button = QPushButton("Flip Traces")
        self.flip_button.clicked.connect(self.flip_traces)
        button_layout.addWidget(self.flip_button)

        self.tab1_layout = QVBoxLayout(self.tab1)
        self.plot1 = tab1_load_preprocess.LoadAndHist(self.shared_dict, parent=self)
        self.tab1_layout.addWidget(self.plot1)
        self.current_tab = 0
        self.tab_widget.currentChanged.connect(self.on_tab_change)
        self.show()

    def on_tab_change(self, index):
        """Handles tab change events."""
        index_old = self.current_tab

        if index == 0:  # Tab1 index is 0
            if index_old == 1:
                self.plot1.dict0 = self.plot2.dict0
            if index_old == 2:
                self.plot1.dict0 = self.plot3.dict0

        if index == 1:  # Tab2 index is 1
            if not self.tab2active:
                self.init_tab2()
            else:
                if not self.plot2.initiated:
                    if self.plot2.dict0["processed"]:
                        self.plot2.init2()
                if len(self.plot2.lowdims) > 1:
                    self.plot2.update_comboboxes(reset=True)
            self.tab2active = True

        if index == 2:  # Tab3 index is 2
            if not self.tab3active:
                self.init_tab3()
            self.plot3.setup_category_buttons()
            self.plot3.resize_font(None)
        self.current_tab = index

    def init_tab2(self):
        """Initializes the second tab."""
        self.tab2_layout = QVBoxLayout(self.tab2)
        self.plot2 = tab2_2Dvisualization.TraceVisualizer(self.shared_dict, parent=self)
        self.tab2_layout.addWidget(self.plot2)
        self.tab_widget.setTabEnabled(1, True)

    def init_tab3(self):
        """Initializes the third tab."""
        self.tab3_layout = QVBoxLayout(self.tab3)
        self.plot3 = tab3_classvisualizer.ClassVisualizer(self.shared_dict, parent=self)
        self.tab3_layout.addWidget(self.plot3)
        self.tab_widget.setTabEnabled(2, True)

    def load_dict(self, event):
        """Loads a dictionary from a file."""
        filename, _ = QFileDialog.getOpenFileName(
            None, "Open file", "", "Pickle files (*.pkl)"
        )
        if filename:
            with open(filename, "rb") as file:
                self.shared_dict = pickle.load(file)
            if self.tab2active:
                self.plot2.init_checkboxes()

    def save_dict(self, event):
        """Saves the dictionary to a file."""
        filename, _ = QFileDialog.getSaveFileName(
            None, "Save file", "", "Pickle files (*.pkl)"
        )
        if filename:
            with open(filename, "wb") as file:
                pickle.dump(self.shared_dict, file)

    def flip_traces(self, event):
        """Flips all traces."""
        for i in range(len(self.shared_dict["traces_processed"])):
            self.shared_dict["traces_processed"][i] = -self.shared_dict[
                "traces_processed"
            ][i]
            self.shared_dict["traces"][i] = -self.shared_dict["traces"][i]
        print("Traces flipped")
        if self.tab2active:
            self.plot2.update_trace()
        if self.tab3active:
            self.plot3.display_traces()

    def show_warning(self, message):
        """Displays a warning message."""
        warning_box = QMessageBox()
        warning_box.setIcon(QMessageBox.Icon.Warning)
        warning_box.setWindowTitle("Warning")
        warning_box.setText(message)
        warning_box.setStandardButtons(QMessageBox.StandardButton.Ok)
        warning_box.exec()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    ex = App()
    ex.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
    ex.setFocus()
    sys.exit(app.exec())
