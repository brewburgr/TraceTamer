#!/usr/bin/env python3
"""
Test script to debug the PyQtGraph implementation of Tab2.
This script runs the main application, loads a test HDF5 file,
and automatically switches to Tab2.
"""

import sys
import os
import traceback
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QEventLoop, QTimer

__test__ = False  # Interactive smoke-test script; do not collect with pytest.

# Import the main application
from main import App


def test_tab2_load():
    """Test loading the app and switching to tab2."""

    print("Starting test...")
    # Create application
    app = QApplication(sys.argv)

    try:
        print("Creating main window...")
        main_window = App()
        main_window.show()

        # Create timer to perform the test sequence
        test_timer = QTimer()
        test_count = 0

        # Define the test steps
        def run_test_sequence():
            nonlocal test_count

            if test_count == 0:
                print("\nStep 1: Loading HDF5 file...")
                # Load existing file
                test_file = "/mnt/d/OneDrive - University of Cambridge/Usb_stick/Code/newtracetamer/claudetrial/testdata/Analysis_26Mar25.h5"

                # Check if file exists
                if os.path.exists(test_file):
                    print(f"Test file exists: {test_file}")
                    main_window.hdf_filepath = test_file
                    main_window.plot1.import_hdf_data()
                    main_window.unlock_tabs()
                else:
                    print(f"ERROR: Test file not found: {test_file}")
                    app.quit()

            elif test_count == 1:
                print("\nStep 2: Switching to Tab2 (PyQtGraph)...")
                # Make sure we're using PyQtGraph
                if not main_window.use_pyqtgraph:
                    print("Enabling PyQtGraph...")
                    main_window.toggle_visualization()

                # Switch to Tab2
                main_window.tab_widget.setCurrentIndex(1)

                # Check if tab2 was initialized
                if hasattr(main_window, "plot2"):
                    print("Tab2 initialized successfully!")

                    # Check what implementation we're using
                    if main_window.use_pyqtgraph:
                        print("Using PyQtGraph implementation")
                    else:
                        print("Using Matplotlib implementation")
                else:
                    print("ERROR: Tab2 was not initialized")

            elif test_count == 2:
                print("\nStep 3: Testing selection...")
                # Attempt to select some points
                if hasattr(main_window, "plot2"):
                    try:
                        # Create a test selection (first 5 points)
                        main_window.selected = list(range(5))
                        main_window.plot2.update_scatterface()
                        main_window.plot2.update_trace()
                        print("Selected 5 points successfully")
                    except Exception as e:
                        print(f"ERROR during selection: {e}")
                        traceback.print_exc()

            elif test_count == 3:
                print("\nStep 4: Switching to Tab2 (Matplotlib)...")
                # Switch to Matplotlib
                if main_window.use_pyqtgraph:
                    print("Switching to Matplotlib...")
                    main_window.toggle_visualization()

                # Check what implementation we're using
                if main_window.use_pyqtgraph:
                    print("Using PyQtGraph implementation")
                else:
                    print("Using Matplotlib implementation")

            elif test_count == 4:
                print("\nStep 5: Switching back to Tab2 (PyQtGraph)...")
                # Switch back to PyQtGraph
                if not main_window.use_pyqtgraph:
                    print("Switching to PyQtGraph...")
                    main_window.toggle_visualization()

                # Check what implementation we're using
                if main_window.use_pyqtgraph:
                    print("Using PyQtGraph implementation")
                else:
                    print("Using Matplotlib implementation")

                print("\nTest completed successfully!")

                # Quit after a short delay to allow rendering
                QTimer.singleShot(2000, app.quit)

            test_count += 1

        # Connect and start the timer
        test_timer.timeout.connect(run_test_sequence)
        test_timer.start(1000)  # Run a step every second

        # Run the application
        return app.exec()

    except Exception as e:
        print(f"ERROR: {e}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(test_tab2_load())
