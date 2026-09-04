#!/usr/bin/env python3
"""
Test script for the improved PyQtGraph implementation of Tab2.
This script runs the main application, loads a test HDF5 file,
and automatically switches to Tab2.
"""

import sys
import os
import traceback
from PyQt6.QtWidgets import QApplication, QMessageBox
from PyQt6.QtCore import Qt, QTimer

__test__ = False  # Interactive smoke-test script; do not collect with pytest.

# Import the main application
from main import App

def test_tab2_pyqtgraph():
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
                if hasattr(main_window, 'plot2'):
                    print("Tab2 initialized successfully!")
                    QMessageBox.information(main_window, "Test", 
                                          "Tab2 initialized with PyQtGraph.\n\n"
                                          "Try the following actions:\n"
                                          "1. Click on points to select them\n"
                                          "2. Click 'Activate Lasso Selection' to use lasso\n"
                                          "3. Press 0-9 to assign categories\n"
                                          "4. Try T key to toggle lasso selection\n"
                                          "5. Try panning and zooming")
                else:
                    print("ERROR: Tab2 was not initialized")
                test_timer.stop()
            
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
    sys.exit(test_tab2_pyqtgraph())
