# TraceTamer End-to-End Tests

This directory contains end-to-end tests for the TraceTamer application that simulate user interactions with the GUI.

## Test Overview

The tests validate the following functionality:

1. **Application Startup Test**
   - Verifies that the application starts correctly
   - Checks that UI elements are present and properly initialized
   - Validates tab names and initial states

2. **Data Processing Workflow Test**
   - Loads raw TDMS files from the "testdata" directory
   - Simulates clicking on the plots to set thresholds:
     - Sets event duration threshold to approximately 2000
     - Sets DNA level threshold to approximately -0.15
   - Runs data pre-processing
   - Calculates timestamps
   - Verifies that processed data is created and stored in HDF5
   - Checks that metadata is correctly populated

3. **Tab Navigation Test**
   - Verifies that switching between tabs works correctly
   - Checks that Tab 2 loads and initializes properly

## Running the Tests

### Prerequisites

Install the test dependencies:

```bash
pip install pytest pytest-qt
```

### Running All Tests

From the project directory, run:

```bash
pytest -xvs test_tracetamer.py
```

### Running Individual Tests

To run a specific test:

```bash
pytest -xvs test_tracetamer.py::TestTraceTamer::test_application_starts
pytest -xvs test_tracetamer.py::TestTraceTamer::test_data_processing_workflow
pytest -xvs test_tracetamer.py::TestTraceTamer::test_switch_to_tab2
```

## Test Data

The tests use a set of sample TDMS files located in the "testdata" directory:
- 10 TDMS files (Separateevent 1-10)
- Event statistics.dat for timestamp calculation
- A sample HDF5 file for reference

## Known Issues

- The coordinate system for clicking on matplotlib plots is approximated and may vary depending on the display resolution and window size
- Some timing issues may occur on slower systems; consider increasing the `qtbot.wait()` times if tests fail due to timing
- The tests mock file dialogs and message boxes, which means they won't appear during testing

## Extending the Tests

To add new tests:
1. Add a new test method to the `TestTraceTamer` class in `test_tracetamer.py`
2. Use the `qtbot` fixture to simulate user interactions
3. Use asserts to verify expected behavior

For simulating complex interactions, consider using the helper function `click_button_by_text()`.