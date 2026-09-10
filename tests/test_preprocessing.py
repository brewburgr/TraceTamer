import numpy as np


def test_duration_based_event_bounds(app):
    app.plot1.numpoints_start_end = 2

    assert app.plot1.calculate_event_bounds(
        np.arange(10), "Duration length"
    ) == (2, 8)


def test_threshold_event_bounds_stay_inside_trace(app):
    trace = np.array([0.0, 0.0, -0.2, -0.2, -0.2, -0.2])
    app.plot1.threshold_start_x = 3
    app.plot1.threshold_start_y = -0.1
    app.plot1.threshold_start_xmin = None
    app.plot1.threshold_stop_x = 0
    app.plot1.threshold_stop_y = -0.1

    start, stop = app.plot1.calculate_event_bounds(trace, "Threshold")

    assert 0 <= start < stop <= len(trace)


def test_preprocessing_marks_valid_filtered_and_problem_traces(app):
    app.plot1.raw_traces_mem = [
        np.linspace(0.0, -0.2, 6),
        np.linspace(0.0, -0.2, 8),
        np.array([0.0, -0.2]),
    ]
    app.plot1.rawfilelengths = [6, 8, 2]
    app.plot1.numfiles = 3
    app.plot1.threshold = 8
    app.plot1.numpoints_start_end = 1
    app.plot1.processing_method = "Duration length"

    assert app.plot1.filter_cut_normalize_stretch()

    assert app.plot1.filtered_mem.shape == (3, 8)
    assert app.plot1.stretch_mem.shape == (3, 8)
    assert app.plot1.metadata_df["category"].tolist() == [0, 11, 12]
    assert app.plot1.metadata_df.loc[0, "start"] == 1
    assert app.plot1.metadata_df.loc[0, "stop"] == 5
    assert np.isnan(app.plot1.stretch_mem[1:]).all()


def test_dna_level_bounds_find_first_and_last_blocked_points(app):
    app.plot1.xpeak_DNA = -0.2
    app.plot1.xpeak_I0 = 0.0
    trace = np.array([0.0, -0.01, -0.18, -0.2, -0.17, -0.01])

    start, stop, cutoff = app.plot1.find_cutoff_pos(trace)

    assert np.isclose(cutoff, -0.05)
    assert (start, stop) == (2, 4)
