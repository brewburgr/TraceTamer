"""Baselines estimated with the neighbouring files' samples attached."""

import numpy as np
import pytest

from tracetamer.extractor_utils.baseline import MeanEstimator, MorphologicalEstimator, RankEstimator
from tracetamer.extractor_utils.event_detection import EventExtractor
from tracetamer.extractor_utils.events import EventRules
from tracetamer.extractor_utils.traces import Trace, TracesManager

KERNEL = 200
FACTOR = 1


def rules(**overrides):
    settings = {"decimate factor": FACTOR, "dip tolerance": 3,
                "event padding": 40, "edge noise sigma": 2.0}
    settings.update(overrides)
    return EventRules(list(settings), list(settings.values()))


def split_recording(cut_at, blockade=None, length=6000, pieces=3):
    """One long recording, and the same samples cut into consecutive files."""
    rng = np.random.default_rng(11)
    whole = np.full(length, 1.0) + rng.normal(0, 0.004, length)
    if blockade is not None:
        whole[blockade[0]:blockade[1]] -= 0.5
    edges = [round(length * i / pieces) for i in range(pieces + 1)]
    manager = TracesManager()
    for index in range(pieces):
        trace = Trace(whole[edges[index]:edges[index + 1]].copy(), f"part{index}.tdms")
        trace.set_time_increment(1e-6)
        manager.add_trace(trace)
    return whole, manager, edges


@pytest.mark.parametrize("estimator", [
    RankEstimator(kernel_size=KERNEL, percentile=50),
    MeanEstimator(kernel_size=KERNEL),
    MorphologicalEstimator(kernel_size=KERNEL, smoothing=None),
    MorphologicalEstimator(kernel_size=KERNEL, smoothing=5),
])
def test_split_recording_gets_the_baseline_the_whole_one_would_have(estimator):
    """A file boundary should not be visible in the baseline at all."""
    whole, manager, edges = split_recording(cut_at=None)
    reference = estimator.estimate_baseline(whole)
    extractor = EventExtractor(manager, rules(), estimator)
    for index, trace in enumerate(manager):
        extractor.prepare_trace(trace)
        expected = reference[edges[index]:edges[index + 1]]
        np.testing.assert_allclose(trace.baseline, expected, atol=1e-9)


def test_blockade_across_a_cut_no_longer_drags_the_baseline_into_itself():
    """The case the whole exercise is for: an event in progress at the cut.

    Sized so the median steps over it comfortably in the unsplit recording --
    90 samples against a 201-sample window -- but occupies most of the real
    data left at the cut, so mirroring the trace back on itself puts the
    baseline inside the blockade instead of above it.
    """
    length, pieces = 6000, 3
    cut = round(length / pieces)
    whole, manager, _ = split_recording(
        cut_at=cut, blockade=(cut - 60, cut + 30), length=length, pieces=pieces
    )
    estimator = RankEstimator(kernel_size=KERNEL, percentile=50)
    reference = estimator.estimate_baseline(whole)[cut - 1]

    EventExtractor(manager, rules(), estimator).prepare_trace(manager[0])
    with_context = manager[0].baseline[-1]

    alone = TracesManager()
    solo = Trace(manager[0].get_data().copy(), "solo.tdms")
    solo.set_time_increment(1e-6)
    alone.add_trace(solo)
    EventExtractor(alone, rules(), estimator).prepare_trace(solo)
    without_context = solo.baseline[-1]

    assert reference == pytest.approx(0.994, abs=0.01), "the unsplit baseline holds up"
    assert with_context == pytest.approx(reference, abs=1e-9)
    assert without_context < 0.6, "mirroring drags the baseline into the blockade"


def test_a_trace_outside_the_manager_keeps_the_old_behaviour():
    """Detection on a lone trace must not need a file set around it."""
    estimator = RankEstimator(kernel_size=KERNEL, percentile=50)
    _, manager, _ = split_recording(cut_at=None)
    stray = Trace(manager[0].get_data().copy(), "stray.tdms")
    stray.set_time_increment(1e-6)
    extractor = EventExtractor(TracesManager(), rules(), estimator)
    extractor.prepare_trace(stray)
    np.testing.assert_allclose(stray.baseline,
                               estimator.estimate_baseline(stray.get_data()), atol=1e-12)


def test_excluded_neighbour_is_not_borrowed_from():
    """Samples not trusted for detection are not trusted for a baseline either."""
    _, manager, _ = split_recording(cut_at=None)
    manager[1].include = False
    before, after = manager.context_for(0, 100)
    assert before.size == 0 and after.size == 0
    # ...and the file beyond the excluded one is not adjacent, so not reached for.
    before, after = manager.context_for(2, 100)
    assert before.size == 0


def test_context_reads_release_a_neighbour_they_had_to_load():
    """Reading an edge must not quietly undo unload() for the whole file set."""
    loads = []

    def loader(name):
        loads.append(name)
        return np.ones(4000)

    manager = TracesManager()
    for index in range(3):
        manager.add_trace(Trace(None, f"p{index}.tdms", loader=loader))
    before, after = manager.context_for(1, 100)
    assert before.size == after.size == 100
    assert not any(trace.is_loaded for trace in manager)
    # The edges are held, so asking again does not read the files a second time.
    seen = len(loads)
    manager.context_for(1, 100)
    assert len(loads) == seen


# --- joining an event that runs across a file boundary ---------------------

def recording(blockade, length=9000, pieces=3, seed=5):
    """One recording, and the same samples cut into `pieces` consecutive files."""
    rng = np.random.default_rng(seed)
    whole = np.full(length, 1.0) + rng.normal(0, 0.004, length)
    whole[blockade[0]:blockade[1]] -= 0.5
    edges = [round(length * index / pieces) for index in range(pieces + 1)]
    manager = TracesManager()
    for index in range(pieces):
        trace = Trace(whole[edges[index]:edges[index + 1]].copy(), f"part{index}.tdms")
        trace.set_time_increment(1e-6)
        manager.add_trace(trace)
    return whole, manager, edges


def found_in(manager, kernel, join=True):
    """Detect over a whole file set. A median baseline, which is unbiased:
    the morphological closing sits a little above the trace, and with
    noise this clean that offset outruns the edge refinement's own band."""
    estimator = RankEstimator(kernel_size=kernel, percentile=50)
    extractor = EventExtractor(manager, rules(**{"join traces": join}), estimator)
    return extractor, extractor.process_all_traces()


def test_event_across_a_cut_is_joined_back_into_the_whole_one():
    """The joined event has to match what the unsplit recording would give."""
    whole, unsplit, _ = recording((2800, 3200), pieces=1)
    _, reference = found_in(unsplit, kernel=1200)
    expected = [event.raw_file_coords() for event in reference.events.values()]
    assert expected == [(2799, 3200)]

    whole, manager, edges = recording((2800, 3200), pieces=3)
    _, found = found_in(manager, kernel=1200)
    assert len(found) == 1, "one blockade, so one event"
    event = next(iter(found.events.values()))
    assert event.file == "part0.tdms", "it belongs to the file it started in"
    assert event.continues_into == "part1.tdms"
    assert event.continuation_raw > 0
    assert event.raw_file_coords() == expected[0]

    # The samples really are the recording's, unbroken across the cut.
    start, end = event.raw_file_coords()
    first, last = event.limit_indices(downsampled=False)
    np.testing.assert_allclose(event.raw[first:last], whole[start:end + 1], atol=1e-12)


def test_each_half_is_kept_separate_when_joining_is_off():
    _, manager, edges = recording((2800, 3200), pieces=3)
    _, found = found_in(manager, kernel=1200, join=False)
    halves = sorted((event.file, event.raw_file_coords())
                    for event in found.events.values())
    assert halves == [("part0.tdms", (2799, 2999)), ("part1.tdms", (0, 200))]
    assert all(event.continues_into is None for event in found.events.values())


def test_event_covering_a_whole_file_chains_across_three():
    """Nine files of a thousand, with the blockade swallowing one of them."""
    whole, unsplit, _ = recording((2600, 4100), pieces=1)
    expected = [event.raw_file_coords()
                for event in found_in(unsplit, kernel=4000)[1].events.values()]
    _, manager, _ = recording((2600, 4100), pieces=9)
    _, found = found_in(manager, kernel=4000)
    assert len(found) == 1
    event = next(iter(found.events.values()))
    assert (event.file, event.continues_into) == ("part2.tdms", "part4.tdms")
    start, end = event.raw_file_coords()
    assert (start + 2000, end + 2000) == expected[0], "the same limits as unsplit"


def test_an_excluded_file_breaks_the_chain_rather_than_being_stepped_over():
    _, manager, _ = recording((2800, 3200), pieces=3)
    manager[1].include = False
    _, found = found_in(manager, kernel=1200)
    assert all(event.continues_into is None for event in found.events.values())


def test_joining_is_repeatable_and_does_not_join_twice():
    """Tab 0 re-detects one trace at a time, so the pass has to be re-runnable."""
    _, manager, _ = recording((2800, 3200), pieces=3)
    extractor, found = found_in(manager, kernel=1200)
    event = next(iter(found.events.values()))
    coords, samples = event.raw_file_coords(), len(event.raw)
    assert extractor.stitch_continuations(found) == 0
    assert event.raw_file_coords() == coords and len(event.raw) == samples


# --- the control in Tab 0 --------------------------------------------------

def test_join_control_sits_with_the_input_files_and_drives_both_halves(app):
    """One switch for the one assumption: adjacent files, adjacent samples."""
    view = app.plot0
    assert view.join_traces_check.parentWidget() is view.file_list.parentWidget()
    assert view.join_traces_check.isChecked(), "the default is one recording"
    assert view.join_traces_check.text() == "Join events between traces"
    assert view.join_traces_check.toolTip()

    assert view.build_rules()["join traces"] is True
    view.join_traces_check.setChecked(False)
    assert view.build_rules()["join traces"] is False


def test_turning_the_control_off_restores_isolated_traces(app, monkeypatch):
    """Off means no borrowed samples and no joining, as before the feature."""
    view = app.plot0
    _, manager, _ = recording((2800, 3200), pieces=3)
    view.traces_manager = manager
    view.tdms_files = [trace.get_name() for trace in manager]
    estimator = RankEstimator(kernel_size=1200, percentile=50)

    for joining, expected in ((True, 1), (False, 2)):
        view.join_traces_check.setChecked(joining)
        extractor = EventExtractor(manager, view.build_rules(), estimator)
        for trace in manager:
            trace.baseline = None
            trace.baseline_removed = None
        found = extractor.process_all_traces()
        assert len(found) == expected


def test_toggling_the_control_discards_prepared_baselines(app):
    """The borrowed samples change every baseline, so they must be redone."""
    view = app.plot0
    _, manager, _ = recording((2800, 3200), pieces=3)
    view.traces_manager = manager
    for trace in manager:
        trace.baseline = np.zeros(10)
        trace.baseline_removed = np.zeros(10)
    view.join_traces_check.setChecked(not view.join_traces_check.isChecked())
    assert all(trace.baseline is None for trace in manager)
    assert all(trace.baseline_removed is None for trace in manager)
