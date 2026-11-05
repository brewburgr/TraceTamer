"""Baselines estimated with the neighbouring files' samples attached."""

import numpy as np
import pytest

from baseline import MeanEstimator, MorphologicalEstimator, RankEstimator
from event_detection import EventExtractor
from events import EventRules
from traces import Trace, TracesManager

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
