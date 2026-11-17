"""Sequential reconciliation of candidates after raw boundary refinement."""

from types import SimpleNamespace

import numpy as np
import pytest

from tracetamer.extractor_utils.events import EventManager, EventRules
from tracetamer.extractor_utils.event_detection import EventExtractor
from tracetamer.extractor_utils.traces import Trace, TracesManager


def controlled_refinement(monkeypatch, seeds, refined, *, factor=1, window=11):
    trace = Trace(np.ones(250 * factor), "controlled.tdms").set_time_increment(1e-6)
    trace.downsample(factor)
    rules = EventRules(["decimate factor", "dip tolerance"], [factor, window])
    extractor = EventExtractor(TracesManager(), rules, None)
    calls = []
    def refine(_, start, end):
        seed = (start, end)
        calls.append(seed)
        return refined[seed]
    monkeypatch.setattr(extractor, "refine_ends", refine)
    return extractor, trace, extractor._refined_event_bounds(trace, seeds), calls


def test_covered_candidates_are_absorbed_without_refinement(monkeypatch):
    _, _, bounds, calls = controlled_refinement(
        monkeypatch, [(10, 20), (40, 50), (70, 80), (110, 120)],
        {(10, 20): (8, 90), (110, 120): (108, 122)},
    )
    assert list(bounds) == [(8, 90), (108, 122)]
    assert calls == [(10, 20), (110, 120)]


def test_refined_joins_extend_coverage_and_continue_to_next_neighbour(monkeypatch):
    _, _, bounds, calls = controlled_refinement(
        monkeypatch, [(10, 20), (40, 50), (70, 80), (100, 110), (150, 160)],
        {(10, 20): (8, 30), (40, 50): (35, 90),
         (100, 110): (95, 130), (150, 160): (145, 165)},
    )
    assert list(bounds) == [(8, 130), (145, 165)]
    assert calls == [(10, 20), (40, 50), (100, 110), (150, 160)]


def test_partly_covered_candidate_extends_and_refines_only_far_edge(monkeypatch):
    extractor, _, bounds, calls = controlled_refinement(
        monkeypatch, [(10, 20), (40, 70), (90, 100), (150, 160)],
        {(10, 20): (8, 45), (150, 160): (145, 165)},
    )
    edges = []
    def refine_edge(_, seed, direction):
        edges.append((seed, direction))
        return 110
    monkeypatch.setattr(extractor, "_refine_edge", refine_edge)
    assert list(bounds) == [(8, 110), (145, 165)]
    assert calls == [(10, 20), (150, 160)]
    assert edges == [(70, +1)]


@pytest.mark.parametrize("factor", [1, 4, 10])
@pytest.mark.parametrize("offset,join", [(-1, True), (0, False), (1, False)])
def test_refined_gap_uses_raw_samples_and_exact_joining_window(monkeypatch, factor, offset, join):
    gap = 3 * factor + offset
    first = (10 * factor, 20 * factor)
    second = (first[1] + 1 + gap, 70 * factor)
    _, _, bounds, calls = controlled_refinement(
        monkeypatch, [(10, 20), (60, 70)],
        {(10, 20): first, (60, 70): second}, factor=factor, window=3,
    )
    expected = [(first[0], second[1])] if join else [first, second]
    assert list(bounds) == expected
    assert calls == [(10, 20), (60, 70)]


def test_next_refinement_overlapping_current_event_is_joined(monkeypatch):
    _, _, bounds, calls = controlled_refinement(
        monkeypatch, [(10, 20), (40, 50)],
        {(10, 20): (8, 25), (40, 50): (20, 55)},
    )
    assert list(bounds) == [(8, 55)]
    assert calls == [(10, 20), (40, 50)]


def test_separate_neighbour_is_kept_without_scanning_later_candidates(monkeypatch):
    _, _, bounds, calls = controlled_refinement(
        monkeypatch, [(10, 20), (60, 70), (110, 120)],
        {(10, 20): (8, 25), (60, 70): (58, 75), (110, 120): (108, 125)},
    )
    assert next(bounds) == (8, 25)
    assert calls == [(10, 20), (60, 70)]
    assert list(bounds) == [(58, 75), (108, 125)]
    assert calls == [(10, 20), (60, 70), (110, 120)]


@pytest.mark.parametrize("seeds,refined,expected", [
    ([], {}, []), ([(10, 20)], {(10, 20): (8, 22)}, [(8, 22)]),
])
def test_empty_and_single_candidate(monkeypatch, seeds, refined, expected):
    _, _, bounds, _ = controlled_refinement(monkeypatch, seeds, refined)
    assert list(bounds) == expected


@pytest.mark.parametrize("factor", [1, 10])
def test_real_long_event_absorbs_internal_candidates_but_keeps_later_event(monkeypatch, factor):
    raw = np.tile([.999, 1.001], 700)
    raw[100:1000] -= .05
    for start in (100, 400, 700):
        raw[start:start + 100] -= .15
    raw[1150:1250] -= .2
    trace = Trace(raw, "long.tdms").set_time_increment(1e-6)
    rules = EventRules(["decimate factor", "event padding"], [factor, 30])
    estimator = SimpleNamespace(estimate_baseline=lambda data: np.ones_like(data))
    extractor = EventExtractor(TracesManager(), rules, estimator)
    calls = []
    original = extractor.refine_ends
    def refine(*args):
        calls.append(args[1:])
        return original(*args)
    monkeypatch.setattr(extractor, "refine_ends", refine)
    events = list(extractor.process_trace(trace).events.values())
    assert len(calls) == 2  # Internal candidates never receive separate refinement.
    assert [event.raw_file_coords() for event in events] == [(99, 1000), (1149, 1250)]
    for event in events:
        start, stop = event.limit_indices(downsampled=False)
        assert stop - start == event.raw_file_coords()[1] - event.raw_file_coords()[0] + 1


def test_real_partly_covered_candidate_keeps_its_full_tail(monkeypatch):
    raw = np.tile([.999, 1.001], 500)
    raw[100:200] -= .2
    raw[200:480] -= .05
    raw[480:500] -= .2
    raw[505:600] -= .2
    raw[600:700] -= .05
    trace = Trace(raw, "partial.tdms").set_time_increment(1e-6)
    rules = EventRules(["decimate factor", "event padding"], [1, 30])
    estimator = SimpleNamespace(estimate_baseline=lambda data: np.ones_like(data))
    extractor = EventExtractor(TracesManager(), rules, estimator)
    calls = []
    original = extractor._refine_edge
    def refine(*args):
        calls.append(args[1:])
        return original(*args)
    monkeypatch.setattr(extractor, "_refine_edge", refine)
    events = list(extractor.process_trace(trace).events.values())
    assert calls == [(100, -1), (199, +1), (599, +1)]
    assert [event.raw_file_coords() for event in events] == [(99, 700)]


def test_real_refined_shoulders_join_and_rejection_runs_on_the_merged_event():
    raw = np.tile([.999, 1.001], 250)
    raw[100:130] -= .2
    raw[130:160] -= .05
    raw[165:195] -= .05
    raw[195:225] -= .2
    trace = Trace(raw, "shoulders.tdms").set_time_increment(1e-6)
    rules = EventRules(
        ["decimate factor", "event padding", "reject kickouts", "kickout range",
         "skip noisy traces", "noise limit"], [1, 20, True, .1, True, .0001],
    )
    estimator = SimpleNamespace(estimate_baseline=lambda data: np.ones_like(data))
    extractor = EventExtractor(TracesManager(), rules, estimator)
    manager = EventManager()
    existing_trace = Trace(np.ones(40), "previous.tdms").set_time_increment(1e-6)
    existing = existing_trace.extract_event("Event 1", 10, 20, 2)
    existing.reject = True
    manager.add_event(existing)
    result = extractor.process_trace(trace, manager)
    assert result is manager
    assert list(result.events) == ["Event 1", "Event 2"]
    assert result.events["Event 1"] is existing and existing.reject
    merged = result.events["Event 2"]
    assert merged.raw_file_coords() == (99, 225)
    assert merged.rejection_reasons == {"kickout", "noisy trace"}
    assert extractor.rejected_kickouts == 1
    assert extractor.rejected_noisy_traces == ["shoulders.tdms"]
