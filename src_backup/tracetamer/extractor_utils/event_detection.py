# TraceTamer: extract and analyse events from solid-state nanopore current traces.
# Copyright (C) 2024-2026 Simon Brauburger, Max K. Earle, James Barrett
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option) any
# later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more
# details.
#
# You should have received a copy of the GNU Affero General Public License along
# with this program. If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
from .traces import (
    TracesManager,
    Trace,
    refine_edge_to_baseline,
    robust_noise_sigma,
)
from .utils import decimate_no_transient
from .events import Event, EventRules, EventManager
from .baseline import BaselineEstimator
from .utils import fix_gaps, get_lims
from typing import Any

class EventExtractor:
    def __init__(self, traces_manager: TracesManager,
                  rules: EventRules, 
                  baseline_method: BaselineEstimator, denoiser=None, *,
                  filter_after_downsampling=False, slice_points=False) -> None:
        
        self.traces_manager = traces_manager
        self.baseline_estimator = baseline_method
        self.rules = rules
        self.denoiser = denoiser
        self.filter_after_downsampling = filter_after_downsampling
        self.slice_points = slice_points
        self.reset_report()

    def reset_report(self) -> None:
        """Clear the record of what the last run rejected."""
        self.skipped_traces: list[str] = []
        self.rejected_kickouts = 0
        self.rejected_noisy_traces: list[str] = []

    def estimate_baselines(self) -> np.ndarray:
        for trace in self.traces_manager:
            baseline = self.baseline_estimator.estimate_baseline(trace.get_data())
            trace.set_baseline(baseline)

    def downsample_traces(self, factor: int) -> None:
        for trace in self.traces_manager:
            trace.downsample(factor, slice_points=self.slice_points)

    def threshold_points(self) -> np.ndarray:
        for trace in self.traces_manager:
            trace.threshold_points()
            pass

    def process_trace(self, trace: Trace, event_manager: EventManager | None = None) -> EventManager:
        """Detect and extract the events in a single trace.

        Pass an existing `event_manager` to accumulate events across several
        traces: names are numbered from its current length, which keeps them
        unique (EventManager is keyed by name, so repeated names would overwrite
        each other).
        """
        if event_manager is None:
            event_manager = EventManager()
        padding = self.rules['event padding']
        factor = self.rules['decimate factor']
        self.prepare_trace(trace)
        # Preparation loads lazy samples and their timing in the same read.
        if trace.experiment_time_offset is not None:
            event_manager.experiment_time_offsets[trace.get_name()] = trace.experiment_time_offset

        noisy = False
        if self.rules['skip noisy traces']:
            _, noise = robust_noise_sigma(trace.get_baseline_removed_data())
            if noise > self.rules['noise limit']:
                self.rejected_noisy_traces.append(trace.get_name())
                noisy = True

        candidates=trace.threshold_points(self.rules['threshold'])
        fixed=fix_gaps(candidates, maxgap=int(self.rules['dip tolerance']))
        event_seeds=get_lims(fixed)
        last_raw = len(trace.get_detection_data()) - 1
        for raw_start, raw_end in self._refined_event_bounds(trace, event_seeds):
            name = f"Event {len(event_manager)+1}"
            event=trace.extract_event(name, raw_start // factor, raw_end // factor,
                                      padding, raw_bounds=(raw_start, raw_end))
            # The signal had not come back to baseline before the trace ran
            # out, so the event may well carry on into the neighbouring file.
            event.open_at_start = raw_start <= 0
            event.open_at_end = raw_end >= last_raw
            event_manager.add_event(event)
            if self.rules['reject kickouts'] and self.is_kickout(event):
                self.rejected_kickouts += 1
                event_manager.set_rejected(name, True, reason="kickout")
            if noisy:
                event_manager.set_rejected(name, True, reason="noisy trace")
        return event_manager

    def prepare_trace(self, trace: Trace) -> None:
        """Apply the selected preprocessing order, then estimate/remove the baseline.

        The baseline is estimated with the neighbouring files' samples attached
        either side, so that where a recording was split across files the
        estimate over this trace is the one the whole recording would have
        given. Without them the estimators fill the window by mirroring the
        trace back on itself, which counts a blockade still under way at the
        cut twice over and drags the baseline down into it.
        """
        trace.denoise(self.denoiser,
                      filter_after_downsampling=self.filter_after_downsampling,
                      slice_points=self.slice_points)
        trace.downsample(self.rules['decimate factor'], slice_points=self.slice_points)
        data = trace.get_detection_data(downsampled=True)
        before, after = self._context_detection_data(trace)
        if before.size or after.size:
            padded = np.concatenate([part for part in (before, data, after) if part.size])
            baseline = self.baseline_estimator.estimate_baseline(padded)
            baseline = baseline[before.size:before.size + len(data)]
        else:
            baseline = self.baseline_estimator.estimate_baseline(data)
        trace.set_baseline(baseline)
        trace.remove_baseline()

    def _context_detection_data(self, trace: Trace) -> tuple[np.ndarray, np.ndarray]:
        """The neighbouring files' samples, put through the detection path.

        Empty either side where there is no neighbour to read, where the
        estimator does not need one, or where the trace is not one of the
        manager's -- a trace processed on its own keeps the old behaviour.
        """
        empty = np.empty(0)
        # An estimator need only provide estimate_baseline to be usable here,
        # so a plain callable object keeps working and simply gets no context.
        if not self.rules['join traces']:
            return empty, empty
        context = getattr(self.baseline_estimator, "context_samples", None)
        samples = context() if callable(context) else 0
        index = self.traces_manager.index_of(trace)
        if samples <= 0 or index is None:
            return empty, empty
        factor = self.rules['decimate factor']
        # This trace is loaded already, so hold its own edges for its neighbours.
        self.traces_manager.cache_edges(index, samples * factor)
        raw_before, raw_after = self.traces_manager.context_for(index, samples * factor)
        # Filter trailing context behind the trace's own tail and drop that
        # tail afterwards, reducing filter edge effects at the join.
        warmup = empty
        if raw_after.size and self.denoiser is not None:
            take = (min(len(trace.get_data()), raw_after.size) // factor) * factor
            warmup = trace.get_data()[len(trace.get_data()) - take:] if take else empty
        return (
            self._context_through_detection(trace, raw_before, factor),
            self._context_through_detection(
                trace, np.concatenate((warmup, raw_after)) if warmup.size else raw_after,
                factor, drop_raw=warmup.size,
            ),
        )

    def _context_through_detection(self, trace: Trace, raw: np.ndarray, factor: int,
                                   drop_raw: int = 0) -> np.ndarray:
        """Denoise and decimate borrowed samples as the trace's own were.

        `drop_raw` must be a whole number of decimation periods, so that what
        is left decimates onto the same grid as the trace beside it.
        """
        if not raw.size:
            return np.empty(0)
        if self.denoiser is not None and not self.filter_after_downsampling:
            raw = self.denoiser(raw, trace.get_time_increment())
        if not self.filter_after_downsampling or self.denoiser is None:
            raw = raw[drop_raw:]
            drop_raw = 0
        if not raw.size:
            return np.empty(0)
        # Keep the warm-up samples through filtering, including when it follows
        # downsampling. Both paths retain sample k at raw index k * factor.
        samples = (raw[::factor] if self.slice_points else
                   decimate_no_transient(raw, factor) if factor > 1 else np.asarray(raw, float))
        if self.denoiser is not None and self.filter_after_downsampling:
            samples = self.denoiser(samples, trace.get_time_increment() * factor)
        return samples[drop_raw // factor:]

    def is_kickout(self, event: Event) -> bool:
        """Whether the event's raw peak-to-peak range marks it as a kickout.

        Measured across the event itself, at raw resolution: decimation smooths
        away the brief excursions that characterise these.
        """
        start, end = event.limit_indices(downsampled=False)
        return bool(np.ptp(event.raw[start:end]) > self.rules['kickout range'])

    def _refined_event_bounds(self, trace: Trace, event_seeds):
        """Consume ordered seeds once, absorbing covered seeds and joining refined neighbours."""
        factor = trace.downsample_factor
        last_sample = len(trace.get_detection_data()) - 1
        gap_window = int(self.rules['dip tolerance']) * factor
        current = None
        for start, end in event_seeds:
            seed_start = min(int(start) * factor, last_sample)
            seed_end = min(int(end) * factor, last_sample)
            if current is not None and seed_start <= current[1]:
                # Already covered: do not refine another event inside this one.
                # A partial overlap must still retain and refine its far end.
                if seed_end > current[1]:
                    current = (current[0], max(current[1], self._refine_edge(trace, end, +1)))
                continue

            following = self.refine_ends(trace, start, end)
            if current is None:
                current = following
            elif following[0] - current[1] - 1 < gap_window:
                # Bounds are inclusive; compare the intervening raw samples.
                current = (min(current[0], following[0]), max(current[1], following[1]))
            else:
                yield current
                current = following  # Keep this refinement for the next comparison.
        if current is not None:
            yield current

    def _refine_edge(self, trace: Trace, seed: int, direction: int) -> int:
        """Refine one seed edge against the existing detection baseline."""
        if trace.baseline is None:
            raise ValueError("Estimate the detection baseline before refining event boundaries.")
        signal = trace.get_detection_data()
        factor = trace.downsample_factor
        raw_seed = min(int(seed) * factor, len(signal) - 1)
        # Padding already counts raw samples; do not decimate this local window.
        window = self.rules['event padding']
        sigma = self.rules['edge noise sigma']
        return refine_edge_to_baseline(
            signal, raw_seed, direction, window, n_sigma=sigma,
            baseline=trace.baseline, baseline_factor=factor,
        )

    def refine_ends(self, trace: Trace, start: int, end: int) -> tuple[int, int]:
        """Refine raw edges against the detection baseline, using local noise."""
        return (
            self._refine_edge(trace, start, -1),
            self._refine_edge(trace, end, +1),
        )

    def process_all_traces(self) -> EventManager:
        self.reset_report()
        event_manager = EventManager()
        for trace in self.traces_manager:
            self.process_trace(trace, event_manager)
        self.stitch_continuations(event_manager)
        return event_manager

    def stitch_continuations(self, event_manager: EventManager) -> int:
        """Join open events across the file set, when the rules allow it."""
        if not self.rules['join traces']:
            return 0
        kept, joins = join_open_events(event_manager.events.values(), self.traces_manager)
        event_manager.events = {event.name: event for event in kept}
        return joins

    def finish(self) -> None:
        print("Finished!")
        pass

def join_open_events(events, traces) -> tuple[list["Event"], int]:
    """Join an event left open at a file's end to the one opening the next.

    Returns the events that remain, in the order given, and how many joins were
    made. Works from whatever events it is handed, so it can be run again as
    more traces are detected: a pair completed later is joined then, and an
    event already joined is no longer open where it was. An event running
    through a whole file -- open at both of its ends -- chains across all three.

    `traces` gives the file order, the files being consecutive parts of one
    recording. One excluded from the analysis breaks the chain rather than
    being stepped over, since the files either side of it are not adjacent.
    """
    events = list(events)
    by_file: dict[str, list[Event]] = {}
    for event in events:
        by_file.setdefault(event.file, []).append(event)
    absorbed: set[str] = set()
    joins = 0
    carry: Event | None = None
    for trace in traces:
        if not trace.include:
            carry = None
            continue
        present = sorted(by_file.get(trace.get_name(), []),
                         key=lambda event: event.raw_file_coords()[0])
        opener = present[0] if present and present[0].open_at_start else None
        closer = present[-1] if present and present[-1].open_at_end else None
        joined = False
        if carry is not None and opener is not None:
            _join_events(carry, opener)
            absorbed.add(opener.name)
            joins += 1
            joined = True
        if joined and opener is closer:
            continue  # still open at this file's end, so the carry lives on
        if closer is not None and closer is not opener:
            carry = closer
        elif joined:
            carry = None  # the joined event came to an end inside this file
        else:
            carry = closer
    return [event for event in events if event.name not in absorbed], joins


def _join_events(first: "Event", second: "Event") -> None:
    """Extend `first` with `second`, which continues it in the next file.

    `first` was left open at the end of its own trace, so its stored window
    reaches that trace's last sample with no trailing padding, and `second`
    starts at sample 0 of the next with none leading. The two windows are
    therefore consecutive in time and simply concatenate. Coordinates stay in
    the first file's frame, with its sample count added to `second`'s, so the
    event goes on belonging to the file it started in.
    """
    raw_length = first.raw_coords[1] + 1
    ds_length = first.file_idx_end + 1
    for name in ("raw", "ds", "bsln_removed", "denoised", "denoised_ds"):
        head, tail = getattr(first, name), getattr(second, name)
        if head is not None and tail is not None:
            setattr(first, name, np.concatenate((head, tail)))
    first.raw_coords = (first.raw_coords[0], raw_length + second.raw_coords[1])
    first.file_idx_end = ds_length + second.file_idx_end
    first.continuation_raw += len(second.raw)
    first.continues_into = second.file
    first.open_at_end = second.open_at_end
    first.rejection_reasons |= second.rejection_reasons


# Exceptions
class DataError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)

class EndOfEvent(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
