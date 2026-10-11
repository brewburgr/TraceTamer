import numpy as np
from traces import (
    TracesManager,
    Trace,
    refine_edge_to_baseline,
    robust_noise_sigma,
)
from events import Event, EventRules, EventManager
from baseline import BaselineEstimator
from utils import fix_gaps, get_lims
from typing import Any

class EventExtractor:
    def __init__(self, traces_manager: TracesManager,
                  rules: EventRules, 
                  baseline_method: BaselineEstimator, denoiser=None) -> None:
        
        self.traces_manager = traces_manager
        self.baseline_estimator = baseline_method
        self.rules = rules
        self.denoiser = denoiser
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
            trace.downsample(factor)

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
        if trace.experiment_time_offset is not None:
            event_manager.experiment_time_offsets[trace.get_name()] = trace.experiment_time_offset
        padding = self.rules['event padding']
        factor = self.rules['decimate factor']
        self.prepare_trace(trace)

        noisy = False
        if self.rules['skip noisy traces']:
            _, noise = robust_noise_sigma(trace.get_baseline_removed_data())
            if noise > self.rules['noise limit']:
                self.rejected_noisy_traces.append(trace.get_name())
                noisy = True

        candidates=trace.threshold_points(self.rules['threshold'])
        fixed=fix_gaps(candidates, maxgap=int(self.rules['dip tolerance']))
        event_seeds=get_lims(fixed)
        for raw_start, raw_end in self._refined_event_bounds(trace, event_seeds):
            name = f"Event {len(event_manager)+1}"
            event=trace.extract_event(name, raw_start // factor, raw_end // factor,
                                      padding, raw_bounds=(raw_start, raw_end))
            event_manager.add_event(event)
            if self.rules['reject kickouts'] and self.is_kickout(event):
                self.rejected_kickouts += 1
                event_manager.set_rejected(name, True, reason="kickout")
            if noisy:
                event_manager.set_rejected(name, True, reason="noisy trace")
        return event_manager

    def prepare_trace(self, trace: Trace) -> None:
        """Apply full-trace denoising, downsample, then estimate/remove the baseline."""
        trace.denoise(self.denoiser)
        trace.downsample(self.rules['decimate factor'])
        data = trace.get_detection_data(downsampled=True)
        trace.set_baseline(self.baseline_estimator.estimate_baseline(data))
        trace.remove_baseline()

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
        return event_manager


    def finish(self) -> None:
        print("Finished!")
        pass

# Exceptions
class DataError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)

class EndOfEvent(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
