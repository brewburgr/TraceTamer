import numpy as np
from math import ceil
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
                  baseline_method: BaselineEstimator) -> None:
        
        self.traces_manager = traces_manager
        self.baseline_estimator = baseline_method
        self.rules = rules
        self.reset_report()

    def reset_report(self) -> None:
        """Clear the record of what the last run rejected."""
        self.skipped_traces: list[str] = []
        self.rejected_kickouts = 0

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
        padding = self.rules['event padding']
        factor = self.rules['decimate factor']
        data=trace.downsample(factor)
        bsln=self.baseline_estimator.estimate_baseline(data)
        trace.set_baseline(bsln)
        trace.remove_baseline()

        if self.rules['skip noisy traces']:
            _, noise = robust_noise_sigma(trace.get_baseline_removed_data())
            if noise > self.rules['noise limit']:
                self.skipped_traces.append(trace.get_name())
                return event_manager

        candidates=trace.threshold_points(self.rules['threshold'])
        fixed=fix_gaps(candidates, maxgap=int(self.rules['dip tolerance']))
        event_seeds=get_lims(fixed)
        # Refinement works on the downsampled signal the limits were found in, so
        # the raw padding is converted to cover the same region of it.
        baseline_window = ceil(padding / factor)
        sigma = self.rules['edge noise sigma']
        for start, end in event_seeds:
            name = f"Event {len(event_manager)+1}"
            start, end = self.refine_ends(trace, start, end, baseline_window, sigma)
            event=trace.extract_event(name, start, end, padding)
            if self.rules['reject kickouts'] and self.is_kickout(event):
                self.rejected_kickouts += 1
                continue
            event_manager.add_event(event)
        return event_manager

    def is_kickout(self, event: Event) -> bool:
        """Whether the event's raw peak-to-peak range marks it as a kickout.

        Measured across the event itself, at raw resolution: decimation smooths
        away the brief excursions that characterise these.
        """
        start, end = event.limit_indices(downsampled=False)
        return bool(np.ptp(event.raw[start:end]) > self.rules['kickout range'])

    def refine_ends(self, trace: Trace, start: int, end: int,
                    baseline_window: int, n_sigma: float) -> tuple[int, int]:
        """Walk both limits out to where the signal settles back to baseline."""
        signal = trace.get_baseline_removed_data()
        return (
            refine_edge_to_baseline(signal, start, -1, baseline_window, n_sigma=n_sigma),
            refine_edge_to_baseline(signal, end, +1, baseline_window, n_sigma=n_sigma),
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

