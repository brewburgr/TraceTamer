import numpy as np
from scipy.ndimage import gaussian_filter
from traces import TracesManager, Trace, gradient_descent_edge_refinement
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
        data=trace.downsample(self.rules['decimate factor'])
        bsln=self.baseline_estimator.estimate_baseline(data)
        trace.set_baseline(bsln)
        trace.remove_baseline()
        smoothed=gaussian_filter(trace.baseline_removed, sigma=self.rules['refine end smoothing'])
        candidates=trace.threshold_points(self.rules['threshold'])
        fixed=fix_gaps(candidates)
        event_seeds=get_lims(fixed)
        for start, end in event_seeds:
            name = f"Event {len(event_manager)+1}"
            new_start, new_end=self.refine_ends(smoothed, start, end)
            event=trace.extract_event(name, new_start, new_end, padding)
            event_manager.add_event(event)
        return event_manager

    def process_all_traces(self) -> EventManager:
        event_manager = EventManager()
        for trace in self.traces_manager:
            self.process_trace(trace, event_manager)
        return event_manager

    def refine_ends(self, smoothed: np.ndarray, start: int, end: int, **kwargs) -> tuple[int, int]:
        new_start=gradient_descent_edge_refinement(smoothed, start, -1, **kwargs)
        new_end=gradient_descent_edge_refinement(smoothed, end, 1, **kwargs)
        return new_start, new_end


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

