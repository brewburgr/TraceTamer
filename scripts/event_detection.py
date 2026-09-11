from statistics import median
import numpy as np
from scipy.ndimage import gaussian_filter
import nptdms as tdms

class EndOfFiles(Exception):
    def __init__(self, message):
        super().__init__(message)

class FirstFile(Exception):
    def __init__(self, message):
        super().__init__(message)

class DataError(Exception):
    def __init__(self, message):
        super().__init__(message)

class EndOfEvent(Exception):
    def __init__(self, message):
        super().__init__(message)
        
class Filter:
    def __init__(self):
        pass

    def next_sample(self, sample):
        
        pass

    def reset(self):
        pass

class RollingMedian(Filter):
    """Sliding-window median filter that flags samples deviating from the trend.

    Maintains a rolling window of the last `window_size` samples and tracks a
    running median (`val`) plus a deviation threshold (`thresh`) derived from
    either the window's interquartile range or its standard deviation. Each
    call to `next_sample` compares the incoming sample against `val`/`thresh`
    to decide whether it is an outlier ("trigger"), and only samples that are
    not triggers are folded into the window and used to update the median and
    threshold.
    """

    def __init__(self, window_size, thresh_method="iqr"):
        """Create a filter over windows of `window_size` samples.

        `thresh_method` selects how the deviation threshold is computed:
        "iqr" (half the interquartile range) or "std" (twice the standard
        deviation).
        """
        super().__init__()
        self.window_size = window_size
        self.window = []
        self.val = None
        self.thresh = None

        self._validate_thresh_method(thresh_method)
        self.thresh_method = thresh_method

    def _compute_val(self):
        """Recompute and store the median of the current window.

        Returns the previous `val` unchanged if the window is not yet full.
        """
        if len(self.window) == self.window_size:
            val = median(self.window)
        else:
            val = self.val
        self.val = val
        return val

    def set_val(self, val):
        """Manually override the current median value."""
        self.val = val

    def set_thresh(self, thresh):
        """Manually override the current deviation threshold."""
        self.thresh = thresh

    def _validate_thresh_method(self, thresh_method):
        """Raise ValueError unless `thresh_method` is 'iqr' or 'std'."""
        if thresh_method not in ["iqr", "std", "fixed"]:
            raise ValueError("thresh_method must be 'iqr', 'std' or 'fixed'")

    def _compute_thresh(self):
        """Recompute and store the deviation threshold from the current window."""
        if len(self.window) < self.window_size:
            return self.thresh
        if self.thresh_method == "iqr":
            q1, q3 = np.percentile(self.window, [25, 75])
            thresh = (q3 - q1)/2
        elif self.thresh_method == "std":
            thresh = np.std(self.window)*2
        elif self.thresh_method == "fixed":
            thresh = self.thresh
        self.thresh = thresh
        return thresh

    def next_sample(self, sample):
        """Feed in the next sample and report whether it is an outlier.

        Returns True and leaves the window/median/threshold untouched if
        `sample` deviates from `val` by more than `thresh`. Otherwise appends
        `sample` to the window (dropping the oldest entry if over
        `window_size`), refreshes `val` and `thresh`, and returns False.
        """
        if abs(sample-self.val) > self.thresh:
            trigger = True
            return trigger
        else:
            trigger = False
        self.window.append(sample)
        if len(self.window) > self.window_size:
            self.window.pop(0)
        self._compute_val()
        self._compute_thresh()
        return trigger

    def reset_window(self):
        """Clear the sample window."""
        self.window = []

    def reset(self):
        """Clear the window and reset the median and threshold to None."""
        self.reset_window()
        self.set_val(None)
        self.set_thresh(None)

class EventRules(dict):
    def __init__(self, dip_tolerance=100, event_padding=250):
        super().__init__()
        self["dip_tolerance"] = dip_tolerance
        self["event_padding"] = event_padding

class Event:
    def __init__(self, name, data, padded, padding_amount, file_coords: tuple[int], file):
        self.data = data
        self.padded = padded
        self.file_idx_start = file_coords[0]
        self.file_idx_end = file_coords[1]
        self.file = file

        self.event_start_index, self.event_end_index = padding_amount, len(padded)-padding_amount


        def get_data(self):
            return self.data

        def get_name(self):
            return self.name

        def get_padded(self):
            return self.padded

        def get_file_coords(self):
            return self.file_idx_start, self.file_idx_end

def make_padded_event(name, data, padded, start, end, file):
    event = Event(name, data, start, end, file)
    event.padded = padded
    return event

class EventExtractor:
    def __init__(self, traces_manager, rules: EventRules, filter):
        self.traces_manager = traces_manager
        self.filter = filter
        self.rules = rules

    def run_until_next_event(self):
        active_trace = self.traces_manager.get_current_trace()
        last_read_sample = active_trace.get_current_sample()
        for sample_idx, sample in active_trace.iter_range(last_read_sample):
            if self.filter.next_sample(sample):
                active_trace.set_sample(sample_idx)
                return sample_idx
        self.next_trace()

    def next_return_to_baseline(self):
        active_trace = self.traces_manager.get_current_trace()
        last_read_sample = active_trace.get_current_sample()
        for sample_idx, sample in active_trace.iter_from(last_read_sample):
            if not self.filter.next_sample(sample):
                active_trace.set_current_sample(sample_idx)
                return sample_idx
        raise DataError("No return to baseline before end of current trace.")

    def check_next_samples(self,n_samples):
        active_trace = self.traces_manager.get_current_trace()
        last_read_sample = active_trace.get_current_sample()
        for sample_idx, sample in active_trace.iter_range(last_read_sample, last_read_sample+n_samples):
            if self.filter.next_sample(sample):
                return sample_idx
        return None

    def estimate_event_limits(self):
        start = self.active_trace.get_current_sample()
        recovers = True
        while recovers:
            next_end = self.next_return_to_baseline()
            recovers = self.check_next_samples(self.rules["dip_tolerance"])
            if recovers:
                self.active_trace.set_current_sample(recovers)
        end = next_end
        return start, end

    def walk_down_edge(self, start, direction, tolerance=2, smoothing=5, maxsteps=None):
        """Refine the start or end of an event by walking down the rising or falling
        edge. Same algorithm as the peak detector's edge finder: step outward from
        `start` in `direction` (-1 left, +1 right) over a gaussian-smoothed copy of
        the current trace, tracking the sign of the local gradient. Once the
        gradient has reversed for `tolerance` consecutive steps, the edge has
        flattened out and that point is returned as the refined limit.
        """
        data = self.traces_manager.get_current_trace().get_smoothed(smoothing)
        low, high = 0, len(data) - 1
        start = int(start)

        grad = 0
        strikes = 0
        step = 0
        while True:
            step += 1
            pos = start + direction * step
            if pos < low or pos > high:
                limit = high if direction > 0 else low
                break
            new_grad = np.sign(data[pos] - data[pos - direction])
            if new_grad * grad < 0:
                strikes += 1
                if strikes >= tolerance:
                    limit = pos - direction * (1 + tolerance)
                    break
            else:
                strikes = 0
                grad = new_grad

        if maxsteps is not None and abs(limit - start) > maxsteps:
            limit = start + direction * maxsteps
        return min(high, max(low, limit))

    def extract_event(self,name,start,end,file):
        return Event(name,self.traces_manager.get_current_trace().get_data()[start:end],start,end,file)

    def next_trace(self):
        try:
            self.traces_manager.next_file()
        except EndOfFiles:
            self.finish()
        self.reinit_filter()

    def reinit_filter(self):
        self.filter.reset()

    def finish(self):
        pass

class TracesManager:
    def __init__(self):
        self.traces = []
        self.current_file_idx = None

    def switch_trace(self, file_idx):
        """Switch to the trace at the given file index and return it."""
        if file_idx < 0:
            raise IndexError("File index must be non-negative.")
        if file_idx >= len(self.traces):
            raise IndexError("File index out of range.")
        self.current_file_idx = file_idx
        return self.get_current_trace()

    def get_current_trace(self):
        return self.traces[self.current_file_idx]

    def next_file(self):
        if self.current_file_idx is None:
            self.switch_trace(0)
        else:
            try:
                self.switch_trace(self.current_file_idx + 1)
            except IndexError:
                raise EndOfFiles("Last file")

    def prev_file(self):
        try:
            self.switch_trace(self.current_file_idx - 1)
        except IndexError:
            raise FirstFile("First file")

    def __getitem__(self, sample_idx):
        """Get the trace at the given sample index without switching the current trace index."""
        return self.traces[sample_idx]

def traces_manager_from_filelist(files) -> TracesManager:
    manager = TracesManager()
    for file in files:
        manager.traces.append(Trace(get_data(file), file))
    return manager

def get_data(file):
    """Load the channel with the most samples from a tdms file.

    Reads `file` and returns the data (as a numpy array) of whichever
    channel, across all groups, has the largest number of samples.
    """
    tdms_file = tdms.TdmsFile.read(file)
    channels = [channel for group in tdms_file.groups() for channel in group.channels()]
    largest_channel = max(channels, key=len)
    return largest_channel[:]

class Trace:
    def __init__(self, data, name):
        self.data = data
        self.current_sample_idx = None
        self.name = name
        self._smoothed_cache = {}

    def set_sample(self, sample_idx):
        self.current_sample_idx = sample_idx
        return self

    def get_current_sample(self):
        return self.current_sample_idx

    def get_name(self):
        return self.name

    def get_smoothed(self, sigma):
        """Gaussian-smoothed copy of `data`, computed once per sigma and cached
        for the lifetime of this trace."""
        if sigma not in self._smoothed_cache:
            self._smoothed_cache[sigma] = gaussian_filter(self.data, sigma=sigma)
        return self._smoothed_cache[sigma]

    def iter_range(self, sample_idx_start, sample_idx_end=None):
        return TraceIterator(self.data, sample_idx_start, sample_idx_end)

    def __getitem__(self, sample_idx):
        return self.data[sample_idx]

class TraceIterator:
    def __init__(self, trace, start_sample=0, end_sample=None):
        self.trace = trace
        self.current_sample_idx = start_sample
        self.end_sample = end_sample

    def __iter__(self):
        return self


    def __next__(self):
        if self.current_sample_idx is None:
            self.current_sample_idx = 0
        if self.end_sample is not None:
            if self.current_sample_idx >= self.end_sample:
                raise StopIteration
        if self.end_sample is None:
            if self.current_sample_idx >= len(self.trace):
                raise StopIteration
        sample = self.trace[self.current_sample_idx]
        self.current_sample_idx += 1
        return self.current_sample_idx-1, sample

class EventManager:
    def __init__(self):
        self.events = {}

    def add_event(self, event):
        self.events[event.name] = event