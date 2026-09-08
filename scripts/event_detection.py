from statistics import median
import numpy as np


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
        if thresh_method not in ["iqr", "std"]:
            raise ValueError("thresh_method must be 'iqr' or 'std'")

    def _compute_thresh(self):
        """Recompute and store the deviation threshold from the current window."""
        if len(self.window) < self.window_size:
            return self.thresh
        if self.thresh_method == "iqr":
            q1, q3 = np.percentile(self.window, [25, 75])
            thresh = (q3 - q1)/2
        elif self.thresh_method == "std":
            thresh = np.std(self.window)*2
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
        