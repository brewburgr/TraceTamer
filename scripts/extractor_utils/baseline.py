from typing import NoReturn, Any
import numpy as np
from scipy.ndimage import gaussian_filter, rank_filter, grey_closing, uniform_filter1d
from math import floor

class BaselineEstimator:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.settings: dict[str, Any] = {}
        # One entry per setting, so each is documented where it is defined.
        self.descriptions: dict[str, str] = {}
        self.name: str = "Placeholder Baseline Estimator"

    def get_settings(self) -> dict[str, Any]:
        return self.settings

    def get_descriptions(self) -> dict[str, str]:
        return self.descriptions

    def estimate_baseline(self, *args: Any) -> NoReturn:
        raise NotImplementedError(f"{self.__class__.__name__} does not implement estimate_baseline.")

    def update_settings(self, settings: dict[str, Any]) -> None:
        for key, value in settings.items():
            if key not in self.settings:
                raise ValueError(f"Unknown setting for {self.__class__.__name__}: {key}")
            self.settings[key] = value

class MorphologicalEstimator(BaselineEstimator):
    def __init__(self, kernel_size: int = 1000, smoothing: float | None = 5) -> None:
        super().__init__()
        self.settings["kernel_size"] = kernel_size
        self.settings["smoothing"] = smoothing
        self.descriptions = {
            "kernel_size":
                "Width, in downsampled samples, of the kernel of the closing morphological operation "
                "causing the trace to close over the events. Must be comfortably wider than "
                "the longest event, or the baseline will bend into it and that "
                "event will be partly cancelled out.",
            "smoothing":
                "Gaussian blur applied to the baseline after the events have been "
                "closed over, which removes the steps the closing leaves behind. "
                "Larger gives a smoother baseline that follows sharp jumps less "
                "closely.",
        }
        self.name = "Morphological Estimator"

    def estimate_baseline(self, data: np.ndarray) -> np.ndarray:
        opened = grey_closing(data, size=self.settings["kernel_size"])
        if self.settings["smoothing"] is not None:
            opened = gaussian_filter(opened, sigma=self.settings["smoothing"])
        return opened

class RankEstimator(BaselineEstimator):
    def __init__(self, kernel_size: int | None = 1000, percentile: float = 50) -> None:
        super().__init__()
        self.settings["kernel_size"] = kernel_size
        self.settings["rank"] = percentile
        self.descriptions = {
            "kernel_size":
                "Width, in downsampled samples, of the window slid along the "
                "trace. Each output point is a percentile of the samples in one "
                "window, so the events in a window have to stay the minority of "
                "it: at the median, more than twice the longest event, and twice "
                "that again at the very start or end of a trace, where only half "
                "the window falls on real samples. Too narrow and the baseline "
                "follows the event down instead of stepping over it.",
            "rank":
                "Which percentile of each window becomes the baseline. 50 is the "
                "median, which suits traces where events occupy little of the "
                "window; raise it towards 100 when events are frequent enough to "
                "drag the median down, so the baseline tracks the open-pore level "
                "instead.",
        }
        self.name = "Rank Estimator"

    def estimate_baseline(self, data: np.ndarray) -> np.ndarray:
        if self.settings["kernel_size"] is None:
            return np.full(data.shape, np.percentile(data, self.settings["rank"]), dtype=float)
        rank = floor((self.settings["rank"]/100 * self.settings["kernel_size"]))
        size = self.settings["kernel_size"]
        return rank_filter(data,
                           rank=rank,
                           size=size
                           )


class MeanEstimator(BaselineEstimator):
    def __init__(self, kernel_size: int | None = 1000) -> None:
        super().__init__()
        # None selects a constant over the full trace, using the existing setting.
        self.settings["kernel_size"] = kernel_size
        self.name = "Mean Estimator"
        self.descriptions = {
            "kernel_size": "Width of the rolling averaging window in downsampled samples. "
                           "A mean never steps over an event the way a median or a closing "
                           "does; it is pulled down by about the event depth times the share "
                           "of the window the events occupy. Widen it until that share is "
                           "small, and prefer another estimator where events are frequent.",
        }

    def estimate_baseline(self, data: np.ndarray) -> np.ndarray:
        if self.settings["kernel_size"] is None:
            return np.full(data.shape, np.mean(data), dtype=float)
        return uniform_filter1d(np.asarray(data, dtype=float), size=self.settings["kernel_size"])
