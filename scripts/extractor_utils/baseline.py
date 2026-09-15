from typing import NoReturn, Any
import numpy as np
from scipy.ndimage import gaussian_filter, rank_filter, grey_opening
from math import floor

class BaselineEstimator:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.settings: dict[str, Any] = {}
        self.name: str = "Placeholder Baseline Estimator"

    def get_settings(self) -> dict[str, Any]:
        return self.settings

    def estimate_baseline(self, *args: Any) -> NoReturn:
        raise NotImplementedError(f"{self.__class__.__name__} does not implement estimate_baseline.")

    def update_settings(self, settings: dict[str, Any]) -> None:
        for key, value in settings.items():
            if key not in self.settings:
                raise ValueError(f"Unknown setting for {self.__class__.__name__}: {key}")
            self.settings[key] = value

class MorphologicalEstimator(BaselineEstimator):
    def __init__(self, kernel_size: int = 200, smoothing: float | None = 5) -> None:
        super().__init__()
        self.settings["kernel_size"] = kernel_size
        self.settings["smoothing"] = smoothing
        self.name = "Morphological Estimator"

    def estimate_baseline(self, data: np.ndarray) -> np.ndarray:
        inverted_data = -1*data
        opened = grey_opening(inverted_data, size=self.settings["kernel_size"])
        if self.settings["smoothing"] is not None:
            opened = gaussian_filter(opened, sigma=self.settings["smoothing"])
        baseline_estimate = -1*opened
        return baseline_estimate

class RankEstimator(BaselineEstimator):
    def __init__(self, kernel_size: int = 200, percentile: float = 50) -> None:
        super().__init__()
        self.settings["kernel_size"] = kernel_size
        self.settings["rank"] = percentile
        self.name = "Rank Estimator"

    def estimate_baseline(self, data: np.ndarray) -> np.ndarray:
        rank = floor((self.settings["rank"]/100 * self.settings["kernel_size"]))
        size = self.settings["kernel_size"]
        return rank_filter(data,
                           rank=rank,
                           size=size
                           )