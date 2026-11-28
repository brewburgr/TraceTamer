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

from typing import NoReturn, Any
import numpy as np
from scipy.ndimage import gaussian_filter, rank_filter, grey_closing, uniform_filter1d
from math import ceil, floor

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

    def context_samples(self) -> int:
        """Neighbouring samples needed either side for an edge-free estimate.

        Counted in the same downsampled samples `estimate_baseline` is given.
        Where a trace is a slice of a longer recording, supplying this many of
        the samples that physically preceded and followed it makes the estimate
        over the trace's own extent identical to the one the whole recording
        would have produced. Zero means the estimate does not depend on where
        the recording happened to be cut.
        """
        return 0

    def update_settings(self, settings: dict[str, Any]) -> None:
        for key, value in settings.items():
            if key not in self.settings:
                raise ValueError(f"Unknown setting for {self.__class__.__name__}: {key}")
            self.settings[key] = value

class MorphologicalEstimator(BaselineEstimator):
    """Baseline from a grey closing, which steps over events rather than
    averaging across them.

    Under review, and may be reworked or removed. The closing is a maximum of
    minima, so on a noisy trace it settles above the signal rather than on it,
    by an amount that grows with the kernel. Boundary refinement then looks for
    a return to within a few multiples of the local noise of that baseline, and
    for a wide kernel the offset can exceed the band it is looking in, so the
    walk never finds its edge and runs to the end of the trace. The rank
    estimator has no such bias and is the default.
    """

    def __init__(self, kernel_size: int = 1000, smoothing: float | None = 5) -> None:
        super().__init__()
        self.settings["kernel_size"] = kernel_size
        self.settings["smoothing"] = smoothing
        self.descriptions = {
            "kernel_size":
                "Width, in downsampled samples, of the kernel of the closing morphological operation "
                "causing the trace to close over the events. Must be comfortably wider than "
                "the longest event, or the baseline will bend into it and that "
                "event will be partly cancelled out. Note that this estimator is "
                "under review and may be reworked or removed: the closing settles "
                "above a noisy trace by an amount that grows with this kernel, "
                "which can outrun the band boundary refinement looks in.",
            "smoothing":
                "Gaussian blur applied to the baseline after the events have been "
                "closed over, which removes the steps the closing leaves behind. "
                "Larger gives a smoother baseline that follows sharp jumps less "
                "closely.",
        }
        self.name = "Morphological Estimator"

    def context_samples(self) -> int:
        # The closing is a dilation followed by an erosion, each reaching half
        # a kernel, so one sample can move the result a whole kernel away; the
        # Gaussian that follows adds scipy's four-sigma truncation.
        smoothing = self.settings["smoothing"]
        reach = max(0, self.settings["kernel_size"] - 1)
        return reach + (ceil(4 * smoothing) if smoothing else 0)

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

    def context_samples(self) -> int:
        # One window, centred, so a sample reaches half of it either way. A
        # constant percentile of the whole trace has no window to run off.
        kernel = self.settings["kernel_size"]
        return 0 if kernel is None else kernel // 2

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

    def context_samples(self) -> int:
        # As for the rank estimator: one centred window, half a kernel either way.
        kernel = self.settings["kernel_size"]
        return 0 if kernel is None else kernel // 2

    def estimate_baseline(self, data: np.ndarray) -> np.ndarray:
        if self.settings["kernel_size"] is None:
            return np.full(data.shape, np.mean(data), dtype=float)
        return uniform_filter1d(np.asarray(data, dtype=float), size=self.settings["kernel_size"])
