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
from typing import Any

class EventRules(dict):
    def __init__(self, keys: list[str], vals: list[Any], **kwargs: Any) -> None:
        super().__init__()
        self.valid_keys = ["dip tolerance",
                           "event padding",
                           "decimate factor",
                           "threshold",
                           "boundary threshold",
                           "edge noise sigma",
                           "reject kickouts",
                           "kickout range",
                           "skip noisy traces",
                           "noise limit",
                           "join traces"]
        self.defaults = {"dip tolerance": 11,
                         "event padding": 250,
                         "decimate factor": 10,
                         "threshold": -0.1,
                         "boundary threshold": 0.005,
                         "edge noise sigma": 2.0,
                         "reject kickouts": False,
                         "kickout range": 10.0,
                         "skip noisy traces": False,
                         "noise limit": 0.02,
                         "join traces": True}
        # Kept beside the defaults so a new rule is documented where it is
        # defined, rather than only in whichever interface exposes it.
        self.descriptions = {
            "dip tolerance":
                "How big the maximum gap can be, in downsampled space, between "
                "samples meeting the thresholding criteria whilst being counted "
                "as part of the same event. The same window is applied to the raw "
                "gap after boundary refinement, and covered candidates are absorbed. "
                "If multiple events are being conjoined, "
                "lower it. If events are being split, raise it. Must be odd.",
            "event padding":
                "Raw samples kept either side of each detected event. This "
                "also sets the raw-sample window used to estimate local noise for "
                "boundary refinement. The reference level uses the detection baseline.",
            "boundary threshold":
                "Legacy depth used to initialise simple-threshold preprocessing, "
                "in nA. A value of 0.005 means "
                "baseline minus 0.005 nA.",
            "decimate factor":
                "How much the trace is downsampled before events are detected. "
                "Note that this does not necessarily mean losing information! If your "
                "signal is lowpass filtered at 50 kHz, and your sampling rate is 1 MHz, "
                "decimating by a factor of 10 is information-preserving and removes "
                "exogenous noise.",
            "threshold":
                "The level, in nA, that the baseline-corrected signal must fall "
                "below for a sample to count as part of an event. More negative "
                "finds only deeper blockades; closer to zero catches shallow ones "
                "but risks triggering on noise.",
            "edge noise sigma":
                "Each event boundary is refined on the raw trace by waiting for five "
                "consecutive raw samples within (this value)x(noise) of the existing "
                "detection baseline, interpolated to raw resolution. Local noise is "
                "estimated from baseline-subtracted samples in the event-padding "
                "window outside each detected edge. If denoising is enabled, its "
                "raw-resolution signal is used. "
                "Setting this too low makes event limits spread out (longer events); "
                "too high makes them narrow (shorter events).",
            "reject kickouts":
                "Flag events whose raw peak-to-peak range exceeds the kickout "
                "range as rejected. They remain available for inspection.",
            "kickout range":
                "Peak-to-peak range, in nA, above which an event is treated as a "
                "kickout rather than a blockade. Measured on the raw samples "
                "across the event itself, excluding its padding.",
            "skip noisy traces":
                "Flag all detected events in a trace whose baseline noise exceeds "
                "the noise limit as rejected, keeping them for inspection.",
            "join traces":
                "Whether the files are consecutive parts of one recording. When "
                "they are, each trace's baseline is estimated with its neighbours' "
                "samples attached rather than with the trace mirrored back on "
                "itself, and an event still under way at the end of one file is "
                "joined to the one that opens the next. Turn it off for a set of "
                "unrelated files, where neither is true and both would corrupt "
                "the result.",
            "noise limit":
                "Baseline noise, in nA, above which a trace's events are rejected. "
                "Measured robustly (a scaled median absolute deviation) so that "
                "the events themselves do not inflate it.",
        }
        self.update(self.defaults)
        self._check_keys(keys)
        self.update(zip(keys, vals))

    def _check_keys(self, keys: list[str]) -> None:
        if len(keys) != len(set(keys)):
            raise ValueError("Keys must be unique.")

        for key in keys:
            if key not in self.valid_keys:
                raise ValueError(f"Invalid key: {key}")

class Event:
    def __init__(self, name: str, file: str, file_coords: tuple[int, int],
                 raw: np.ndarray,
                 ds: np.ndarray | None = None,
                 bsln_removed: np.ndarray | None = None,
                 time_increment: float | None = None,
                 ds_time: float | None = None,
                 lead_padding_raw: int = 0,
                 lead_padding_ds: int = 0,
                 reject: bool = False,
                 raw_coords: tuple[int, int] | None = None,
                 open_at_start: bool = False,
                 open_at_end: bool = False) -> None:
        self.name = name
        self.file = file
        self.raw = raw
        self.ds = ds
        self.bsln_removed = bsln_removed
        self.denoised = None
        self.denoised_ds = None
        self.denoising_key = None
        self.file_idx_start = file_coords[0]
        self.file_idx_end = file_coords[1]
        self.raw_coords = raw_coords
        self.time_increment_raw = time_increment
        self.time_increment_ds = ds_time
        # Samples of padding actually present before the event, per
        # representation. Shorter than requested where the window was clamped to
        # the start of the trace.
        self.lead_padding_raw = lead_padding_raw
        self.lead_padding_ds = lead_padding_ds
        # Whether the signal had still not returned to baseline when the trace
        # ran out, at either end: the event may carry on into the file next to
        # this one. `continues_into` names that file once the two are joined.
        self.open_at_start = open_at_start
        self.open_at_end = open_at_end
        self.continues_into: str | None = None
        self.continuation_raw = 0
        # Keep causes separate so changing a filter cannot undo a manual rejection.
        self.rejection_reasons: set[str] = {"manual"} if reject else set()

    @property
    def reject(self) -> bool:
        """Rejected events stay in the manager but are excluded from export."""
        return bool(self.rejection_reasons)

    @reject.setter
    def reject(self, rejected: bool) -> None:
        if rejected:
            self.rejection_reasons.add("manual")
        else:
            self.rejection_reasons.clear()

    def filter_values(self) -> dict[str, float]:
        """Physical quantities at raw resolution, excluding event padding.

        Charge uses the leading-padding offset, matching the Tab 1 hand-off.
        Peak current is the positive blockade depth; mean current stays signed.
        Noise is the standard deviation of the available padding samples.
        Missing samples/timing produce NaN, which fails an enabled filter.
        """
        start, end = self.limit_indices(downsampled=False)
        core = self.raw[start:end]
        corrected = core - self.raw_offset()
        padding = np.concatenate((self.raw[:start], self.raw[end:]))
        step = self.time_increment_raw
        return {
            "charge": (float(-np.sum(corrected) * step * 1e6)
                       if core.size and step is not None else float("nan")),
            "duration": (float(core.size * step * 1e6)
                         if core.size and step is not None else float("nan")),
            "current_range": float(np.ptp(core)) if core.size else float("nan"),
            "peak_current": float(np.maximum(0., -np.min(corrected))) if core.size else float("nan"),
            "mean_current": float(np.mean(corrected)) if core.size else float("nan"),
            "noise": float(np.std(padding)) if padding.size else float("nan"),
        }

    @property
    def downsample_factor(self) -> int:
        """Raw samples per downsampled sample."""
        if self.time_increment_raw is None or self.time_increment_ds is None:
            raise ValueError(f"{self.name} has no downsampled timing information.")
        return int(round(self.time_increment_ds / self.time_increment_raw))

    @staticmethod
    def _leading_offset(samples: np.ndarray, lead_padding: int) -> float:
        """Median of the leading padding samples, or 0.0 if there are none."""
        if lead_padding <= 0:
            return 0.0
        return float(np.median(samples[:lead_padding]))

    def raw_offset(self) -> float:
        """Baseline level before the event, from the raw leading padding."""
        return self._leading_offset(self.raw, self.lead_padding_raw)

    def ds_offset(self) -> float:
        """Baseline level before the event, from the downsampled leading padding."""
        if self.ds is None:
            raise ValueError(f"{self.name} has no downsampled data.")
        return self._leading_offset(self.ds, self.lead_padding_ds)

    def raw_offset_corrected(self) -> np.ndarray:
        """Raw samples shifted so the padding before the event sits at zero.

        A single constant offset rather than a subtracted baseline estimate: it
        anchors the start of the event without reshaping it or inheriting any
        bias from the estimator.
        """
        return self.raw - self.raw_offset()

    def ds_offset_corrected(self) -> np.ndarray:
        """Downsampled samples shifted so the padding before the event sits at zero."""
        if self.ds is None:
            raise ValueError(f"{self.name} has no downsampled data.")
        return self.ds - self.ds_offset()

    def denoised_samples(self, downsampled: bool = False, corrected: bool = False) -> np.ndarray:
        """Denoised event samples, optionally offset corrected like the raw export."""
        samples = self.denoised_ds if downsampled else self.denoised
        if samples is None:
            raise ValueError(f"{self.name} has no denoised data.")
        padding = self.lead_padding_ds if downsampled else self.lead_padding_raw
        return samples - self._leading_offset(samples, padding) if corrected else samples

    def limit_indices(self, downsampled: bool = True) -> tuple[int, int]:
        """Where the detected limits fall within the stored samples.

        The stored window is the detected event plus padding either side, so the
        limits sit `lead_padding` in from the start. Returned as a half-open
        range, the second index being one past the event's last sample.
        """
        core = self.file_idx_end - self.file_idx_start + 1
        if downsampled:
            return self.lead_padding_ds, self.lead_padding_ds + core
        if self.raw_coords is not None:
            return self.lead_padding_raw, self.lead_padding_raw + self.raw_coords[1] - self.raw_coords[0] + 1
        factor = self.downsample_factor if self.ds is not None else 1
        return self.lead_padding_raw, self.lead_padding_raw + core * factor

    def raw_file_coords(self) -> tuple[int, int]:
        """Event start and end as raw-resolution sample indices in the source file."""
        if self.raw_coords is not None:
            return self.raw_coords
        factor = self.downsample_factor
        return self.file_idx_start * factor, (self.file_idx_end + 1) * factor - 1

class EventManager:
    def __init__(self) -> None:
        self.events: dict[str, Event] = {}
        # First-sample time in seconds relative to each source's experiment start.
        # No absolute timestamps or persisted detection state are stored here.
        self.experiment_time_offsets: dict[str, float] = {}

    def experiment_time_bounds(self, event: Event) -> tuple[float, float] | None:
        """Event start/last-sample times in experiment-relative seconds.

        Uses raw event limits, excluding padding and retaining sub-decimation
        precision. None means the source timing or sample interval is unknown.
        """
        offset = self.experiment_time_offsets.get(event.file)
        increment = event.time_increment_raw
        if offset is None or increment is None:
            return None
        if event.raw_coords is None and event.ds is None:
            start, end = event.file_idx_start, event.file_idx_end
        else:
            start, end = event.raw_file_coords()
        return offset + start * increment, offset + end * increment

    def add_event(self, event: Event) -> None:
        self.events[event.name] = event

    def remove_event(self, name: str) -> Event | None:
        """Reject the named event while retaining it for browsing and restoration."""
        return self.set_rejected(name, True)

    def set_rejected(self, name: str, rejected: bool,
                     reason: str | None = "manual") -> Event | None:
        event = self.events.get(name)
        if event is not None:
            if rejected:
                event.rejection_reasons.add(reason or "manual")
            elif reason is None:
                event.rejection_reasons.clear()
            else:
                event.rejection_reasons.discard(reason)
        return event

    @property
    def accepted_events(self) -> list[Event]:
        """Events eligible for export, in browsing order."""
        return [event for event in self.events.values() if not event.reject]

    def apply_filters(self, limits: dict[str, tuple[float, float]],
                      events: list[Event] | None = None,
                      override_manual: bool = False) -> None:
        """Update filter rejection, optionally replacing all previous decisions."""
        decisions = []
        for event in self.events.values() if events is None else events:
            failed = False
            if limits:
                values = event.filter_values()
                failed = any(not np.isfinite(values[key]) or not lower <= values[key] <= upper
                             for key, (lower, upper) in limits.items())
            decisions.append((event, failed))
        for event, failed in decisions:
            if override_manual:
                event.rejection_reasons.clear()
            self.set_rejected(event.name, failed, reason="filter")

    def __len__(self) -> int:
        return len(self.events)

def make_padded_event(name: str, data: np.ndarray, padded: np.ndarray, start: int, end: int, file: str) -> Event:
    event = Event(name, data, start, end, file)
    event.padded = padded
    return event
