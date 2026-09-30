import numpy as np
from typing import Any

class EventRules(dict):
    def __init__(self, keys: list[str], vals: list[Any], **kwargs: Any) -> None:
        super().__init__()
        self.valid_keys = ["dip tolerance",
                           "event padding",
                           "decimate factor",
                           "threshold",
                           "edge noise sigma",
                           "reject kickouts",
                           "kickout range",
                           "skip noisy traces",
                           "noise limit"]
        self.defaults = {"dip tolerance": 11,
                         "event padding": 250,
                         "decimate factor": 10,
                         "threshold": -0.05,
                         "edge noise sigma": 2.0,
                         "reject kickouts": False,
                         "kickout range": 10.0,
                         "skip noisy traces": False,
                         "noise limit": 0.02}
        # Kept beside the defaults so a new rule is documented where it is
        # defined, rather than only in whichever interface exposes it.
        self.descriptions = {
            "dip tolerance":
                "How big the maximum gap can be, in downsampled space, between "
                "samples meeting the thresholding criteria whilst being counted "
                "as part of the same event. If multiple events are being conjoined, "
                "lower it. If events are being split, raise it. Must be odd.",
            "event padding":
                "Raw samples kept either side of each detected event. This "
                "also sets the number of samples used to determine the local noise "
                "level. This is used to refine the end of an event as well, so keep "
                "it at a sensible value (>100 at least).",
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
                "The end of an event is refined by waiting for the signal to settle to "
                "within (this value)x(noise) of the local baseline for several samples. "
                "Setting this too low makes event limits spread out (longer events); "
                "too high makes them narrow (shorter events).",
            "reject kickouts":
                "Discard events whose raw peak-to-peak range exceeds the kickout "
                "range, rather than extracting them.",
            "kickout range":
                "Peak-to-peak range, in nA, above which an event is treated as a "
                "kickout rather than a blockade. Measured on the raw samples "
                "across the event itself, excluding its padding.",
            "skip noisy traces":
                "Detect no events at all in a trace whose baseline noise exceeds "
                "the noise limit, instead of extracting unreliable events from it.",
            "noise limit":
                "Baseline noise, in nA, above which a whole trace is skipped. "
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
                 lead_padding_ds: int = 0) -> None:
        self.name = name
        self.file = file
        self.raw = raw
        self.ds = ds
        self.bsln_removed = bsln_removed
        self.file_idx_start = file_coords[0]
        self.file_idx_end = file_coords[1]
        self.time_increment_raw = time_increment
        self.time_increment_ds = ds_time
        # Samples of padding actually present before the event, per
        # representation. Shorter than requested where the window was clamped to
        # the start of the trace.
        self.lead_padding_raw = lead_padding_raw
        self.lead_padding_ds = lead_padding_ds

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

    def limit_indices(self, downsampled: bool = True) -> tuple[int, int]:
        """Where the detected limits fall within the stored samples.

        The stored window is the detected event plus padding either side, so the
        limits sit `lead_padding` in from the start. Returned as a half-open
        range, the second index being one past the event's last sample.
        """
        core = self.file_idx_end - self.file_idx_start + 1
        if downsampled:
            return self.lead_padding_ds, self.lead_padding_ds + core
        factor = self.downsample_factor if self.ds is not None else 1
        return self.lead_padding_raw, self.lead_padding_raw + core * factor

    def raw_file_coords(self) -> tuple[int, int]:
        """Event start and end as raw-resolution sample indices in the source file."""
        factor = self.downsample_factor
        return self.file_idx_start * factor, self.file_idx_end * factor

class EventManager:
    def __init__(self) -> None:
        self.events: dict[str, Event] = {}

    def add_event(self, event: Event) -> None:
        self.events[event.name] = event

    def remove_event(self, name: str) -> Event | None:
        """Drop the named event, returning it so the caller can restore it."""
        return self.events.pop(name, None)

    def __len__(self) -> int:
        return len(self.events)

def make_padded_event(name: str, data: np.ndarray, padded: np.ndarray, start: int, end: int, file: str) -> Event:
    event = Event(name, data, start, end, file)
    event.padded = padded
    return event
