import numpy as np
from typing import Any

class EventRules(dict):
    def __init__(self, keys: list[str], vals: list[Any], **kwargs: Any) -> None:
        super().__init__()
        self.valid_keys = ["dip tolerance",
                           "event padding",
                           "decimate factor",
                           "refine end smoothing",
                           "threshold"]
        self.defaults = {"dip tolerance": 100, 
                         "event padding": 250, 
                         "decimate factor": 10, 
                         "refine end smoothing": 5, 
                         "threshold": -0.05}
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
                 ds_time: float | None = None) -> None:
        self.name = name
        self.file = file
        self.raw = raw
        self.ds = ds
        self.bsln_removed = bsln_removed
        self.file_idx_start = file_coords[0]
        self.file_idx_end = file_coords[1]
        self.time_increment_raw = time_increment
        self.time_increment_ds = ds_time

        def get_data(self) -> np.ndarray:
            return self.data

        def get_name(self) -> str:
            return self.name

        def get_file_coords(self) -> tuple[int, int]:
            return self.file_idx_start, self.file_idx_end

class EventManager:
    def __init__(self) -> None:
        self.events: dict[str, Event] = {}

    def add_event(self, event: Event) -> None:
        self.events[event.name] = event

    def __len__(self) -> int:
        return len(self.events)

def make_padded_event(name: str, data: np.ndarray, padded: np.ndarray, start: int, end: int, file: str) -> Event:
    event = Event(name, data, start, end, file)
    event.padded = padded
    return event
