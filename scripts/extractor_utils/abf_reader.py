"""Optional ABF current reader. Importing this module never imports pyabf."""
from dataclasses import dataclass
import importlib
import importlib.util

import numpy as np


def abf_available():
    return importlib.util.find_spec("pyabf") is not None


def open_abf(path):
    if not abf_available():
        raise ImportError("ABF reading requires the optional pyabf package.")
    pyabf = importlib.import_module("pyabf")
    return pyabf.ABF(path, loadData=False)


def current_scale(unit):
    """Convert explicitly labelled current to nA; never treat voltage as current."""
    unit = str(unit).strip().replace("µ", "u").replace("μ", "u")
    scales = {"pA": 1e-3, "nA": 1.0, "uA": 1e3, "mA": 1e6, "A": 1e9}
    if unit not in scales:
        raise ValueError(f"ABF channel units {unit!r} are not supported current units.")
    return scales[unit]


@dataclass(frozen=True)
class ABFSweep:
    path: str
    channel: int
    sweep: int
    increment: float
    scale: float

    def load(self, _name):
        abf = open_abf(self.path)
        abf.setSweep(self.sweep, channel=self.channel)
        return np.asarray(abf.sweepY, dtype=float) * self.scale


def sweep_sources(path, abf, channel):
    scale = current_scale(abf.adcUnits[channel])
    increment = float(abf.dataSecPerPoint)
    if not np.isfinite(increment) or increment <= 0:
        raise ValueError("ABF sample interval must be positive and finite.")
    width = len(str(abf.sweepCount))
    return {
        f"{path} [channel {channel + 1}, sweep {sweep + 1:0{width}d}]":
        ABFSweep(path, channel, sweep, increment, scale)
        for sweep in abf.sweepList
    }
