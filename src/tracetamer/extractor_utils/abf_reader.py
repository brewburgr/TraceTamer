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


def abf_current_channels(abf):
    """Every channel labelled with current units.

    ABF files carry voltage channels beside current ones, and the units are the
    only dependable way to tell them apart, so a channel that does not say it
    is a current is never taken for one.
    """
    channels = []
    for channel in abf.channelList:
        try:
            current_scale(abf.adcUnits[channel])
        except ValueError:
            continue
        channels.append(channel)
    return channels


def abf_current_channel(abf):
    """The first channel labelled with current units."""
    channels = abf_current_channels(abf)
    if not channels:
        raise ValueError("No channel labelled with current units was found.")
    return channels[0]


def abf_increment(abf):
    """Seconds per sample, which an ABF carries and a TDMS does not."""
    increment = float(abf.dataSecPerPoint)
    if not np.isfinite(increment) or increment <= 0:
        raise ValueError("ABF sample interval must be positive and finite.")
    return increment


def abf_data(path, channel=None):
    """The current trace in nA, with the signature of `utils.get_data`.

    Refuses a file of more than one sweep. The sweeps of an episodic recording
    are separated by real gaps, so running them together would place samples
    side by side that were seconds apart, and detection takes adjacent samples
    to be continuous. Those files become one trace per sweep instead.
    """
    abf = open_abf(path)
    if channel is None:
        channel = abf_current_channel(abf)
    if abf.sweepCount != 1:
        raise ValueError(
            f"{path} holds {abf.sweepCount} sweeps, which are not consecutive "
            "in time; it loads as one trace per sweep instead."
        )
    abf.setSweep(0, channel=channel)
    return np.asarray(abf.sweepY, dtype=float) * current_scale(abf.adcUnits[channel])


@dataclass(frozen=True)
class ABFFile:
    """A whole single-sweep recording, loaded the way a TDMS file is."""

    path: str
    channel: int
    increment: float
    scale: float

    def load(self, _name):
        return abf_data(self.path, self.channel)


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


def trace_sources(path, abf=None, channel=None):
    """The traces `path` contributes, by the name each should be known as.

    A recording of one sweep is one trace under its own file name, as a TDMS
    file would be, so it sits in the file list beside them and takes part in
    joining events between traces. A recording of several becomes one trace per
    sweep, since those are not continuous with one another.
    """
    if abf is None:
        abf = open_abf(path)
    if channel is None:
        channel = abf_current_channel(abf)
    if abf.sweepCount != 1:
        return sweep_sources(path, abf, channel)
    return {path: ABFFile(path, channel, abf_increment(abf),
                          current_scale(abf.adcUnits[channel]))}


def sweep_sources(path, abf, channel):
    scale = current_scale(abf.adcUnits[channel])
    increment = abf_increment(abf)
    width = len(str(abf.sweepCount))
    return {
        f"{path} [channel {channel + 1}, sweep {sweep + 1:0{width}d}]":
        ABFSweep(path, channel, sweep, increment, scale)
        for sweep in abf.sweepList
    }
