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


def recording_start(abf):
    """Header recording time, used only to retain gaps between ABF files."""
    value = getattr(abf, "abfDateTime", None)
    try:
        return value.timestamp() if value.year > 1900 else None
    except (AttributeError, OSError, ValueError, OverflowError):
        return None


def sweep_start(abf, sweep):
    """Seconds from recording start, including gaps between episodic sweeps."""
    if sweep == 0:
        return 0.0
    try:
        sync = getattr(abf, "_synchArraySection", None)
        if sync is not None and len(set(sync.lLength)) > 1:
            offset = float(sync.lStart[sweep]) / abf.dataRate
        else:
            offset = sweep * float(abf.sweepIntervalSec)
        return offset if np.isfinite(offset) and offset >= 0 else None
    except (AttributeError, IndexError, TypeError, ValueError, ZeroDivisionError):
        return None


def apply_abf_timing(traces):
    """Feed ABF offsets into the same internal timestamp path as TDMS."""
    abf_traces = [trace for trace in traces if hasattr(trace, "abf_source")]
    starts = [trace.abf_source.recording_start for trace in abf_traces
              if trace.abf_source.recording_start is not None]
    origin = min(starts) if starts else None
    for trace in abf_traces:
        source = trace.abf_source
        trace.experiment_time_offset = (
            source.recording_start - origin + source.sweep_start
            if origin is not None and source.recording_start is not None
            and source.sweep_start is not None else None
        )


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
    recording_start: float | None = None
    sweep_start: float | None = 0.0

    def load(self, _name):
        return abf_data(self.path, self.channel)


@dataclass(frozen=True)
class ABFSweep:
    path: str
    channel: int
    sweep: int
    increment: float
    scale: float
    recording_start: float | None = None
    sweep_start: float | None = None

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
                          current_scale(abf.adcUnits[channel]), recording_start(abf))}


def sweep_sources(path, abf, channel):
    scale = current_scale(abf.adcUnits[channel])
    increment = abf_increment(abf)
    width = len(str(abf.sweepCount))
    return {
        f"{path} [channel {channel + 1}, sweep {sweep + 1:0{width}d}]":
        ABFSweep(path, channel, sweep, increment, scale,
                 recording_start(abf), sweep_start(abf, sweep))
        for sweep in abf.sweepList
    }
