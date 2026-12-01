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

from scipy.signal import firwin, resample_poly
from scipy.ndimage import binary_closing
import nptdms as tdms
import numpy as np


def tdms_writer_closed(path: str) -> bool:
    """Briefly deny write sharing; False means an incompatible writer is open.

    This is an instantaneous Windows access check, not a completion guarantee.
    The acquisition must close completed files permanently.
    """
    import ctypes
    import sys
    from ctypes import wintypes

    if sys.platform != "win32":
        raise NotImplementedError("Live TDMS readiness checks require Windows.")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING: no writes and no creation.
    handle = create(str(path), 0x80000000, 0x1, None, 3, 0, None)
    if handle == ctypes.c_void_p(-1).value:
        error = ctypes.get_last_error()
        if error == 32:  # ERROR_SHARING_VIOLATION
            return False
        raise ctypes.WinError(error)
    if not close(handle):
        raise ctypes.WinError(ctypes.get_last_error())
    return True

def select_tdms_channel(tdms_file):
    """Use the same longest-channel selection for samples and timing metadata."""
    channels = [channel for group in tdms_file.groups() for channel in group.channels()]
    return max(channels, key=len)


def get_experiment_time_offset(file: str) -> float | None:
    """Seconds from experiment start to the selected channel's first sample.

    Read metadata only. Missing or invalid timing must not prevent detection.
    NI_ExpTimeStamp already describes the first sample of this waveform, so
    wf_start_offset must not be added to it again.
    """
    try:
        tdms_file = tdms.TdmsFile.read_metadata(file, raw_timestamps=True)
        return _channel_experiment_time_offset(select_tdms_channel(tdms_file))
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return None


def _channel_experiment_time_offset(channel) -> float | None:
    """Unscaled experiment offset from an already selected TDMS channel."""
    try:
        properties = channel.properties
        timestamps = [properties[key] for key in
                      ("NI_ExpTimeStamp", "NI_ExpStartTimeStamp")]
        waveform, experiment = [
            value.as_datetime64("ns") if hasattr(value, "as_datetime64")
            else np.datetime64(value, "ns") for value in timestamps
        ]
        if np.isnat(waveform) or np.isnat(experiment):
            return None
        return float((waveform - experiment) / np.timedelta64(1, "s"))
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return None


def get_data_and_timing(file: str) -> tuple[np.ndarray, float | None]:
    """Read samples and precise timing together, from the same longest channel."""
    tdms_file = tdms.TdmsFile.read(file, raw_timestamps=True)
    channel = select_tdms_channel(tdms_file)
    return channel[:], _channel_experiment_time_offset(channel)


def get_data(file: str) -> np.ndarray:
    """Load the channel with the most samples from a tdms file.

    Reads `file` and returns the data (as a numpy array) of whichever
    channel, across all groups, has the largest number of samples.
    """
    tdms_file = tdms.TdmsFile.read(file)
    largest_channel = select_tdms_channel(tdms_file)
    return largest_channel[:]

def decimate_no_transient(x: np.ndarray, q: int, numtaps: int | None = None, mode: str = 'reflect') -> np.ndarray:
    """
    Decimate x by factor q with an FIR anti-aliasing filter, applied via
    scipy's polyphase resample_poly (much faster than direct convolution
    since it never computes the 9-out-of-10 output samples that decimation
    discards), reflect-padding both ends first to suppress startup/end
    transients.
    Returns an array of length ceil(len(x) / q).
    """
    x = np.asarray(x)

    if numtaps is None:
        # Let resample_poly design its own (Kaiser-windowed) filter.
        window = ('kaiser', 5.0)
        pad = 30 * q
    else:
        # Design the anti-aliasing low-pass filter ourselves (cutoff at
        # Nyquist of the decimated signal, i.e. 1/q of the original Nyquist).
        window = firwin(numtaps, 1.0 / q)
        pad = q * (numtaps // q + 1)  # samples corrupted by the transient, rounded up to a multiple of q

    # Reflect-pad both ends so the filter window slides onto plausible
    # data instead of implicit zeros. `pad` must be a multiple of q so the
    # decimated grid lines up the same way it would without padding.
    xp = np.pad(x, pad, mode=mode)

    yp = resample_poly(xp, up=1, down=q, window=window)

    # Trim the padding back off so we recover the original-length region.
    trim = pad // q
    out_len = -(-len(x) // q)  # ceil(len(x) / q)
    return yp[trim:trim + out_len]

def fix_gaps(candidates: np.ndarray, maxgap: int = 101) -> np.ndarray:
    """Remove gaps in thresholded points to account for transient noise.

    `maxgap` must be odd so that the closing is centred on each sample; an even
    width would shift the result by half a sample.

    The mask is extended with copies of its own first and last value before the
    closing and cropped back afterwards. Left to itself scipy treats everything
    beyond the array as not-an-event, so the closing's erosion step eats
    `maxgap // 2` samples off any run that reaches the start or end of the
    trace, and deletes a run shorter than that outright -- exactly the events
    that carry on into the neighbouring file. Replicating the edge keeps such a
    run at its true extent, while a border that is already clear stays clear,
    which is what telling scipy the outside is an event would not give.
    """
    if maxgap % 2 == 0:
        raise ValueError(f"maxgap must be odd, got {maxgap}")
    candidates = np.asarray(candidates, dtype=bool)
    if not candidates.size:
        return candidates
    extended = np.pad(candidates, maxgap, mode="edge")
    return binary_closing(extended, structure=np.ones(maxgap))[maxgap:-maxgap]

def get_lims(mask: np.ndarray) -> list[tuple[int, int]]:
    """Get the start and end indices of each continuous region of True in mask."""
    mask = np.asarray(mask, dtype=bool)
    # pad with False on both ends so edges at boundaries are caught
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)      # index of first True in each region
    ends = np.flatnonzero(diff == -1) - 1   # index of last True in each region
    return np.stack([starts, ends], axis=1)
