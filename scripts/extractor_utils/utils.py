from scipy.signal import firwin, lfilter
import nptdms as tdms
import numpy as np

def get_data(file: str) -> np.ndarray:
    """Load the channel with the most samples from a tdms file.

    Reads `file` and returns the data (as a numpy array) of whichever
    channel, across all groups, has the largest number of samples.
    """
    tdms_file = tdms.TdmsFile.read(file)
    channels = [channel for group in tdms_file.groups() for channel in group.channels()]
    largest_channel = max(channels, key=len)
    return largest_channel[:]

def decimate_no_transient(x: np.ndarray, q: int, numtaps: int | None = None, mode: str = 'constant') -> np.ndarray:
    """
    Decimate x by factor q with an FIR anti-aliasing filter,
    using reflect-padding to suppress startup/end transients.
    Returns an array of length ceil(len(x) / q).
    """
    x = np.asarray(x)
    if numtaps is None:
        numtaps = 30 * q + 1          # matches scipy's ftype='fir' length

    # Design the anti-aliasing low-pass filter (cutoff at Nyquist of the
    # decimated signal, i.e. 1/q of the original Nyquist).
    h = firwin(numtaps, 1.0 / q)

    pad = numtaps - 1                 # samples corrupted by the transient

    # Reflect-pad both ends so the filter window slides onto plausible
    # data instead of implicit zeros.
    xp = np.pad(x, pad, mode=mode)

    # Filter, then remove the filter's group delay by shifting.
    yp = lfilter(h, 1.0, xp)
    delay = (numtaps - 1) // 2
    yp = yp[delay:]                   # compensate group delay

    # Trim the padding back off so we recover the original-length region.
    y = yp[pad:pad + len(x)]

    # Downsample.
    return y[::q]