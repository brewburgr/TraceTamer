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

from .utils import decimate_no_transient, get_data_and_timing
import numpy as np
from collections import OrderedDict
from math import ceil
from typing import Any, Callable, Iterator
from scipy.ndimage import gaussian_filter
from .events import Event
# Import-safe: reading this module never imports the optional pyabf.
from .abf_reader import trace_sources, apply_abf_timing

class TraceIterator:
    def __init__(self, trace: np.ndarray, start_sample: int = 0, end_sample: int | None = None) -> None:
        self.trace = trace
        self.current_sample_idx = start_sample
        self.end_sample = end_sample

    def __iter__(self) -> "TraceIterator":
        return self


    def __next__(self) -> tuple[int, Any]:
        if self.current_sample_idx is None:
            self.current_sample_idx = 0
        if self.end_sample is not None:
            if self.current_sample_idx >= self.end_sample:
                raise StopIteration
        if self.end_sample is None:
            if self.current_sample_idx >= len(self.trace):
                raise StopIteration
        sample = self.trace[self.current_sample_idx]
        self.current_sample_idx += 1
        return self.current_sample_idx-1, sample

class Trace:
    def __init__(
        self,
        data: np.ndarray | None,
        name: str,
        loader: Callable[[str], np.ndarray] | None = None,
        experiment_time_offset: float | None = None,
        data_and_timing_loader: Callable[[str], tuple[np.ndarray, float | None]] | None = None,
    ) -> None:
        """A single trace, optionally loaded on demand.

        Pass `data` to hold the samples immediately, or pass `data=None` with a
        `loader` that maps `name` to the samples; the trace then reads the file
        the first time its data is touched and can be released again with
        `unload()`.
        A `data_and_timing_loader` also supplies the unscaled experiment offset
        in the same read; ordinary array-returning loaders remain supported.
        """
        self._data = data
        self._loader = data_and_timing_loader or loader
        self._loads_timing = data_and_timing_loader is not None
        self.prefactor = 1
        self.downsampled = None
        self.downsample_factor = None
        self.baseline_removed = None
        self.baseline = None
        self.denoised = None
        self.denoised_ds = None
        self._denoising_key = None
        self._denoised_factor = None
        self.current_sample_idx: int | None = None
        self.name = name
        self.manual_include = True
        self.read_block_reason: str | None = None
        self._smoothed_cache: dict[float, np.ndarray] = {}
        self.time_increment = None
        # Session metadata survives unloading the full recording.
        self.experiment_time_offset = experiment_time_offset

    @property
    def data(self) -> np.ndarray:
        """The trace samples, read through the loader on first access."""
        self.ensure_readable()
        if self._data is None:
            if self._loader is None:
                raise ValueError(f"Trace {self.name} has no data and no loader.")
            loaded = self._loader(self.name)
            if self._loads_timing:
                self._data, self.experiment_time_offset = loaded
            else:
                self._data = loaded
            if self.prefactor != 1:
                self._data = self._data * float(self.prefactor)
        return self._data

    def ensure_readable(self) -> None:
        """Enforce the live-folder safety gate even for indirect/cached reads."""
        if self.read_block_reason is not None:
            raise PermissionError(f"{self.name}: {self.read_block_reason}")

    @property
    def include(self) -> bool:
        return self.manual_include and self.read_block_reason is None

    @include.setter
    def include(self, value: bool) -> None:
        self.manual_include = bool(value)

    @data.setter
    def data(self, value: np.ndarray | None) -> None:
        self._data = value

    @property
    def is_loaded(self) -> bool:
        """Whether the samples are currently held in memory."""
        return self._data is not None

    @property
    def is_reloadable(self) -> bool:
        """Whether released samples can be read back from file."""
        return self._loader is not None

    def set_prefactor(self, prefactor: int) -> None:
        """Change recording polarity, invalidating every derived signal."""
        if prefactor == self.prefactor:
            return
        if self._data is not None:
            self._data = self._data * (prefactor / self.prefactor)
        self.prefactor = prefactor
        self._smoothed_cache.clear()
        self.downsampled = None
        self.downsample_factor = None
        self._denoising_key = None
        self.denoise(None)

    def unload(self) -> None:
        """Release the samples and everything derived from them.

        Does nothing for a trace without a loader, since its data could not be
        recovered. Use this to keep memory bounded when stepping through many
        files.
        """
        if not self.is_reloadable:
            return
        self._data = None
        self._smoothed_cache = {}
        self.downsampled = None
        self.downsample_factor = None
        self.baseline = None
        self.baseline_removed = None

        self.denoised = None
        self.denoised_ds = None
        self._denoising_key = None
        self._denoised_factor = None

    def denoise(self, denoiser, *, filter_after_downsampling=False, slice_points=False) -> None:
        """Cache the chosen denoising path without modifying the original samples."""
        key = (denoiser, self.time_increment, filter_after_downsampling, slice_points)
        if key == self._denoising_key:
            return
        samples = (denoiser(self.data, self.time_increment)
                   if denoiser is not None and not filter_after_downsampling else None)
        self.denoised = samples
        self.denoised_ds = None
        self._denoised_factor = None
        self._denoising_key = key
        self.baseline = None
        self.baseline_removed = None

    def get_denoised_raw(self) -> np.ndarray:
        """Full-resolution previews and edge refinement use the raw sample rate."""
        if self._denoising_key is None or self._denoising_key[0] is None:
            raise ValueError("Trace has not been denoised.")
        if self.denoised is None:
            self.denoised = self._denoising_key[0](self.data, self.time_increment)
        return self.denoised

    def get_denoised_downsampled(self, factor: int) -> np.ndarray:
        if self._denoising_key is None or self._denoising_key[0] is None:
            raise ValueError("Trace has not been denoised.")
        if self._denoised_factor != factor:
            denoiser, increment, filter_after, slice_points = self._denoising_key
            samples = self.data if filter_after else self.denoised
            samples = (self.downsampled if filter_after and factor == self.downsample_factor
                       else samples[::factor] if slice_points else decimate_no_transient(samples, factor))
            self.denoised_ds = denoiser(samples, increment * factor) if filter_after else samples
            self._denoised_factor = factor
        return self.denoised_ds

    def get_detection_data(self, downsampled: bool = False) -> np.ndarray:
        """Denoised samples when enabled, otherwise the original representation."""
        if self._denoising_key is not None and self._denoising_key[0] is not None:
            return (self.get_denoised_downsampled(self.downsample_factor)
                    if downsampled else self.get_denoised_raw())
        return self.downsampled if downsampled else self.data

    def denoise_event(self, event: Event) -> None:
        """Copy the event window from the denoised full trace, on its original grid."""
        factor = event.downsample_factor
        key = (self._denoising_key, factor)
        if event.denoising_key == key:
            return
        ds_start = event.file_idx_start - event.lead_padding_ds
        raw_start = ds_start * factor
        event.denoised = self.get_denoised_raw()[raw_start:raw_start + len(event.raw)].copy()
        ds = self.get_denoised_downsampled(factor)
        event.denoised_ds = ds[ds_start:ds_start + len(event.ds)].copy()
        event.denoising_key = key

    def set_time_increment(self, time_increment: float) -> "Trace":
        if self.time_increment != time_increment:
            self.denoised = None
            self.denoised_ds = None
            self._denoising_key = None
            self._denoised_factor = None
            self.baseline = None
            self.baseline_removed = None
        self.time_increment = time_increment
        return self

    def get_time_increment(self) -> float:
        return self.time_increment

    def get_timebase(self, downsampled: bool = False) -> np.ndarray:
        if downsampled:
            return np.arange(len(self.downsampled)) * self.downsample_factor * self.time_increment
        else:
            return np.arange(len(self.data)) * self.time_increment
    
    def set_sample(self, sample_idx: int) -> "Trace":
        self.current_sample_idx = sample_idx
        return self

    def get_data(self) -> np.ndarray:
        return self.data

    def get_current_sample(self) -> int | None:
        return self.current_sample_idx

    def get_name(self) -> str:
        return self.name

    def get_smoothed(self, sigma: float) -> np.ndarray:
        """Gaussian-smoothed copy of `data`, computed once per sigma and cached
        for the lifetime of this trace."""
        if sigma not in self._smoothed_cache:
            self._smoothed_cache[sigma] = gaussian_filter(self.data, sigma=sigma)
        return self._smoothed_cache[sigma]

    def iter_range(self, sample_idx_start: int, sample_idx_end: int | None = None) -> TraceIterator:
        return TraceIterator(self.data, sample_idx_start, sample_idx_end)

    def remove_baseline(self) -> np.ndarray:
        """Remove the baseline from the downsampled detection signal."""
        if self.baseline is None:
            raise ValueError("Baseline has not been set.")
        if self.downsampled is None:
            raise ValueError("Trace has not been downsampled.")
        self.baseline_removed = self.get_detection_data(downsampled=True) - self.baseline
        return self.baseline_removed

    def set_baseline(self, baseline: np.ndarray) -> None:
        self.baseline = baseline

    def get_baseline_removed_data(self) -> np.ndarray:
        if self.baseline_removed is None:
            self.remove_baseline()
        return self.baseline_removed

    def get_downsampled(self) -> np.ndarray:
        return self.downsampled
    
    def downsample(self, factor: int, *, slice_points=False, **kwargs) -> np.ndarray:
        if self.time_increment is None:
            raise ValueError("Time increment has not been set.")
        self.downsampled = (self.data[::factor] if slice_points
                            else decimate_no_transient(self.data, factor, **kwargs))
        self.downsample_factor = factor
        return self.downsampled

    def threshold_points(self, threshold: float) -> np.ndarray:
        """Boolean mask (same length as `baseline_removed`) of points below `threshold`."""
        if self.baseline_removed is None:
            raise ValueError("Baseline has not been removed.")
        return self.baseline_removed < threshold

    def extract_event(self, name: str, sample_idx_start: int, sample_idx_end: int, padding: int,
                      raw_bounds: tuple[int, int] | None = None) -> Event:
        """`sample_idx_start`/`sample_idx_end` are downsampled-space indices, while
        `padding` is a number of raw samples; the raw-data window is scaled up by
        `downsample_factor` so it covers the same physical time range.
        Optional `raw_bounds` retains exact raw limits within that aligned window.

        The window has to start and end on a downsampled sample so that
        downsampled sample k stays at raw sample k * downsample_factor, which is
        what lets the event be baseline corrected at raw resolution later. The
        padding is therefore rounded up to a whole number of downsampled samples.

        The event's arrays are copies rather than views: a slice would keep the
        whole multi-million sample trace alive, so `Trace.unload()` could never
        release anything once events had been extracted.
        """
        if self.downsampled is not None:
            ds_padding = ceil(padding / self.downsample_factor)
        else:
            ds_padding = padding  # no downsampling, so already in raw samples
        ds_start = max(0, sample_idx_start-ds_padding)
        # get_lims gives inclusive bounds, so +1 to keep the event's last sample.
        ds_end = sample_idx_end+1+ds_padding
        if self.downsampled is not None:
            ds_end = min(len(self.downsampled), ds_end)
        ds_locs = slice(ds_start, ds_end)
        if self.downsampled is not None:
            raw_locs = slice(max(0, ds_start*self.downsample_factor), min(len(self.data), ds_end*self.downsample_factor))
            ds = self.get_downsampled()[ds_locs].copy()
            ds_time = self.time_increment * self.downsample_factor
        else:
            raw_locs = ds_locs
            ds = None
            ds_time = None
        raw_data = self.get_data()[raw_locs].copy()
        if self.baseline_removed is not None:
            bsln_removed = self.get_baseline_removed_data()[ds_locs].copy()
        else:
            bsln_removed = None
        # How much padding precedes the event in each representation, which is
        # what the event needs to offset correct itself. Clamping at the start of
        # the trace can leave less than was asked for.
        lead_padding_ds = sample_idx_start - ds_start
        if self.downsampled is not None:
            lead_padding_raw = lead_padding_ds * self.downsample_factor
        else:
            lead_padding_raw = lead_padding_ds
        if raw_bounds is not None:
            lead_padding_raw = raw_bounds[0] - raw_locs.start
        event = Event(name,
                     self.name,
                     (sample_idx_start, sample_idx_end),
                     raw_data,
                     ds,
                     bsln_removed,
                     self.time_increment,
                     ds_time,
                     lead_padding_raw,
                     lead_padding_ds,
                     raw_coords=raw_bounds)
        if self._denoising_key is not None and self._denoising_key[0] is not None:
            self.denoise_event(event)
        return event

        
    def __getitem__(self, sample_idx: int | slice) -> Any:
        return self.data[sample_idx]

class TracesManager:
    # Neighbouring edges held for reuse while browsing back and forth. Bounded
    # because a wide baseline kernel makes each entry large, and a long run
    # would otherwise accumulate one per file.
    CONTEXT_CACHE_ENTRIES = 16

    def __init__(self) -> None:
        self.traces: list[Trace] = []
        self.current_file_idx: int | None = None
        self._context_cache: OrderedDict[tuple[str, str, int], np.ndarray] = OrderedDict()

    def index_of(self, trace: Trace) -> int | None:
        """Where `trace` sits in the file order, or None if it is not ours."""
        for index, candidate in enumerate(self.traces):
            if candidate is trace:
                return index
        return None

    def clear_context_cache(self) -> None:
        """Drop the cached neighbour edges, after the file set changes."""
        self._context_cache.clear()

    def context_for(self, index: int, samples: int) -> tuple[np.ndarray, np.ndarray]:
        """Raw samples either side of the trace at `index`, from its neighbours.

        Returns `(before, after)`. Either is empty where there is nothing to
        take: the ends of the file set, or a neighbour excluded from the
        analysis -- its samples are no more trustworthy for a baseline than for
        detection, and the file beyond it is not physically adjacent, so the
        search does not reach past it. The caller pads such an edge itself.
        """
        if samples <= 0:
            return np.empty(0), np.empty(0)
        return (self._gather(index - 1, -1, samples),
                self._gather(index + 1, +1, samples))

    def cache_edges(self, index: int, samples: int) -> None:
        """Keep a trace's own head and tail while its samples are already to hand.

        Called for the trace being processed, so that when its neighbour comes
        to be processed the edge it needs is held already and the file is not
        read a second time for the sake of a few thousand samples.
        """
        if samples <= 0 or not 0 <= index < len(self.traces):
            return
        for side in ("head", "tail"):
            self._edge_samples(index, side, samples)

    def _gather(self, index: int, step: int, samples: int) -> np.ndarray:
        """Collect `samples` walking outwards from `index` in direction `step`.

        More than one file deep where a neighbour is shorter than the context
        asked for, which is ordinary with many small files. Stops at the end of
        the set, or at an excluded file, beyond which nothing is adjacent to
        the trace being prepared.
        """
        side = "tail" if step < 0 else "head"
        pieces = []
        needed = samples
        while needed > 0 and 0 <= index < len(self.traces) and self.traces[index].include:
            piece = self._edge_samples(index, side, needed)
            if not piece.size:
                break
            pieces.append(piece)
            needed -= piece.size
            index += step
        if not pieces:
            return np.empty(0)
        if step < 0:
            pieces.reverse()
        return np.concatenate(pieces)

    def _edge_samples(self, index: int, side: str, samples: int) -> np.ndarray:
        """`samples` raw values from one end of the trace at `index`.

        A trace that was not already in memory is released again afterwards, so
        that reading a neighbour for context cannot quietly undo `unload()` and
        leave the whole file set resident.
        """
        trace = self.traces[index]
        trace.ensure_readable()
        key = (trace.get_name(), side, samples)
        cached = self._context_cache.get(key)
        if cached is not None:
            self._context_cache.move_to_end(key)
            return cached
        was_loaded = trace.is_loaded
        data = trace.data
        edge = (data[-samples:] if side == "tail" else data[:samples]).copy()
        if not was_loaded:
            trace.unload()
        self._context_cache[key] = edge
        while len(self._context_cache) > self.CONTEXT_CACHE_ENTRIES:
            self._context_cache.popitem(last=False)
        return edge

    def switch_trace(self, file_idx: int) -> Trace:
        """Switch to the trace at the given file index and return it."""
        if file_idx < 0:
            raise IndexError("File index must be non-negative.")
        if file_idx >= len(self.traces):
            raise IndexError("File index out of range.")
        self.current_file_idx = file_idx
        return self.get_current_trace()

    def get_current_trace(self) -> Trace:
        return self.traces[self.current_file_idx]

    def add_trace(self, trace: Trace) -> None:
        self.traces.append(trace)
        # Which trace neighbours which has just changed.
        self._context_cache.clear()
        
    def next_file(self) -> None:
        if self.current_file_idx is None:
            self.switch_trace(0)
        else:
            try:
                self.switch_trace(self.current_file_idx + 1)
            except IndexError:
                raise EndOfFiles("Last file")

    def prev_file(self) -> None:
        try:
            self.switch_trace(self.current_file_idx - 1)
        except IndexError:
            raise FirstFile("First file")

    def __getitem__(self, sample_idx: int) -> Trace:
        """Get the trace at the given sample index without switching the current trace index."""
        return self.traces[sample_idx]

    def __iter__(self) -> Iterator[Trace]:
        return iter(self.traces)

class EndOfFiles(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)

class FirstFile(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)

def traces_manager_from_filelist(
    files: list[str], lazy: bool = False, progress_callback: Callable[[], None] | None = None
) -> TracesManager:
    """Build a TracesManager over `files`.

    With `lazy=True` TDMS files are registered without opening them. Each trace
    reads its samples and timing together the first time it is used, and can
    release the samples again with `Trace.unload()`.

    An `.abf` path is read through the ABF reader instead of the TDMS one and
    carries its own sample interval, since an ABF records it and a TDMS does
    not. A recording of several sweeps contributes one trace per sweep, those
    not being continuous with one another.
    """
    manager = TracesManager()
    for file in files:
        for trace in _traces_for(file, lazy):
            manager.add_trace(trace)
        if progress_callback is not None:
            progress_callback()
    apply_abf_timing(manager.traces)
    return manager


def _traces_for(file: str, lazy: bool) -> list[Trace]:
    """The traces one file contributes, whichever format it is in."""
    if str(file).lower().endswith(".abf"):
        traces = []
        for name, source in trace_sources(file).items():
            data = None if lazy else source.load(name)
            loader = source.load if lazy else None
            trace = Trace(data, name, loader=loader).set_time_increment(source.increment)
            trace.abf_source = source
            traces.append(trace)
        return traces
    if lazy:
        return [Trace(None, file, data_and_timing_loader=get_data_and_timing)]
    data, offset = get_data_and_timing(file)
    return [Trace(data, file, experiment_time_offset=offset)]

def walk_edge_to_threshold(data: np.ndarray, seed: int, direction: int,
                           threshold: float = -0.005,
                           baseline: float | np.ndarray = 0.,
                           baseline_factor: int = 1) -> int:
    """Walk outwards to the first sample at or above baseline + threshold.

    A downsampled baseline is interpolated only at the samples visited, avoiding
    a second full-size trace allocation. Returns an inclusive sample index.
    """
    if not len(data) or direction not in (-1, 1) or not np.isfinite(threshold):
        raise ValueError("A nonempty trace, finite threshold and direction +/-1 are required.")
    pos = int(np.clip(seed, 0, len(data) - 1))
    while True:
        if np.ndim(baseline):
            location = pos / baseline_factor
            left = min(int(location), len(baseline) - 1)
            right = min(left + 1, len(baseline) - 1)
            level = baseline[left] + (baseline[right] - baseline[left]) * (location - left)
        else:
            level = baseline
        if data[pos] >= level + threshold:
            return pos
        following = pos + direction
        if following < 0 or following >= len(data):
            return pos
        pos = following


def robust_noise_sigma(data: np.ndarray) -> tuple[float, float]:
    """Level and noise spread of `data`, as a median and a scaled MAD.

    The median absolute deviation is used because events occupy a small fraction
    of a trace but dominate its standard deviation: on a typical trace the plain
    standard deviation comes out more than a hundred times the actual noise.
    """
    level = float(np.median(data))
    spread = 1.4826 * float(np.median(np.abs(data - level)))
    return level, spread


def refine_edge_to_baseline(
    data: np.ndarray,
    seed: int,
    direction: int,
    baseline_window: int,
    tolerance: int = 5,
    n_sigma: float = 3.0,
    maxsteps: int | None = None,
    *,
    baseline: float | np.ndarray | None = None,
    baseline_factor: int = 1,
) -> int:
    """Walk an event limit outwards until the signal settles back to baseline.

    `seed` is a detected limit and `direction` the way out of the event (-1 from
    the start, +1 from the end). When supplied, `baseline` is the existing
    detection baseline, interpolated from its sample spacing `baseline_factor`.
    Noise is a scaled median absolute deviation of the residuals in the
    `baseline_window` samples immediately outside the seed. The walk stops once
    `tolerance` consecutive samples fall within `n_sigma` spreads of the
    baseline at those samples. No full-resolution baseline array is allocated.

    Without a supplied baseline, retain local-median estimation for standalone
    event preprocessing, where a full-recording detection baseline is unavailable.

    Returns the first sample at which the signal has settled, so the event
    limit encloses the whole of its edge. The result can be used exactly like the
    seed it replaces. Thresholding catches an event partway down its edge, so
    refinement only ever moves a limit outwards.
    """
    low, high = 0, len(data) - 1
    seed = int(seed)  # get_lims yields numpy ints

    # Padding supplies the noise estimate, independently of the reference level.
    if direction < 0:
        region_start, region_stop = max(low, seed - baseline_window), seed
    else:
        region_start, region_stop = seed + 1, min(high, seed + baseline_window) + 1
    region = data[region_start:region_stop]
    if region.size == 0:
        return seed  # clamped against the end of the trace, nothing to measure

    reference = None if baseline is None else np.asarray(baseline)
    if reference is not None and (reference.ndim > 1 or reference.size == 0 or baseline_factor < 1):
        raise ValueError("The baseline must be a scalar or nonempty array with positive sample spacing.")
    if reference is None:
        level, spread = robust_noise_sigma(region)
    else:
        if reference.ndim:
            locations = np.minimum(np.arange(region_start, region_stop) / baseline_factor,
                                   len(reference) - 1)
            left = locations.astype(int)
            right = np.minimum(left + 1, len(reference) - 1)
            region_baseline = reference[left] + (reference[right] - reference[left]) * (locations - left)
        else:
            region_baseline = float(reference)
        _, spread = robust_noise_sigma(region - region_baseline)

    def reference_at(position):
        if reference is None:
            return level
        if not reference.ndim:
            return float(reference)
        location = min(position / baseline_factor, len(reference) - 1)
        left = int(location)
        right = min(left + 1, len(reference) - 1)
        return reference[left] + (reference[right] - reference[left]) * (location - left)

    if spread <= 0:
        # Noiseless or heavily quantised padding: fall back to a small fraction
        # of the event's depth at the seed so the band is not zero-width.
        spread = abs(float(data[seed]) - reference_at(seed)) * 0.05
    band = n_sigma * spread

    settled = 0
    step = 0
    while True:
        step += 1
        pos = seed + direction * step
        if pos < low or pos > high:
            return max(low, min(high, pos - direction))  # ran out of trace
        if maxsteps is not None and step > maxsteps:
            return max(low, min(high, seed + direction * maxsteps))

        if abs(float(data[pos]) - reference_at(pos)) <= band:
            settled += 1
            if settled >= tolerance:
                # The run's first sample is where the signal reached baseline;
                # the limit sits there so the edge is enclosed rather than cut
                # one sample short.
                first_settled = pos - direction * (tolerance - 1)
                return max(low, min(high, first_settled))
        else:
            settled = 0
