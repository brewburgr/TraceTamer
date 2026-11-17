import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
import tables as tb

from tracetamer import denoise


def test_filter_methods_fall_back_when_pywavelets_is_unavailable(monkeypatch):
    original_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        denoise.importlib.util,
        "find_spec",
        lambda name: None if name == "pywt" else original_find_spec(name),
    )

    assert denoise.available_filter_methods() == ["Bessel", "Butterworth"]


def test_stationary_wavelet_denoising_preserves_trace_shape():
    pytest.importorskip("pywt")
    rng = np.random.default_rng(4)
    trace = np.sin(np.linspace(0, 4 * np.pi, 131))
    trace += rng.normal(0, 0.05, trace.size)

    result = denoise.stationary_wavelet_denoise(trace, level=3)

    assert result.shape == trace.shape
    assert np.isfinite(result).all()


def test_stationary_wavelet_denoising_rejects_non_vector_input():
    pytest.importorskip("pywt")

    with pytest.raises(ValueError, match="requires a 1D trace"):
        denoise.stationary_wavelet_denoise(np.ones((2, 3)))


def test_write_2d_dataset_creates_and_replaces_compressed_array(tmp_path):
    path = tmp_path / "denoised.h5"
    writer = SimpleNamespace()
    initial = np.arange(12, dtype=np.float32).reshape(3, 4)
    replacement = np.arange(10, dtype=np.float32).reshape(2, 5)

    with tb.open_file(path, mode="w") as hdf_file:
        group = hdf_file.create_group("/", "denoised")
        denoise.DenoisingDialog._write_2d_dataset(
            writer, hdf_file, group, "length_filtered_traces", initial
        )
        denoise.DenoisingDialog._write_2d_dataset(
            writer, hdf_file, group, "length_filtered_traces", replacement
        )
        stored = group.length_filtered_traces
        assert stored.shape == replacement.shape
        np.testing.assert_array_equal(stored.read(), replacement)
        assert stored.filters.complevel == 5

