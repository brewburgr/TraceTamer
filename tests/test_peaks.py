import numpy as np
import pandas as pd

import peaks


def synthetic_trace():
    rng = np.random.default_rng(3)
    x = np.arange(500, dtype=float)
    y = -0.2 + 0.0001 * x + rng.normal(0, 0.002, len(x))
    y -= 0.08 * np.exp(-0.5 * ((x - 180) / 10) ** 2)
    y -= 0.05 * np.exp(-0.5 * ((x - 330) / 14) ** 2)
    return np.r_[np.nan, np.nan, y, np.nan]


def test_bigaussian_fits_sloped_nan_padded_trace():
    peak_df, fit_df, overlay = peaks.fit_bigaussian_trace(
        synthetic_trace(),
        trace_id=12,
        dataset="Raw traces",
        n_peaks=2,
        prominence_scale=3,
        core_mode="Full trace",
    )
    assert peak_df["peak_position"].between(150, 360).all()
    assert peak_df["fit_status"].eq("success").all()
    assert peak_df["edit_status"].eq("bigaussian").all()
    assert "fit_shape" not in peak_df.columns
    assert "plot_slope" not in fit_df.columns
    assert np.isfinite(overlay["baseline"]).all()


def test_baseline_result_is_returned_without_peaks():
    peak_df, fit_df, _ = peaks.fit_bigaussian_trace(
        np.linspace(0, 0.01, 100),
        trace_id=2,
        dataset="Raw traces",
        prominence=1,
        core_mode="Full trace",
    )
    assert peak_df.empty
    assert len(fit_df) == 1


def test_bigaussian_rows_use_derived_bounds_instead_of_stored_indices():
    peak_df, fit_df, _ = peaks.fit_bigaussian_trace(
        synthetic_trace(), 1, "Raw traces", n_peaks=2,
        prominence_scale=3, core_mode="Full trace", window_scale=2,
    )
    assert peak_df[["left_index", "right_index"]].isna().all().all()
    for _, peak in peak_df.iterrows():
        left, right = peaks.bigaussian_display_bounds(peak, fit_df.iloc[0])
        assert left < peak["fit_center"] < right


def test_event_boundary_mode_applies_start_and_end_insets():
    _, fit_df, _ = peaks.fit_bigaussian_trace(
        synthetic_trace(), 1, "Raw traces", prominence=1,
        core_mode="Event start/stop", event_start=50, event_end=450,
        start_inset=10, end_inset=20,
    )
    assert fit_df.iloc[0]["core_start"] == 60
    assert fit_df.iloc[0]["core_end"] == 430


def test_gaussian_fallback_has_valid_widths(monkeypatch):
    original_curve_fit = peaks.curve_fit
    calls = 0

    def fail_first(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("force bi-Gaussian failure")
        return original_curve_fit(*args, **kwargs)

    monkeypatch.setattr(peaks, "curve_fit", fail_first)
    x = np.arange(200, dtype=float)
    y = -0.2 - 0.08 * np.exp(-0.5 * ((x - 100) / 8) ** 2)
    peak_df, _, overlay = peaks.fit_bigaussian_trace(
        y,
        trace_id=1,
        dataset="Raw traces",
        n_peaks=1,
        prominence=0.01,
        core_mode="Full trace",
    )
    assert peak_df.iloc[0]["edit_status"] == "gaussian(fallback)"
    assert np.isfinite(overlay["reconstructed"]).all()


def test_amplitude_can_be_anchored_to_observed_depth():
    x = np.arange(200, dtype=float)
    y = -0.2 - 0.08 * np.exp(-0.5 * ((x - 100) / 8) ** 2)
    peak_df, fit_df, _ = peaks.fit_bigaussian_trace(
        y, 1, "Raw traces", n_peaks=1, prominence=0.01,
        core_mode="Full trace", anchor_amplitude=True,
    )
    position = int(peak_df.iloc[0]["peak_position"])
    fitted_baseline = (
        fit_df.iloc[0]["baseline_slope"] * position
        + fit_df.iloc[0]["baseline_intercept"]
    )
    assert np.isclose(
        peak_df.iloc[0]["fit_amplitude"],
        abs(y[position] - fitted_baseline),
    )


def test_full_integral_is_analytic_and_not_boundary_truncated():
    x = np.arange(300, dtype=float)
    y = -0.2 - 0.08 * np.exp(-0.5 * ((x - 150) / 12) ** 2)
    peak_df, fit_df, overlay = peaks.fit_bigaussian_trace(
        y, 1, "Raw traces", n_peaks=1, prominence=0.01,
        core_mode="Full trace",
    )
    peak = peak_df.iloc[0]
    expected = peaks.bigaussian_full_integral(
        peak["fit_amplitude"], peak["fit_sigma_left"], peak["fit_sigma_right"]
    )
    assert np.isclose(peak["integral (fC)"], expected)
    assert np.isfinite(overlay["reconstructed"]).all()


def test_global_flags_are_not_dataframe_columns():
    x = np.arange(200, dtype=float)
    y = -0.2 - 0.08 * np.exp(-0.5 * ((x - 100) / 8) ** 2)
    peak_df, fit_df, _ = peaks.fit_bigaussian_trace(
        y, 1, "Raw traces", n_peaks=1, prominence=0.01,
        core_mode="Full trace", anchor_amplitude=True,
    )
    peak_hdf = peaks.prepare_peak_df_for_hdf(peak_df)
    fit_hdf = peaks.prepare_peak_fit_df_for_hdf(fit_df)
    assert "plot_slope" not in peak_hdf
    assert "plot_slope" not in fit_hdf
    assert "anchor_amplitude" not in fit_hdf


def test_peak_analysis_flags_round_trip_as_table_attributes(tmp_path):
    path = tmp_path / "attributes.h5"
    frame = pd.DataFrame(
        {"trace_id": [1.0], "peak_id": [0.0], "edit_status": ["test"]}
    )
    with pd.HDFStore(path, "w") as store:
        store.put("/peak_data/demo", frame, format="table", data_columns=True)
        attrs = store.get_storer("/peak_data/demo").attrs
        attrs.plot_slope = True
        attrs.anchor_amplitude = False
        attrs.fit_parameters = {"window_scale": 3.5, "polarity": "up"}
    with pd.HDFStore(path, "r") as store:
        attributes = peaks.load_peak_attributes(store, "demo", store["/peak_data/demo"])
    assert attributes["plot_slope"] is True
    assert attributes["anchor_amplitude"] is False
    assert attributes["fit_parameters"]["window_scale"] == 3.5
    assert attributes["fit_parameters"]["polarity"] == "up"
    assert attributes["fit_parameters"]["rel_height"] == 0.5


def test_explicit_peak_positions_refit_requested_components():
    y = synthetic_trace()
    peak_df, fit_df, overlay = peaks.fit_bigaussian_trace(
        y,
        12,
        "Raw traces",
        peak_positions=[182, 332],
        prominence_scale=3,
        core_mode="Full trace",
    )
    assert len(peak_df) == 2
    assert peak_df["peak_position"].between(175, 340).all()
    assert peak_df["fit_status"].eq("success").all()
    assert len(overlay["x"]) == len(overlay["reconstructed"])


def test_fixed_baseline_and_core_are_preserved_for_full_override():
    x = np.arange(220, dtype=float)
    slope, intercept = 0.0002, -0.25
    y = slope * x + intercept - 0.08 * np.exp(-0.5 * ((x - 110) / 9) ** 2)
    peak_df, fit_df, _ = peaks.fit_bigaussian_trace(
        y,
        1,
        "Raw traces",
        peak_positions=[110],
        core_bounds=(20, 200),
        baseline_override=(slope, intercept),
        prominence_scale=3,
    )
    fit = fit_df.iloc[0]
    assert len(peak_df) == 1
    assert fit["core_start"] == 20
    assert fit["core_end"] == 200
    assert np.isclose(fit["baseline_slope"], slope)
    assert np.isclose(fit["baseline_intercept"], intercept)


def test_manual_bigaussian_statuses_remain_fitted_rows():
    frame = pd.DataFrame(
        {
            "edit_status": [
                "bigaussian",
                "bigaussian_width_override",
                "bigaussian_width&segmentlength_override",
                "bigaussian_full_override",
                "scipy.find_peaks",
            ]
        }
    )
    assert peaks.bigaussian_status_mask(frame).tolist() == [
        True, True, True, True, False
    ]


def test_checked_in_legacy_peak_table_normalizes_to_current_schema(testdata_dir):
    path = testdata_dir / "Analysis_26Mar25.h5"
    with pd.HDFStore(path, mode="r") as store:
        legacy = store["/peak_data/peak_df_1"]

    normalized = peaks.normalize_peak_df(legacy)

    assert "modified_tab4" not in normalized.columns
    assert normalized.loc[0, "edit_status"] == "Dummy"
    assert list(normalized.columns[: len(peaks.PEAK_COLUMNS)]) == peaks.PEAK_COLUMNS
