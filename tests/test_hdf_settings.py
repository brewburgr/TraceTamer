"""Readable HDF settings stay bounded and continue to load legacy dictionaries."""
import json

import h5py
import numpy as np
import tables as tb

from tracetamer.hdf_saving import decode_settings, encode_settings


def test_settings_are_plain_json_in_external_hdf_reader(app, tmp_path):
    view = app.plot1
    view.detection_parameters = {
        "threshold": np.float64(-0.1), "noise limit": float("inf"),
        "filters": {"duration": {"min": 10., "max": 100.}},
    }
    path = tmp_path / "settings.h5"
    view.write_program_attributes_to_hdf(str(path))
    with h5py.File(path) as hdf:
        raw = hdf["program_attributes"].attrs["detection_parameters"]
        assert json.loads(raw)["noise limit"] == "Infinity"
        assert json.loads(raw)["filters"]["duration"]["max"] == 100.
    with tb.open_file(path) as hdf:
        assert decode_settings(hdf.root.program_attributes._v_attrs.detection_parameters) == view.detection_parameters
    assert decode_settings(encode_settings({"threshold": -0.1})) == {"threshold": -0.1}


def test_per_source_settings_do_not_grow_the_hdf_attribute(app, tmp_path):
    view = app.plot1
    view.detection_parameters = {"sources": {
        f"recording_{index}.tdms": {"threshold": -0.1, "decimate factor": 10}
        for index in range(10000)
    }}
    path = tmp_path / "bounded_settings.h5"
    view.write_program_attributes_to_hdf(str(path))
    with tb.open_file(path) as hdf:
        text = hdf.root.program_attributes._v_attrs.detection_parameters
        assert len(text) < 100
        assert json.loads(text) == {"threshold": -0.1, "decimate factor": 10}


def test_legacy_pickled_grouped_settings_load_without_rewriting(app, tmp_path, monkeypatch):
    path = tmp_path / "legacy.h5"
    with tb.open_file(path, "w") as hdf:
        attrs = hdf.create_group("/", "program_attributes")._v_attrs
        attrs.threshold_parameters = {"threshold": 650, "processing_method": "Simple threshold"}
        attrs.detection_parameters = {"threshold": -0.2, "noise limit": float("inf")}
        attrs.sample_rate_khz = 250.
    before = path.read_bytes()
    app.hdf_filepath = str(path)
    # This deliberately minimal file tests settings, without histogram datasets.
    monkeypatch.setattr(app.plot1, "plot_allpoints_histogram", lambda **kwargs: None)
    app.plot1.import_hdf_data()
    assert app.plot1.threshold == 650
    assert app.plot1.processing_method == "Simple threshold"
    assert app.plot1.detection_parameters["threshold"] == -0.2
    assert app.plot1.sample_rate_khz == 250.
    assert path.read_bytes() == before
