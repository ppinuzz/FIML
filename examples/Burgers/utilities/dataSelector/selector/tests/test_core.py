from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import cloudpickle
import h5py
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fiml_selector.selector_core import (expand_paths, load_sources, save_selected_object,
                           save_selection_yaml, make_plot_vectors)


@dataclass(frozen=True)
class NativeDataset:
    datasets: dict
    title: str = "FIML"


@dataclass
class FlatDataset:
    u: np.ndarray
    beta: np.ndarray
    dataset_id: np.ndarray
    C_beta: np.ndarray
    metadata: str = "preserved"


@pytest.fixture()
def h5file(tmp_path):
    f = tmp_path / "input.h5"
    with h5py.File(f, "w") as h5:
        h5.attrs["author"] = "test"
        h5.create_dataset("metadata", data=np.array([1, 2, 3]))
        for name in ("sim_A", "sim_B"):
            g = h5.create_group(f"datasets/{name}")
            g.attrs["parameter"] = 12
            g.create_dataset("u", data=np.linspace(0, 2, 6))
            g.create_dataset("beta", data=np.linspace(1, 2, 6))
            g.create_dataset("C_beta", data=np.eye(6))
    return f


def test_hdf5_roundtrip_preserves_native_schema(h5file, tmp_path):
    sources = load_sources([h5file])
    assert [c.name for c in sources[0].curves] == ["datasets/sim_A", "datasets/sim_B"]
    chosen = {sources[0].curves[1].uid}
    out = tmp_path / "selected.h5"
    save_selected_object(out, sources, chosen)
    with h5py.File(out) as h5:
        assert h5.attrs["author"] == "test"
        assert "sim_A" not in h5["datasets"]
        assert "sim_B" in h5["datasets"]
        assert "metadata" in h5
        assert np.array_equal(h5["datasets/sim_B/C_beta"], np.eye(6))


def test_pickle_preserves_frozen_dataclass_type(tmp_path):
    filename = tmp_path / "in.pkl"
    obj = NativeDataset(datasets={
        "a": {"u": np.array([0., 1., 2.]), "beta": np.array([1., 1.2, 1.4])},
        "b": {"u": np.array([0., 2., 4.]), "beta": np.array([1., 1.1, 1.2])},
    })
    with filename.open("wb") as f:
        cloudpickle.dump(obj, f)
    sources = load_sources([filename])
    assert len(sources[0].curves) == 2
    output = tmp_path / "selected.pkl"
    save_selected_object(output, sources, {sources[0].curves[0].uid})
    with output.open("rb") as f:
        filtered = cloudpickle.load(f)
    assert type(filtered) == NativeDataset
    assert list(filtered.datasets) == ["a"]
    assert filtered.title == "FIML"
    assert list(obj.datasets) == ["a", "b"]


def test_flat_dataset_covariance_blocks(tmp_path):
    filename = tmp_path / "flat.pkl"
    obj = FlatDataset(u=np.arange(6., dtype=float), beta=np.arange(6.) / 5,
                      dataset_id=np.array(["a", "a", "a", "b", "b", "b"]),
                      C_beta=np.arange(36., dtype=float).reshape(6, 6))
    with filename.open("wb") as f:
        cloudpickle.dump(obj, f)
    sources = load_sources([filename])
    assert [c.name for c in sources[0].curves] == ["a", "b"]
    output = tmp_path / "selected.pkl"
    save_selected_object(output, sources, {sources[0].curves[1].uid})
    with output.open("rb") as f:
        filtered = cloudpickle.load(f)
    assert isinstance(filtered, FlatDataset)
    assert list(filtered.dataset_id) == ["b", "b", "b"]
    np.testing.assert_array_equal(filtered.C_beta, obj.C_beta[3:, 3:])
    np.testing.assert_array_equal(filtered.u, [3, 4, 5])
    assert filtered.metadata == "preserved"


def test_yaml_selected_names(tmp_path):
    out = tmp_path / "out.yaml"
    save_selection_yaml(out, ["run 1", "run 4"])
    with out.open(encoding="utf-8") as f:
        assert yaml.safe_load(f) == {"selected_datasets": ["run 1", "run 4"]}


def test_time_axis_selection():
    u, b = make_plot_vectors(np.array([[0, 1, 2], [2, 3, 4]]),
                             np.array([1., 2., 3.]))
    np.testing.assert_array_equal(u, [2, 3, 4])
    np.testing.assert_array_equal(b, [1, 2, 3])


def test_folder_scanning(tmp_path, h5file):
    assert expand_paths([str(tmp_path)]) == [h5file.resolve()]


def test_multiple_h5_bundle(tmp_path, h5file):
    another = tmp_path / "another.h5"
    with h5py.File(another, "w") as h5:
        h5.create_dataset("u", data=[0., 1.])
        h5.create_dataset("beta", data=[1., 2.])
    sources = load_sources([h5file, another])
    names = {curve.uid for src in sources for curve in src.curves}
    out = tmp_path / "bundle.h5"
    save_selected_object(out, sources, names)
    with h5py.File(out) as h5:
        assert h5.attrs["n_selected"] == 3
        assert list(h5["datasets"]) == ["dataset_00000", "dataset_00001", "dataset_00002"]
