"""Regression tests of the actual CreateFIMLdataset.py serialization layout."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import sys

import cloudpickle
import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fiml_selector.selector_core import load_sources, save_selected_object
from fiml_selector.native_fiml import is_native_fiml_file


def case_object(offset=0.0):
    # MAP has (Nt,Nx) solution, (Nx,Nt) beta, i.e. transposed dimensions.
    u = np.array([[0., 1., 2.], [3., 4., 5.]]) + offset
    beta = np.array([[10., 13.], [11., 14.], [12., 15.]]) + offset
    return SimpleNamespace(MAP=SimpleNamespace(solution=u, beta=beta),
                           prior={'example': 'preserved'})


@pytest.fixture()
def native_file(tmp_path):
    filename = tmp_path / 'FIML_dataset.h5'
    with h5py.File(filename, 'w') as h5:
        h5.attrs['format_note'] = 'test metadata'
        for name, offset in [('u00.0_uL1.0_nu00.001_cubic', 0.0),
                             ('u00.0_uL1.0_nu00.001_oscillating', 2.0)]:
            blob = cloudpickle.dumps(case_object(offset))
            h5.create_dataset(name, data=np.frombuffer(blob, dtype=np.uint8),
                              compression='gzip', compression_opts=9)
    return filename


def test_native_format_and_training_order(native_file):
    with h5py.File(native_file) as h5:
        assert is_native_fiml_file(h5)
    sources = load_sources([native_file])
    assert len(sources) == 1
    assert sources[0].mode == 'fiml_hdf5'
    c = sources[0].curves[0]
    np.testing.assert_allclose(c.x, [0., 1., 2., 3., 4., 5.])
    np.testing.assert_allclose(c.y, [10., 11., 12., 13., 14., 15.])
    assert c.name == 'u00.0_uL1.0_nu00.001_cubic'


def test_native_single_snapshot(native_file):
    source = load_sources([native_file], snapshot=-1)[0]
    np.testing.assert_allclose(source.curves[0].x, [3., 4., 5.])
    np.testing.assert_allclose(source.curves[0].y, [13., 14., 15.])


def test_native_export_roundtrip_preserves_pickled_object(native_file, tmp_path):
    source = load_sources([native_file])[0]
    output = tmp_path / 'selected.h5'
    save_selected_object(output, [source], {source.curves[1].uid})
    with h5py.File(native_file) as inp, h5py.File(output) as out:
        assert list(out) == ['u00.0_uL1.0_nu00.001_oscillating']
        name = list(out)[0]
        assert out.attrs['format_note'] == 'test metadata'
        np.testing.assert_array_equal(inp[name][()], out[name][()])
        assert out[name].compression == inp[name].compression
        obj = cloudpickle.loads(out[name][()].tobytes())
        np.testing.assert_equal(obj.MAP.solution, case_object(2.).MAP.solution)
        assert obj.prior == {'example': 'preserved'}


def test_native_two_files_no_duplicate_keys(native_file, tmp_path):
    other = tmp_path / 'other.h5'
    with h5py.File(other, 'w') as h5:
        h5.create_dataset('u00.0_uL1.0_nu00.01_cubic',
                          data=np.frombuffer(cloudpickle.dumps(case_object(5.)), dtype=np.uint8))
    sources = load_sources([native_file, other])
    selected = {c.uid for src in sources for c in src.curves}
    outfile = tmp_path / 'combined.h5'
    save_selected_object(outfile, sources, selected)
    with h5py.File(outfile) as h5:
        assert len(h5) == 3
        assert all(name.startswith('u0') for name in h5)


def test_native_duplicate_case_names_rejected(native_file, tmp_path):
    other = tmp_path / 'other.h5'
    with h5py.File(native_file) as inp, h5py.File(other, 'w') as out:
        inp.copy(next(iter(inp)), out)
    sources = load_sources([native_file, other])
    selected = {c.uid for src in sources for c in src.curves}
    with pytest.raises(ValueError, match='duplicate case names'):
        save_selected_object(tmp_path / 'combined.h5', sources, selected)


def test_native_refuses_to_overwrite_source(native_file):
    source = load_sources([native_file])[0]
    with pytest.raises(ValueError, match='Refusing to overwrite'):
        save_selected_object(native_file, [source], {source.curves[0].uid})


def test_uploaded_file_has_native_hdf5_shape():
    # Only check the real upload when present: serialization requires modules
    # from the original FIML installation, which are not available in test CI.
    path = Path('/mnt/data/FIML_dataset(2).h5')
    if not path.exists():
        pytest.skip('Original uploaded archive not available')
    with h5py.File(path) as h5:
        assert is_native_fiml_file(h5)
        assert len(h5) == 15
