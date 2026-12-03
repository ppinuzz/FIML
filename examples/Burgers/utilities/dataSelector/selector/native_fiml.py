"""Support for the HDF5 format produced by CreateFIMLdataset.py.

Each root-level HDF5 dataset contains cloudpickle bytes for a complete
fiml.objects.FieldInversionObject. Training points come from its MAP result:
    u = MAP.solution.ravel(order='C')        # (Nt, Nx)
    beta = MAP.beta.ravel(order='F')         # (Nx, Nt)

Exporting deliberately copies the original HDF5 datasets, not re-pickled
objects: the machine-learning loader expects this exact format.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import cloudpickle
import h5py
import numpy as np

LOG = logging.getLogger('fiml_selector')

# Same pattern as auxiliaries._read_dir_name (Burgers_u0uLnu0beta).
CASE_PATTERN = re.compile(
    r'^u0(?P<u0>[-+]?\d*\.?\d+)_uL(?P<uL>[-+]?\d*\.?\d+)'
    r'_nu0(?P<nu0>[-+]?\d*\.?\d+)_(?P<name>.+)$'
)


def is_native_fiml_file(h5: h5py.File) -> bool:
    """Recognize a CreateFIMLdataset.py archive without unpickling any object."""
    if not h5 or not all(CASE_PATTERN.fullmatch(name) for name in h5):
        return False
    for name in h5:
        item = h5[name]
        if not (isinstance(item, h5py.Dataset) and item.ndim == 1
                and item.dtype == np.dtype('uint8') and item.size >= 2):
            return False
        # A pickle stream starts with PROTO followed by the protocol number.
        head = item[:2]
        if head[0] != 0x80 or head[1] not in (2, 3, 4, 5):
            return False
    return True


def load_map_curve(blob: np.ndarray, case_name: str, snapshot: int | None = None):
    """Deserialize a trusted FIML object, returning NumPy (u,beta) for plotting.

    snapshot=None plots all time instants, as in prepare_training_data().
    snapshot=int selects a single time index, e.g. -1 for final time.
    The object is NOT kept in memory after extracting the plot arrays.
    """
    # SECURITY: pickle can run arbitrary code! Never load untrusted HDF5 files.
    # Python must be able to import `fiml` and `burgers` using their original
    # module names; run from the project environment (or use --project-root).
    obj = cloudpickle.loads(np.asarray(blob, dtype=np.uint8).tobytes())
    try:
        map_result = obj.MAP
        u = np.asarray(map_result.solution)
        beta = np.asarray(map_result.beta)
    except AttributeError as exc:
        raise ValueError(f'{case_name}: missing FI.MAP.solution / FI.MAP.beta') from exc
    if u.ndim != 2 or beta.shape != u.T.shape:
        raise ValueError(f'{case_name}: expected MAP.solution=(Nt,Nx) and '
                         f'MAP.beta=(Nx,Nt), got {u.shape} and {beta.shape}')
    if snapshot is None:
        x = u.ravel(order='C')
        y = beta.ravel(order='F')
    else:
        if not (-u.shape[0] <= snapshot < u.shape[0]):
            raise ValueError(f'{case_name}: snapshot {snapshot} outside available '
                             f'{u.shape[0]} time instants')
        x = u[snapshot, :]
        y = beta[:, snapshot]
    return x, y


def _copy_fiml_selection(sources, selected: set[str], target: Path) -> int:
    """Copy selected serialized entries, verbatim, into reader-compatible HDF5.

    Supports one or more native FIML files. Duplicate selected case IDs are
    forbidden because the ML reader uses the root HDF5 key as a case ID.
    """
    wanted = [(source, curve) for source in sources for curve in source.curves
              if curve.uid in selected]
    if not wanted:
        raise ValueError('Choose at least one dataset for the FIML export')
    names = [curve.name for _, curve in wanted]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError('Selected FIML files contain duplicate case names: '
                         + ', '.join(duplicates) + '. Deselect duplicate cases.')
    if any(source.mode != 'fiml_hdf5' for source in sources):
        raise ValueError('A native FIML export requires only native FIML HDF5 inputs')

    with h5py.File(target, 'w') as out:
        for source, curve in wanted:
            with h5py.File(source.path, 'r') as inp:
                # HDF5 direct copy preserves original compressed pickle bytes,
                # dtype, dataset attributes and storage settings.
                inp.copy(curve.name, out, name=curve.name)
                LOG.info('Copied original serialized case %s', curve.name)
        # Preserve any original root attributes (ordinary FIML files have none).
        if len(sources) == 1:
            with h5py.File(sources[0].path, 'r') as inp:
                for key, value in inp.attrs.items():
                    out.attrs[key] = value
    return len(wanted)
