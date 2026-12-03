"""Data loading and selected-dataset exports for the FIML selection GUI.

No GUI dependencies: this module can be unit-tested without a display.
Input data are never modified in place.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import cloudpickle
import h5py
import numpy as np
import yaml

from .native_fiml import is_native_fiml_file, load_map_curve, _copy_fiml_selection

LOG = logging.getLogger("fiml_selector")
SUPPORTED_SUFFIXES = {".h5", ".hdf5", ".pkl", ".pickle"}
CONTAINER_FIELDS = ("datasets", "subdatasets", "simulations", "cases", "samples", "entries", "data", "_datasets")
ID_FIELDS = ("dataset_id", "dataset_ids", "simulation_id", "simulation_ids", "case_id", "case_ids", "dataset_names")
X_FIELDS = ("u", "data", "features", "input", "observations", "x_values")
Y_FIELDS = ("beta", "correction", "labels")


@dataclass(slots=True)
class Curve:
    uid: str
    name: str
    source: Path
    token: Any
    x: np.ndarray
    y: np.ndarray
    display_name: str = ""


@dataclass(slots=True)
class Source:
    path: Path
    kind: str  # 'hdf5' or 'pickle'
    data: Any = None
    mode: str = ""  # 'fiml_hdf5', 'hdf5', 'container', 'flat', 'single'
    container_field: str | None = None
    id_field: str | None = None
    curves: list[Curve] = field(default_factory=list)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _get_named(obj: Any, choices: tuple[str, ...]) -> tuple[Any, str | None]:
    for name in choices:
        val = _get(obj, name)
        if val is not None:
            return val, name
    return None, None


def _extract_xy(record: Any, x_key: str | None, y_key: str | None) -> tuple[np.ndarray, np.ndarray]:
    x, _ = _get_named(record, (x_key,) if x_key else X_FIELDS)
    y, _ = _get_named(record, (y_key,) if y_key else Y_FIELDS)
    if x is not None and y is not None:
        return np.asarray(x), np.asarray(y)

    # A pair of 1-D vectors, or an N-by-2 matrix of (u, beta) observations.
    if isinstance(record, (list, tuple)) and len(record) == 2:
        a, b = np.asarray(record[0]), np.asarray(record[1])
        if a.ndim == b.ndim == 1 and a.shape == b.shape:
            return a, b
    if isinstance(record, (list, tuple, np.ndarray)):
        try:
            a = np.asarray(record)
            if a.ndim == 2 and a.shape[1] == 2:
                return a[:, 0], a[:, 1]
        except (TypeError, ValueError):
            pass
    raise ValueError("cannot find a matching x/data field and beta field")


def make_plot_vectors(x: Any, y: Any, snapshot: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a stored 1-D or time-by-space 2-D array to one plotted curve.

    If both arrays are 2-D, the FIRST axis is assumed to be time. If only
    one is 2-D, its axis matching the 1-D vector is the space axis.
    """
    x, y = np.squeeze(np.asarray(x)), np.squeeze(np.asarray(y))
    if x.ndim not in (1, 2) or y.ndim not in (1, 2):
        raise ValueError(f"expected 1-D or 2-D arrays; got {x.shape=} and {y.shape=}")
    if x.ndim == y.ndim == 2:
        if x.shape != y.shape:
            raise ValueError(f"incompatible 2-D shapes: {x.shape}, {y.shape}")
        x, y = x[snapshot, :], y[snapshot, :]
    elif x.ndim == 2:
        if x.shape[1] == y.size:
            x = x[snapshot, :]
        elif x.shape[0] == y.size:
            x = x[:, snapshot]
        else:
            raise ValueError(f"cannot match data shape {x.shape} to beta length {y.size}")
    elif y.ndim == 2:
        if y.shape[1] == x.size:
            y = y[snapshot, :]
        elif y.shape[0] == x.size:
            y = y[:, snapshot]
        else:
            raise ValueError(f"cannot match beta shape {y.shape} to data length {x.size}")
    if x.shape != y.shape:
        raise ValueError(f"unequal data/beta lengths: {x.shape}, {y.shape}")
    try:
        x = np.asarray(x, dtype=float).reshape(-1)
        y = np.asarray(y, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError("data/beta must be numeric") from exc
    valid = np.isfinite(x) & np.isfinite(y)
    if not valid.any():
        raise ValueError("no finite data/beta pairs")
    if not valid.all():
        LOG.warning("Omitting %d non-finite points from plot (original data unchanged)", (~valid).sum())
    return x[valid], y[valid]


def _new_curve(src: Source, name: Any, token: Any, x: Any, y: Any, snapshot: int) -> None:
    px, py = make_plot_vectors(x, y, snapshot)
    src.curves.append(Curve(
        uid=f"{src.path}:{len(src.curves)}", name=str(name), source=src.path,
        token=token, x=px, y=py,
    ))


def _h5_pairs(group: h5py.Group, x_key: str | None, y_key: str | None):
    x_choices = (x_key,) if x_key else X_FIELDS
    y_choices = (y_key,) if y_key else Y_FIELDS
    x_name = next((n for n in x_choices if n in group and isinstance(group[n], h5py.Dataset)), None)
    y_name = next((n for n in y_choices if n in group and isinstance(group[n], h5py.Dataset)), None)
    if x_name and y_name:
        return np.asarray(group[x_name]), np.asarray(group[y_name])
    return None


def _load_h5(src: Source, x_key: str | None, y_key: str | None,
             snapshot: int | None) -> None:
    src.mode = "hdf5"
    with h5py.File(src.path, "r") as h5:
        if is_native_fiml_file(h5):
            src.mode = "fiml_hdf5"
            LOG.info("Recognized native FIML archive: %s (%d simulations)", src.path, len(h5))
            failed = 0
            for case_name in h5:
                try:
                    # The complete field-inversion object is only needed during
                    # extraction; save memory by retaining just the plot vectors.
                    x, beta = load_map_curve(h5[case_name][()], case_name,
                                             snapshot=snapshot)
                    _new_curve(src, case_name, case_name, x, beta,
                               snapshot=-1)
                    LOG.info("Loaded case %-46s (%d MAP points)", case_name, len(x))
                except ModuleNotFoundError as exc:
                    raise RuntimeError(
                        f"Unable to unpickle {case_name}: missing module '{exc.name}'. "
                        "Run the selector in the FIML Conda environment and supply "
                        "--project-root with the folder containing fiml/ and "
                        "examples/Burgers/."
                    ) from exc
                except Exception as exc:
                    failed += 1
                    LOG.error("Cannot deserialize FIML case %s: %s", case_name, exc)
                    LOG.debug("Details of failed case %s", case_name, exc_info=True)
            if failed:
                LOG.warning("Failed to read %d/%d cases. Check that your FIML and "
                            "Burgers modules are importable and match the pickle format.",
                            failed, len(h5))
            return
        group_paths = ["/"]
        def visit(name: str, node: Any) -> None:
            if isinstance(node, h5py.Group):
                group_paths.append("/" + name)
        h5.visititems(visit)
        for group_path in group_paths:
            group = h5[group_path]
            pair = _h5_pairs(group, x_key, y_key)
            if pair is None:
                continue
            name = src.path.parent.name if group_path == "/" and src.path.stem.lower() in ("output", "data", "dataset", "solution") else (src.path.stem if group_path == "/" else group_path.lstrip("/"))
            try:
                _new_curve(src, name, group_path, *pair, snapshot if snapshot is not None else -1)
            except ValueError as exc:
                LOG.warning("Skipping %s:%s: %s", src.path, group_path, exc)


def _is_record(value: Any, x_key: str | None, y_key: str | None) -> bool:
    try:
        _extract_xy(value, x_key, y_key)
        return True
    except (ValueError, TypeError, AttributeError):
        return False


def _is_collection(value: Any, x_key: str | None, y_key: str | None) -> bool:
    if isinstance(value, Mapping):
        return bool(value) and any(_is_record(v, x_key, y_key) for v in value.values())
    if isinstance(value, (list, tuple)):
        return bool(value) and any(_is_record(v, x_key, y_key) for v in value)
    return False


def _load_pickle(src: Source, x_key: str | None, y_key: str | None, snapshot: int, dataset_field: str | None) -> None:
    # SECURITY: loading Python pickle may execute arbitrary code. Only load trusted files.
    with src.path.open("rb") as f:
        src.data = cloudpickle.load(f)
    obj = src.data

    # Grouped flattened arrays: u[i], beta[i], dataset_id[i].
    id_fields = ID_FIELDS
    ids, id_name = _get_named(obj, id_fields)
    if ids is not None and _is_record(obj, x_key, y_key):
        x, y = _extract_xy(obj, x_key, y_key)
        try:
            ids_array = np.asarray(ids).reshape(-1)
            x_array, y_array = np.asarray(x), np.asarray(y)
            if x_array.ndim == y_array.ndim == 1 and len(ids_array) == len(x_array) == len(y_array):
                src.mode, src.id_field = "flat", id_name
                names = list(dict.fromkeys(str(v) for v in ids_array))
                str_ids = np.asarray([str(v) for v in ids_array])
                for name in names:
                    mask = str_ids == name
                    try:
                        _new_curve(src, name, name, x_array[mask], y_array[mask], snapshot)
                    except ValueError as exc:
                        LOG.warning("Skipping dataset %s in %s: %s", name, src.path, exc)
                return
        except (TypeError, ValueError):
            pass

    candidate_fields = (dataset_field,) if dataset_field else CONTAINER_FIELDS
    container = None
    for key in candidate_fields:
        v = _get(obj, key)
        if _is_collection(v, x_key, y_key):
            src.container_field, container = key, v
            break
    if container is None and _is_collection(obj, x_key, y_key):
        container = obj
    if container is not None:
        src.mode = "container"
        entries = container.items() if isinstance(container, Mapping) else enumerate(container)
        for token, val in entries:
            try:
                x, y = _extract_xy(val, x_key, y_key)
                raw_name = _get(val, "name") or _get(val, "dataset_name")
                name = raw_name if raw_name is not None else token
                _new_curve(src, name, token, x, y, snapshot)
            except (ValueError, TypeError) as exc:
                LOG.warning("Skipping member %s in %s: %s", token, src.path, exc)
        return
    if _is_record(obj, x_key, y_key):
        src.mode = "single"
        x, y = _extract_xy(obj, x_key, y_key)
        _new_curve(src, _get(obj, "name") or src.path.stem, 0, x, y, snapshot)
        return
    raise ValueError(
        "cannot identify a dataset collection or (data, beta) arrays in the Python object; "
        "use --dataset-field, --x-key, --y-key or a project-specific adapter"
    )


def load_sources(paths: list[Path], *, x_key: str | None = None,
                 y_key: str | None = None, snapshot: int | None = None,
                 dataset_field: str | None = None) -> list[Source]:
    sources: list[Source] = []
    for p in paths:
        src = Source(path=p.resolve(), kind="hdf5" if p.suffix.lower() in (".h5", ".hdf5") else "pickle")
        try:
            if src.kind == "hdf5":
                _load_h5(src, x_key, y_key, snapshot)
            else:
                _load_pickle(src, x_key, y_key, snapshot if snapshot is not None else -1, dataset_field)
            if not src.curves:
                raise ValueError("no readable data/beta datasets found")
        except Exception:
            LOG.exception("Could not load %s", p)
            continue
        LOG.info("Loaded %s: %d dataset(s)", p, len(src.curves))
        sources.append(src)
    # Labels must be globally unique, and YAML strings correspond to what users see.
    all_curves = [c for s in sources for c in s.curves]
    counts: dict[str, int] = {}
    for c in all_curves:
        counts[c.name] = counts.get(c.name, 0) + 1
    used: set[str] = set()
    for c in all_curves:
        label = c.name if counts[c.name] == 1 else f"{c.name} [{c.source.name}]"
        base = label
        n = 2
        while label in used:
            label = f"{base} #{n}"
            n += 1
        c.display_name = label
        used.add(label)
    if any(n > 1 for n in counts.values()):
        LOG.warning("Repeated dataset names: labels in the YAML include file qualifiers")
    return sources


def expand_paths(raw: Sequence[str]) -> list[Path]:
    result: list[Path] = []
    for input_name in raw:
        path = Path(input_name).expanduser()
        if path.is_dir():
            result.extend(p for p in sorted(path.rglob("*")) if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
        elif path.is_file():
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                LOG.warning("Unsupported file extension: %s", path)
            else:
                result.append(path)
        else:
            LOG.warning("Input does not exist: %s", path)
    # Dedup preserving order
    return list(dict.fromkeys(p.resolve() for p in result))


def _replace_field(obj: Any, field_name: str, replacement: Any) -> Any:
    if isinstance(obj, Mapping):
        result = copy.copy(obj)
        result[field_name] = replacement
        return result
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.replace(obj, **{field_name: replacement})
    result = copy.copy(obj)
    try:
        setattr(result, field_name, replacement)
    except (AttributeError, TypeError):
        object.__setattr__(result, field_name, replacement)
    return result


def _subset_container(container: Any, tokens: set[Any]) -> Any:
    if isinstance(container, Mapping):
        return type(container)((k, v) for k, v in container.items() if k in tokens)
    selected = [v for i, v in enumerate(container) if i in tokens]
    return tuple(selected) if isinstance(container, tuple) else selected


def _slice_field_value(value: Any, indices: np.ndarray, original_n: int) -> Any:
    # Preserve JAX / NumPy array type where their native indexing supports it.
    try:
        shape = tuple(value.shape)
    except (AttributeError, TypeError):
        shape = ()
    if len(shape) == 2 and shape == (original_n, original_n):
        # Works for numpy, JAX, and scipy sparse (sequential submatrix slicing).
        try:
            return value[indices, :][:, indices]
        except (TypeError, IndexError):
            return np.asarray(value)[np.ix_(indices, indices)]
    if len(shape) >= 1 and shape[0] == original_n:
        return value[indices]
    if isinstance(value, list) and len(value) == original_n:
        return [value[int(i)] for i in indices]
    if isinstance(value, tuple) and len(value) == original_n:
        return tuple(value[int(i)] for i in indices)
    return value


def _filter_flat(obj: Any, id_field: str, selected_names: set[str]) -> Any:
    original_ids = np.asarray(_get(obj, id_field)).reshape(-1)
    indices = np.flatnonzero(np.asarray([str(v) in selected_names for v in original_ids]))
    n = len(original_ids)
    if isinstance(obj, Mapping):
        result = copy.copy(obj)
        for key, val in obj.items():
            result[key] = _slice_field_value(val, indices, n)
        return result
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        updated = {f.name: _slice_field_value(getattr(obj, f.name), indices, n)
                   for f in dataclasses.fields(obj)}
        return dataclasses.replace(obj, **updated)
    result = copy.copy(obj)
    if not hasattr(obj, "__dict__"):
        raise TypeError("grouped object needs a mapping, dataclass or object with __dict__")
    for name, val in vars(obj).items():
        setattr(result, name, _slice_field_value(val, indices, n))
    return result


def filter_python_source(src: Source, selected: set[str]) -> Any:
    chosen = [c for c in src.curves if c.uid in selected]
    obj = src.data
    if src.mode == "flat":
        return _filter_flat(obj, src.id_field, {str(c.token) for c in chosen})
    if src.mode == "container":
        container = _get(obj, src.container_field) if src.container_field else obj
        replacement = _subset_container(container, {c.token for c in chosen})
        return _replace_field(obj, src.container_field, replacement) if src.container_field else replacement
    if src.mode == "single":
        if chosen:
            return copy.copy(obj)
        raise ValueError("cannot represent an empty selection for a standalone dataset object")
    raise TypeError(f"unknown Python object layout: {src.mode}")


def _copy_h5_filtered(src: Source, selected: set[str], target: Path) -> None:
    """Copy original HDF5 structure, excluding unselected dataset groups."""
    remove_groups = {str(c.token) for c in src.curves if c.uid not in selected and c.token != "/"}
    remove_root = any(c.token == "/" and c.uid not in selected for c in src.curves)
    with h5py.File(src.path, "r") as inp, h5py.File(target, "w") as out:
        def clone(group_in: h5py.Group, group_out: h5py.Group, at: str) -> None:
            for k, v in group_in.attrs.items():
                group_out.attrs[k] = v
            for key, val in group_in.items():
                next_path = (at.rstrip("/") + "/" + key)
                if next_path in remove_groups:
                    continue
                if at == "/" and remove_root and key in X_FIELDS + Y_FIELDS:
                    continue
                if isinstance(val, h5py.Group):
                    clone(val, group_out.create_group(key), next_path)
                else:
                    group_in.copy(key, group_out, name=key)
        clone(inp, out, "/")


def _write_bundle_h5(sources: list[Source], selected: set[str], target: Path) -> None:
    """Fallback portable archive for multiple HDF5 source files.

    WARNING: a bundle is not necessarily compatible with a user-defined
    FIML HDF5 loader. Use --exporter for an exact project schema.
    """
    with h5py.File(target, "w") as out:
        out.attrs["format"] = "fiml_dataset_selector_bundle_v1"
        group = out.create_group("datasets")
        n = 0
        for src in sources:
            with h5py.File(src.path, "r") as inp:
                for curve in src.curves:
                    if curve.uid not in selected:
                        continue
                    dest = group.create_group(f"dataset_{n:05d}")
                    dest.attrs["name"] = curve.name
                    dest.attrs["display_name"] = curve.display_name
                    dest.attrs["source"] = str(src.path)
                    dest.attrs["source_group"] = str(curve.token)
                    source_group = inp[curve.token]
                    # Preserve original fields + attributes under a dedicated subgroup.
                    payload = dest.create_group("original")
                    for key, val in source_group.attrs.items():
                        payload.attrs[key] = val
                    for key in source_group:
                        source_group.copy(key, payload, name=key)
                    dest.create_dataset("u", data=curve.x)
                    dest.create_dataset("beta", data=curve.y)
                    n += 1
        out.attrs["n_selected"] = n


def _atomic_path(path: Path) -> Path:
    return path.with_name(f".{path.stem}.{uuid4().hex}.tmp{path.suffix}")


def resolve_output(name: str, output_dir: Path, suffix: str) -> Path:
    name = name.strip()
    if not name:
        raise ValueError("Please provide a non-empty output filename")
    path = Path(name).expanduser()
    if not path.suffix:
        path = path.with_suffix(suffix)
    if not path.is_absolute():
        path = output_dir / path
    return path.resolve()


def save_selection_yaml(path: Path, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_path(path)
    try:
        with tmp.open("w", encoding="utf-8") as f:
            yaml.safe_dump({"selected_datasets": names}, f, sort_keys=False, allow_unicode=True)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    LOG.info("Wrote %d selected dataset name(s) to %s", len(names), path)


def default_object_suffix(sources: list[Source]) -> str:
    return ".pkl" if len(sources) == 1 and sources[0].kind == "pickle" else ".h5"


def load_exporter(spec: str):
    """Return a project exporter callable from 'module:function'."""
    module_name, sep, func_name = spec.partition(":")
    if not sep or not module_name or not func_name:
        raise ValueError("--exporter must be module_name:function_name")
    func = getattr(importlib.import_module(module_name), func_name)
    if not callable(func):
        raise TypeError(f"{spec} is not callable")
    return func


def save_selected_object(path: Path, sources: list[Source], selected: set[str],
                         exporter: str | None = None) -> None:
    path = path.resolve()
    if any(path == src.path for src in sources):
        raise ValueError("Refusing to overwrite an input dataset file; choose a new output name")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_path(path)
    try:
        if exporter:
            # Hook signature: exporter(sources, selected_uids, output_path).
            load_exporter(exporter)(sources, selected, tmp)
        elif len(sources) == 1 and sources[0].kind == "pickle":
            if path.suffix.lower() not in (".pkl", ".pickle"):
                raise ValueError("Python dataset objects must have a .pkl or .pickle output extension")
            result = filter_python_source(sources[0], selected)
            with tmp.open("wb") as f:
                cloudpickle.dump(result, f)
        elif sources and all(src.mode == "fiml_hdf5" for src in sources):
            if path.suffix.lower() not in (".h5", ".hdf5"):
                raise ValueError("Native FIML datasets must have a .h5 or .hdf5 extension")
            n_written = _copy_fiml_selection(sources, selected, tmp)
            LOG.info("Native FIML export: %d intact cloudpickle entries", n_written)
        elif len(sources) == 1 and sources[0].kind == "hdf5":
            if path.suffix.lower() not in (".h5", ".hdf5"):
                raise ValueError("HDF5 datasets must have a .h5 or .hdf5 output extension")
            _copy_h5_filtered(sources[0], selected, tmp)
        elif sources and any(src.mode == "fiml_hdf5" for src in sources):
            raise ValueError("Cannot combine native FIML archives with other HDF5 formats; "
                             "select only native FIML files for an ML-compatible export")
        elif sources and all(src.kind == "hdf5" for src in sources):
            if path.suffix.lower() not in (".h5", ".hdf5"):
                raise ValueError("HDF5 dataset bundles must have a .h5 or .hdf5 output extension")
            LOG.warning("Multiple HDF5 sources: producing a portable bundle, not a verified native FIML object. Use --exporter for your exact schema.")
            _write_bundle_h5(sources, selected, tmp)
        else:
            raise ValueError("Mixed sources or multiple pickle objects require a project-specific --exporter")
        if not tmp.is_file():
            raise RuntimeError("Exporter did not write its output file")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    LOG.info("Wrote selected dataset object (%d datasets) to %s", len(selected), path)
