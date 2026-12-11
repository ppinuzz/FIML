#!/usr/bin/env python3
'''Generate Burgers raw datasets from CLI arguments and/or YAML.

Examples
--------
python CreateRawDataset.py --config raw_dataset.yaml

python CreateRawDataset.py --gui

python CreateRawDataset.py \
    --n-probes 40 --setup setup_Burgers/BCDirichlet_steady_nu_u.py \
    --u0 0,0.5,1 --uL 0,0.5,1 --nu0 0.01 \
    --beta monotonic_increase --output-dir raw_beta_monotonic_increase

For --u0, --uL and --nu0, separate values with commas or spaces.
For --u0, --uL and --nu0, you may also use start:stop:count (linspace).
YAML files can use number lists or {linspace: [start, stop, count]}.
CLI arguments override the corresponding YAML fields individually.

@author: Andrea Pinardi <andrea.pinardi@polimi.it>
'''

import argparse
import importlib.util
import itertools
import math
import re
import sys
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from queue import Empty, Queue
from threading import Thread
import traceback
from timeit import default_timer as timer
from typing import Any, Callable, Mapping
import h5py
import jax
# use float64, rather than float32
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import yaml
import numpy as np
import cloudpickle
from prettytable import PrettyTable
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

burgers_pkg = Path(r'C:\Andrea\Dottorato\FIML\examples\Burgers')
if str(burgers_pkg) not in sys.path:
    sys.path.append(str(burgers_pkg))
import burgers


#%% COMMON OPTIONS

# common compression options
# shuffle: allows blocks to be moved around, possible memory gain
# gzip: most portable and fairly fast
# compression_opts: for GZIP, it's the compressione level (9: maximum)
COMPRESS = {'shuffle': True, 'compression': 'gzip', 'compression_opts': 9}
# list of valid keys used when readin config YAML file (for error handling)
VALID_KEYS = {'n_probes', 'setup', 'u0', 'uL', 'nu0', 'beta', 'output_dir', 'datasets_root'}
BETA_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$')

# default values for CLI-only and GUI-only execution
DEFAULT_SETTINGS: dict[str, Any] = {
    'n_probes': 40,
    'setup': '../../setup_Burgers/BCDirichlet_steady_nu_u.py',
    'u0': {'linspace': [0, 1, 10]},
    'uL': {'linspace': [0, 1, 10]},
    'nu0': [0.01],
    'beta': ['monotonic_increase'],
    'datasets_root': 'datasets',
}


#%% OBJECTS (CLASSES, FUNCTIONS, ETC.)

# frozen=True   attributes cannot be modified (e.g. rewriting a value)
@dataclass(frozen=True)
class Settings:
    n_probes: int
    setup: Path
    u0: tuple[float, ...]
    uL: tuple[float, ...]
    nu0: tuple[float, ...]
    beta: tuple[str, ...]
    output_dir: Path
    datasets_root: Path
    dry_run: bool


def beta_monotonic_increase(x, t, u, ux, uxx):
    return 1 + 20 * u**2 + 2 * jnp.sin(u)

def beta_cubic(x, t, u, ux, uxx):
    return 2 + 10 * u**3 - 10 * u**2

def beta_oscillating(x, t, u, ux, uxx):
    return 2 + u + jnp.sin(10 * u)

def beta_downward_parabola(x, t, u, ux, uxx):
    return (1 - 50*u**2 + 55*u)

BUILTIN_BETAS = {'monotonic_increase': beta_monotonic_increase,
                 'cubic': beta_cubic,
                 'oscillating': beta_oscillating,
                 'downward_parabola': beta_downward_parabola
                 }


def boundary_values(value: str) -> str:
    '''Validate numeric or linspace tokens, preserving them for numeric_values().'''
    try:
        numeric_values(value, 'boundary value')
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f'Expected numeric values or start:stop:count, got {value!r}'
        ) from exc
    return value


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Solve Burgers' equation for a parameter grid, writing HDF5 datafiles",
        # %(prog)s is used to include the program's name
        epilog='This is %(prog)s by Andrea Pinardi (11th December 2026)',
        # force user to enter exact long option names
        # (otherwise, --a, --arg, --arg-long-name are equivalent)
        allow_abbrev=False,
        # specify default values in '--help' output
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--gui', action='store_true',
                        help='open the graphical interface (cannot be combined with other options)')
    # specify type -> automatic conversion to that type
    parser.add_argument('--config', type=Path, help='(optional) YAML configuration file')
    parser.add_argument('--n-probes', type=int, help='number of equally spaced probes')
    parser.add_argument('--setup', type=Path, help='Python setup file (.py) to import')
    # nargs='+' accepts space-separated tokens; each token can also contain commas
    parser.add_argument('--u0', type=boundary_values, nargs='+', metavar='VALUE',
                        help='left boundary values: 0,0.5,1 or 0 0.5 1 or 0:1:10')
    parser.add_argument('--uL', type=boundary_values, nargs='+', metavar='VALUE',
                        help='right boundary values: 0,0.5,1 or 0 0.5 1 or 0:1:10')
    parser.add_argument('--nu0', nargs='+', metavar='VALUE',
                        help='baseline viscosity values separated by commas or spaces; also start:stop:count')
    parser.add_argument('--beta', nargs='+', metavar='NAME',
                        help='beta function names, from built-ins or setup.beta_vet / setup.beta_functions')
    parser.add_argument('--output-dir', type=Path,
                        help='output directory name under datasets_root/<setup_name>, absolute path allowed')
    parser.add_argument('--datasets-root', type=Path,
                        help='parent directory for datasets')
    parser.add_argument('--dry-run', action='store_true', 
                        help='validate and print the parameter grid without solving')
    return parser


def read_yaml(cfg: Path | None) -> dict[str, Any]:
    if cfg is None:
        return {}
    with cfg.open('r') as file:
        data = yaml.safe_load(file)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError('The YAML configuration must be a mapping of keys to values')
    unknown = set(data) - VALID_KEYS
    if unknown:
        raise ValueError('Unknown YAML field(s): ' + ', '.join(sorted(map(str, unknown))))
    return data


def linspace_values(spec: Any, label: str) -> tuple[float, ...]:
    if not isinstance(spec, (list, tuple)) or len(spec) != 3:
        raise ValueError(f'{label}: linspace requires [start, stop, count]')
    start, stop = float(spec[0]), float(spec[1])
    raw_count = spec[2]
    if isinstance(raw_count, bool) or str(raw_count).strip() != str(int(raw_count)):
        raise ValueError(f'{label}: linspace count must be an integer')
    count = int(raw_count)
    if count < 1:
        raise ValueError(f'{label}: linspace count must be >= 1')
    return tuple(np.linspace(start, stop, count).tolist())


def numeric_values(value: Any, label: str) -> tuple[float, ...]:
    '''Accept YAML list/linspace or CLI list, comma-separated list, or a:b:n.'''
    if isinstance(value, dict):
        if set(value) != {'linspace'}:
            raise ValueError(f'{label}: expected {{linspace: [start, stop, count]}}')
        numbers = linspace_values(value['linspace'], label)
    else:
        items = value if isinstance(value, (list, tuple)) else [value]
        pieces = [part for item in items for part in str(item).split(',')]
        if len(pieces) == 1 and ':' in pieces[0]:
            numbers = linspace_values(pieces[0].split(':'), label)
        else:
            if any(':' in part for part in pieces):
                raise ValueError(f'{label}: do not mix linspace with explicit values')
            numbers = tuple(float(part.strip()) for part in pieces)

    if not numbers or not all(math.isfinite(x) for x in numbers):
        raise ValueError(f'{label}: supply at least one finite numeric value')
    return numbers


def beta_names(value: Any) -> tuple[str, ...]:
    items = value if isinstance(value, (list, tuple)) else [value]
    names = tuple(
        text.strip()
        for item in items for text in str(item).split(',')
    )
    if not names or any(not BETA_NAME.fullmatch(name) for name in names):
        raise ValueError('beta: supply valid function names (letters, digits, _, -, .)')
    if len(set(names)) != len(names):
        raise ValueError('beta: duplicate function names are not allowed')
    return names


def resolve_settings(args: argparse.Namespace) -> Settings:
    data = read_yaml(args.config)
    defaults = DEFAULT_SETTINGS.copy()
    defaults.update(data)

    for key in VALID_KEYS:
        cli_value = getattr(args, key, None)
        if cli_value is not None:
            defaults[key] = cli_value

    try:
        n_probes = int(defaults['n_probes'])
    except (TypeError, ValueError) as exc:
        raise ValueError('n_probes must be an integer') from exc
    if isinstance(defaults['n_probes'], bool) or str(defaults['n_probes']) != str(n_probes):
        raise ValueError('n_probes must be an integer')
    if n_probes < 1:
        raise ValueError('n_probes must be >= 1')

    config_parent = args.config.resolve().parent if args.config else None

    def setting_path(key: str) -> Path:
        path = Path(defaults[key]).expanduser()
        # paths written in YAML are interpreted relative to that YAML file
        if (key in data and getattr(args, key, None) is None
                and config_parent is not None and not path.is_absolute()):
            path = config_parent / path
        return path.resolve()

    setup = setting_path('setup')
    root = setting_path('datasets_root')
    if setup.suffix.lower() != '.py':
        raise ValueError(f'setup must be a .py file, got: {setup}')
    if not setup.is_file():
        raise FileNotFoundError(f'Setup Python file does not exist: {setup}')

    u0 = numeric_values(defaults['u0'], 'u0')
    uL = numeric_values(defaults['uL'], 'uL')
    nu0 = numeric_values(defaults['nu0'], 'nu0')
    if any(nu <= 0 for nu in nu0):
        raise ValueError('nu0: all baseline viscosity values must be positive')
    betas = beta_names(defaults['beta'])

    output = Path(defaults.get('output_dir') or (
        f'raw_beta_{betas[0]}' if len(betas) == 1 else 'raw_beta_multiple'
    )).expanduser()
    if not output.is_absolute():
        output = root / setup.stem / output

    return Settings(
        n_probes=n_probes, setup=setup, u0=u0, uL=uL, nu0=nu0,
        beta=betas, output_dir=output.resolve(), datasets_root=root,
        dry_run=args.dry_run,
    )


def load_setup(path: Path):
    '''Load exactly the requested .py file, also enabling imports beside it.'''
    module_name = f'_raw_dataset_setup_{path.stem}_{abs(hash(str(path)))}'
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Could not import setup from {path}')
    module = importlib.util.module_from_spec(spec)
    # add both the setup directory and its parent for local imports and
    # imports such as `import setup_Burgers.common`
    for directory in (path.parent, path.parent.parent):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[module_name]
        raise
    return module


def validate_setup(cfg: Any) -> tuple[bool, int, int]:
    required = ('x0', 'xL', 'L', 'dx', 'dt', 'T', 'dx_in_out', 'u_IC')
    missing = [key for key in required if not hasattr(cfg, key)]
    if missing:
        raise ValueError('Setup file is missing: ' + ', '.join(missing))
    if not callable(cfg.u_IC):
        raise ValueError('Setup u_IC must be callable (x -> initial condition)')

    for key in ('x0', 'xL', 'L', 'dx', 'T', 'dx_in_out'):
        if not math.isfinite(float(getattr(cfg, key))):
            raise ValueError(f'Setup {key} must be finite')

    if cfg.xL <= cfg.x0 or cfg.dx <= 0 or cfg.L <= 0 or cfg.T < 0:
        raise ValueError('Setup requires xL > x0, dx > 0, L > 0, T >= 0')
    if cfg.dx_in_out < 0 or 2 * cfg.dx_in_out >= (cfg.xL - cfg.x0):
        raise ValueError('Setup dx_in_out must leave room for interior probes')

    n_x = math.ceil((cfg.xL - cfg.x0) / cfg.dx) + 1
    if n_x < 3:
        raise ValueError('At least 3 spatial mesh points are needed for boundary derivatives')

    steady = cfg.dt is None
    if not steady:
        if not math.isfinite(float(cfg.dt)) or cfg.dt <= 0 or cfg.T <= 0:
            raise ValueError('Unsteady setup requires finite dt > 0 and T > 0')
    n_t = 1 if steady else math.ceil(cfg.T / cfg.dt) + 1
    return steady, n_x, n_t


def available_beta_functions(cfg: Any) -> dict[str, Callable]:
    betas = dict(BUILTIN_BETAS)
    # a user setup can define its own functions or override the built-ins
    for attr in ('beta_vet', 'beta_functions'):
        mapping = getattr(cfg, attr, None)
        if mapping is None:
            continue
        if not isinstance(mapping, Mapping):
            raise ValueError(f'Setup {attr} must be a mapping of names to callables')
        for name, function in mapping.items():
            if not isinstance(name, str) or not BETA_NAME.fullmatch(name):
                raise ValueError(f'Setup {attr} contains an invalid beta name: {name!r}')
            if not callable(function):
                raise ValueError(f'Setup {attr}[{name!r}] must be callable')
            betas[name] = function
    return betas


def count_cases(settings: Settings, steady: bool) -> tuple[int, int]:
    n_pairs = len(settings.u0) * len(settings.uL)
    if steady:
        n_pairs -= sum(
            math.isclose(left, right, rel_tol=1e-5, abs_tol=1e-8)
            for left in settings.u0 for right in settings.uL
        )
    return n_pairs * len(settings.nu0) * len(settings.beta), n_pairs


def case_iter(settings: Settings, steady: bool):
    for u0, uL in itertools.product(settings.u0, settings.uL):
        # equal steady boundary conditions give a trivial constant solution
        if steady and math.isclose(u0, uL, rel_tol=1e-5, abs_tol=1e-8):
            continue
        for beta_name, nu0 in itertools.product(settings.beta, settings.nu0):
            yield u0, uL, nu0, beta_name


def print_summary(settings: Settings, steady: bool, n_x: int, n_t: int) -> int:
    total, valid_pairs = count_cases(settings, steady)
    print(f'Setup       : {settings.setup}')
    print(f'Output      : {settings.output_dir}')
    problem = 'steady' if steady else 'unsteady'
    print(f'Problem     : {problem}')
    print(f'Mesh        : Nx={n_x}, Nt={n_t}')
    print(f'N_probes    : {settings.n_probes}')
    print(f'u0          : {settings.u0}')
    print(f'uL          : {settings.uL}')
    print(f'nu0         : {settings.nu0}')
    print('beta        : ' + ', '.join(settings.beta))
    print(f'Cases       : {total} ({valid_pairs} valid boundary-condition pairs)')
    return total


def put_dataset(group, name: str, data: Any, description: str) -> None:
    '''Write compressed arrays, but not HDF5 scalars (which cannot be compressed).'''
    array = np.asarray(data)
    options = COMPRESS if array.ndim else {}
    ds = group.create_dataset(name=name, data=array, **options)
    ds.attrs['description'] = description


def serialized(function: Callable):
    return np.frombuffer(cloudpickle.dumps(function), dtype=np.uint8)


def save_solution(filename, cfg, x_mesh, t_mesh, sol, max_res,
                  ux, beta_eval, u0, uL, nu0_fun, nu) -> None:
    print('Writing solution to')
    print(f'\t{filename}')
    with h5py.File(filename, 'w') as file:
        mesh = file.create_group('mesh')
        put_dataset(mesh, 'x', x_mesh, 'Spatial mesh')
        put_dataset(mesh, 't', t_mesh, 'Time mesh')

        settings = file.create_group('settings')
        put_dataset(settings, 'L', cfg.L, 'Domain length')
        put_dataset(settings, 'T', cfg.T, 'Interval duration')
        put_dataset(settings, 'u0', u0, 'Dirichlet boundary condition u(0,t)')
        put_dataset(settings, 'uL', uL, 'Dirichlet boundary condition u(L,t)')
        put_dataset(settings, 'u_IC', serialized(cfg.u_IC), 'Initial condition u(x,0)')
        put_dataset(settings, 'nu0', serialized(nu0_fun),
                    'Constant viscosity (baseline model) nu0')

        exact = file.create_group('exact')
        put_dataset(exact, 'solution', sol,
                    'Solution of Burgers eq. with variable viscosity; '
                    'k-th row is the full solution at time instant t_k')
        put_dataset(exact, 'max_res', max_res,
                    'The k-th row contains the maximum residual for the k-th time instant')
        put_dataset(exact, 'nu', serialized(nu),
                    'Exact viscosity function nu(x, t, u, ux, uxx)')

        beta_group = file.create_group('beta')
        # preserve the original beta array orientation (Nx, Nt)
        put_dataset(beta_group, 'beta', beta_eval,
                    'Beta correction beta = nu_exact / nu_baseline')
        put_dataset(beta_group, 'ux', ux, 'Derivative du/dx')


def save_probes(filename, x_probes, t_mesh, sol_probes) -> None:
    print('Writing sampled solution to')
    print(f'\t{filename}')
    with h5py.File(filename, 'w') as file:
        probes = file.create_group('probes')
        put_dataset(probes, 'x', x_probes, 'Probe locations')
        put_dataset(probes, 't', t_mesh, 'Acquisition time instants')
        exact = file.create_group('exact')
        put_dataset(exact, 'solution', sol_probes, 'Sampled solution of exact problem')


def generate(settings: Settings, cfg: Any, betas: Mapping[str, Callable],
             steady: bool, n_x: int, n_t: int, total: int,
             progress: Callable[[int, int], None] | None = None) -> None:

    if steady:
        print('The problem will be treated as steady')

    settings.output_dir.mkdir(parents=True, exist_ok=True)
    x_mesh = jnp.linspace(cfg.x0, cfg.xL, n_x)
    t_mesh = jnp.linspace(0, cfg.T, n_t)
    x_probes = jnp.linspace(cfg.x0 + cfg.dx_in_out,
                            cfg.xL - cfg.dx_in_out, settings.n_probes)
    dx = x_mesh[1] - x_mesh[0]

    started = timer()
    for index, (u0, uL, nu0, beta_name) in enumerate(case_iter(settings, steady), start=1):
        print()
        print(f'Dataset : {index}/{total}')
        print(f'u0      : {u0}')
        print(f'uL      : {uL}')
        print(f'nu0     : {nu0}')
        print(f'beta    : {beta_name}')

        sol = jnp.zeros((n_t, n_x))
        if not steady:
            sol = sol.at[0, :].set(cfg.u_IC(x_mesh))
        sol = sol.at[:, 0].set(u0)
        sol = sol.at[:, -1].set(uL)

        def nu0_fun(x, t, u, ux, uxx, nu0=nu0):
            return nu0

        beta = betas[beta_name]

        def nu(x, t, u, ux, uxx, beta=beta, nu0_fun=nu0_fun):
            return beta(x, t, u, ux, uxx) * nu0_fun(x, t, u, ux, uxx)

        start_case = timer()
        sol, max_res = burgers.solve_Burgers(
            sol, x_mesh, t_mesh, nu=nu, STEADY=steady
        )
        elapsed = timer() - start_case
        print(f'Elapsed time: {elapsed:.3f} s ({timedelta(seconds=elapsed)})')

        # first-order jnp.gradient() edges are replaced with 2nd-order stencils
        ux = jnp.gradient(sol, x_mesh, axis=1)
        ux = ux.at[:, 0].set((-3 * sol[:, 0] + 4 * sol[:, 1] - sol[:, 2]) / (2 * dx))
        ux = ux.at[:, -1].set((3 * sol[:, -1] - 4 * sol[:, -2] + sol[:, -3]) / (2 * dx))
        # passing uxx allows custom beta functions to depend on this derivative
        uxx = jnp.gradient(ux, x_mesh, axis=1)

        def beta_at_time(t, u, ux_t, uxx_t):
            values = jnp.asarray(beta(x_mesh, t, u, ux_t, uxx_t))
            return jnp.broadcast_to(values, (n_x,))

        beta_eval = jax.vmap(beta_at_time, in_axes=0, out_axes=1)(
            t_mesh, sol, ux, uxx
        )

        case_dir = settings.output_dir / f'u0{u0}_uL{uL}_nu0{nu0}_{beta_name}'
        case_dir.mkdir(parents=True, exist_ok=True)
        save_solution(case_dir / 'solution.h5', cfg, x_mesh, t_mesh, sol, max_res,
                      ux, beta_eval, u0, uL, nu0_fun, nu)

        sol_probes = jax.vmap(lambda row: jnp.interp(x_probes, x_mesh, row))(sol)
        save_probes(case_dir / 'probes.h5', x_probes, t_mesh, sol_probes)
        if progress is not None:
            progress(index, total)

    elapsed = timer() - started
    print()
    print(f'Dataset creation time: {elapsed:.3f} s ({timedelta(seconds=elapsed)})')


def prepare_run(settings: Settings):
    cfg = load_setup(settings.setup)
    steady, n_x, n_t = validate_setup(cfg)
    betas = available_beta_functions(cfg)
    unknown = set(settings.beta) - set(betas)
    if unknown:
        raise ValueError(
            'Unknown beta function(s): ' + ', '.join(sorted(unknown)) +
            '. Available: ' + ', '.join(sorted(betas))
        )
    # serialize functions defined in the user-selected setup by value
    # this avoids referencing an unimportable dynamic module name
    cloudpickle.register_pickle_by_value(cfg)
    return cfg, steady, n_x, n_t, betas


def run_dataset(settings: Settings, prepared,
                progress: Callable[[int, int], None] | None = None) -> int:
    cfg, steady, n_x, n_t, betas = prepared
    total = print_summary(settings, steady, n_x, n_t)
    if settings.dry_run:
        print('Dry run: no files written')
        table = PrettyTable(['Example', 'u0', 'uL', 'nu0', 'beta'])
        table.align['beta'] = 'l'
        for i, case in enumerate(itertools.islice(case_iter(settings, steady), 5), 1):
            table.add_row([i, *case])
        print(table)
        return 0
    if not total:
        print('No non-trivial cases to generate, nothing written')
        return 0
    if progress is not None:
        progress(0, total)
    generate(settings, cfg, betas, steady, n_x, n_t, total, progress=progress)
    return 0


class QueueWriter:
    '''Forward text output from a worker thread to the GUI event queue'''

    def __init__(self, events: Queue):
        self.events = events

    def write(self, text: str) -> int:
        if text:
            self.events.put(('output', text))
        return len(text)

    def flush(self) -> None:
        pass


def launch_gui() -> int:
    try:
        window = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f'Could not start the graphical interface: {exc}') from exc

    class RawDatasetGUI:
        def __init__(self, root):
            self.root = root
            self.root.title('Burgers raw dataset generator')
            self.root.geometry('940x760')
            self.root.minsize(720, 630)
            self.events = Queue()
            self.busy = False
            self.defaults = DEFAULT_SETTINGS.copy()
            self.fields: dict[str, tk.StringVar] = {}
            self.dry_run = tk.BooleanVar(value=False)
            self.status = tk.StringVar(value='Ready')
            self.config_name = tk.StringVar(value='No YAML configuration loaded')
            self._build()
            self._populate(self.defaults)
            self.root.after(100, self._drain_events)
            self.root.protocol('WM_DELETE_WINDOW', self._close)

        @staticmethod
        def _value_text(value: Any) -> str:
            if isinstance(value, dict) and set(value) == {'linspace'}:
                return ':'.join(map(str, value['linspace']))
            if isinstance(value, (list, tuple)):
                return ','.join(map(str, value))
            return str(value)

        def _build(self) -> None:
            frame = ttk.Frame(self.root, padding=16)
            frame.pack(fill='both', expand=True)
            frame.columnconfigure(1, weight=1)

            ttk.Label(frame, text='Raw dataset generator',
                      font=('TkDefaultFont', 15, 'bold')).grid(
                          row=0, column=0, columnspan=3, sticky='w', pady=(0, 10))

            yaml_row = ttk.Frame(frame)
            yaml_row.grid(row=1, column=0, columnspan=3, sticky='ew', pady=(0, 9))
            self.load_button = ttk.Button(yaml_row, text='Load YAML', command=self._load_yaml)
            self.load_button.pack(side='left')
            self.save_button = ttk.Button(yaml_row, text='Save YAML', command=self._save_yaml)
            self.save_button.pack(side='left', padx=(8, 12))
            ttk.Label(yaml_row, textvariable=self.config_name).pack(side='left', fill='x')

            fields = (
                ('n_probes', 'Number of probes', ''),
                ('setup', 'Setup Python file', 'file'),
                ('u0', 'Left boundary values (u0)', ''),
                ('uL', 'Right boundary values (uL)', ''),
                ('nu0', 'Baseline viscosity (nu0)', ''),
                ('beta', 'Beta function names', ''),
                ('datasets_root', 'Datasets root', 'directory'),
                ('output_dir', 'Output directory', 'directory'),
            )
            self.input_widgets = []
            for row, (key, label, browse) in enumerate(fields, start=2):
                ttk.Label(frame, text=label).grid(row=row, column=0, sticky='w', padx=(0, 12), pady=4)
                self.fields[key] = tk.StringVar()
                entry = ttk.Entry(frame, textvariable=self.fields[key])
                entry.grid(row=row, column=1, sticky='ew', pady=4)
                self.input_widgets.append(entry)
                if browse:
                    button = ttk.Button(frame, text='Browse',
                                        command=lambda k=key: self._browse(k))
                    button.grid(row=row, column=2, padx=(8, 0), pady=4)
                    self.input_widgets.append(button)

            ttk.Label(frame, text='Values: 0,0.5,1   or   0 0.5 1   or   0:1:10 (start:stop:count)',
                      foreground='gray').grid(row=10, column=0, columnspan=3,
                                              sticky='w', pady=(5, 12))

            controls = ttk.Frame(frame)
            controls.grid(row=11, column=0, columnspan=3, sticky='ew')
            self.dry_checkbox = ttk.Checkbutton(controls, text='Dry run (do not write files)',
                                                variable=self.dry_run)
            self.dry_checkbox.pack(side='left')
            self.input_widgets.append(self.dry_checkbox)
            self.run_button = ttk.Button(controls, text='Run', command=self._start)
            self.run_button.pack(side='right')
            self.preview_button = ttk.Button(controls, text='Preview grid',
                                             command=lambda: self._start(preview=True))
            self.preview_button.pack(side='right', padx=(0, 8))

            ttk.Separator(frame).grid(row=12, column=0, columnspan=3,
                                      sticky='ew', pady=12)
            state_row = ttk.Frame(frame)
            state_row.grid(row=13, column=0, columnspan=3, sticky='ew')
            state_row.columnconfigure(0, weight=1)
            ttk.Label(state_row, textvariable=self.status).grid(row=0, column=0, sticky='w')
            self.progress = ttk.Progressbar(state_row, orient='horizontal',
                                            mode='indeterminate', length=210)
            self.progress.grid(row=0, column=1, sticky='e')

            log_top = ttk.Frame(frame)
            log_top.grid(row=14, column=0, columnspan=3, sticky='ew', pady=(12, 4))
            ttk.Label(log_top, text='Execution output').pack(side='left')
            ttk.Button(log_top, text='Save log', command=self._save_log).pack(side='right')
            ttk.Button(log_top, text='Clear', command=self._clear_log).pack(
                side='right', padx=(0, 8))
            self.log = scrolledtext.ScrolledText(frame, wrap='word', height=14,
                                                 font=('Consolas', 10), state='disabled')
            self.log.grid(row=15, column=0, columnspan=3, sticky='nsew')
            frame.rowconfigure(15, weight=1)

        def _populate(self, values: Mapping[str, Any]) -> None:
            for key, var in self.fields.items():
                value = values.get(key)
                var.set(self._value_text(value) if value is not None else '')

        def _browse(self, key: str) -> None:
            if key == 'setup':
                selection = filedialog.askopenfilename(
                    title='Select Python setup file',
                    filetypes=[('Python files', '*.py'), ('All files', '*.*')])
            else:
                selection = filedialog.askdirectory(title='Select directory')
            if selection:
                self.fields[key].set(selection)

        def _load_yaml(self) -> None:
            filename = filedialog.askopenfilename(
                title='Load YAML configuration',
                filetypes=[('YAML files', '*.yaml *.yml'), ('All files', '*.*')])
            if not filename:
                return
            try:
                data = read_yaml(Path(filename))
                values = self.defaults | data
                # resolve YAML paths before editing in the GUI
                for key in ('setup', 'datasets_root'):
                    if key in data:
                        path = Path(data[key]).expanduser()
                        if not path.is_absolute():
                            path = Path(filename).resolve().parent / path
                        values[key] = path.resolve()
                self._populate(values)
                self.config_name.set(filename)
                self.status.set('YAML configuration loaded')
            except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
                messagebox.showerror('Could not load configuration', str(exc))

        def _raw_args(self) -> argparse.Namespace:
            def text(key: str) -> str:
                return self.fields[key].get().strip()

            return argparse.Namespace(
                config=None,
                n_probes=text('n_probes'),
                setup=Path(text('setup')),
                u0=text('u0').split(),
                uL=text('uL').split(),
                nu0=text('nu0').split(),
                beta=text('beta').split(),
                output_dir=Path(text('output_dir')) if text('output_dir') else None,
                datasets_root=Path(text('datasets_root')),
                dry_run=self.dry_run.get(),
            )

        def _validated_settings(self) -> Settings:
            return resolve_settings(self._raw_args())

        def _save_yaml(self) -> None:
            try:
                settings = self._validated_settings()
            except (OSError, ValueError, TypeError) as exc:
                messagebox.showerror('Invalid settings', str(exc))
                return
            filename = filedialog.asksaveasfilename(
                title='Save YAML configuration', defaultextension='.yaml',
                filetypes=[('YAML files', '*.yaml *.yml'), ('All files', '*.*')])
            if not filename:
                return
            def values_for_yaml(key: str):
                spec = self.fields[key].get().strip().split()
                if len(spec) == 1 and ':' in spec[0]:
                    start, stop, count = spec[0].split(':')
                    return {'linspace': [float(start), float(stop), int(count)]}
                return list(getattr(settings, key))

            data = {
                'n_probes': settings.n_probes,
                'setup': str(settings.setup),
                'u0': values_for_yaml('u0'),
                'uL': values_for_yaml('uL'),
                'nu0': values_for_yaml('nu0'),
                'beta': list(settings.beta),
                'datasets_root': str(settings.datasets_root),
            }
            if self.fields['output_dir'].get().strip():
                data['output_dir'] = self.fields['output_dir'].get().strip()
            try:
                with Path(filename).open('w') as file:
                    yaml.safe_dump(data, file, sort_keys=False)
                self.config_name.set(filename)
                self.status.set('YAML configuration saved')
            except OSError as exc:
                messagebox.showerror('Could not save configuration', str(exc))

        def _clear_log(self) -> None:
            self.log.configure(state='normal')
            self.log.delete('1.0', 'end')
            self.log.configure(state='disabled')

        def _save_log(self) -> None:
            filename = filedialog.asksaveasfilename(
                title='Save execution log', defaultextension='.log',
                filetypes=[('Log files', '*.log'), ('Text files', '*.txt'),
                           ('All files', '*.*')])
            if not filename:
                return
            try:
                with Path(filename).open('w') as file:
                    file.write(self.log.get('1.0', 'end-1c'))
            except OSError as exc:
                messagebox.showerror('Could not save log', str(exc))

        def _append(self, text: str) -> None:
            self.log.configure(state='normal')
            self.log.insert('end', text)
            self.log.see('end')
            self.log.configure(state='disabled')

        def _set_busy(self, busy: bool) -> None:
            self.busy = busy
            state = 'disabled' if busy else 'normal'
            for widget in (*self.input_widgets, self.load_button, self.save_button,
                           self.run_button, self.preview_button):
                widget.configure(state=state)
            if busy:
                self.progress.configure(mode='indeterminate')
                self.progress.start(12)
            else:
                self.progress.stop()

        def _start(self, preview: bool = False) -> None:
            if self.busy:
                return
            try:
                settings = self._validated_settings()
            except (OSError, ValueError, TypeError) as exc:
                messagebox.showerror('Invalid settings', str(exc))
                return
            if preview:
                settings = replace(settings, dry_run=True)
            self._set_busy(True)
            self.status.set('Validating setup' if settings.dry_run else 'Running dataset generation')
            self._append('--- New run ---\n')
            Thread(target=self._worker, args=(settings,), daemon=True).start()

        def _worker(self, settings: Settings) -> None:
            writer = QueueWriter(self.events)
            try:
                with redirect_stdout(writer), redirect_stderr(writer):
                    prepared = prepare_run(settings)
                    run_dataset(settings, prepared,
                                progress=lambda current, total:
                                self.events.put(('progress', (current, total))))
            except Exception:
                self.events.put(('error', traceback.format_exc()))
            else:
                self.events.put(('done', 'Dry run complete' if settings.dry_run
                                 else 'Dataset generation complete'))

        def _drain_events(self) -> None:
            try:
                while True:
                    event, value = self.events.get_nowait()
                    if event == 'output':
                        self._append(value)
                    elif event == 'progress':
                        current, total = value
                        self.progress.stop()
                        self.progress.configure(mode='determinate', maximum=max(total, 1),
                                                value=current)
                        self.status.set(f'Completed {current}/{total} datasets')
                    elif event == 'error':
                        self._append(value)
                        self.status.set('Execution failed')
                        self._set_busy(False)
                        messagebox.showerror('Execution failed',
                                             'See the execution output for details')
                    elif event == 'done':
                        self.status.set(value)
                        self._set_busy(False)
            except Empty:
                pass
            self.root.after(100, self._drain_events)

        def _close(self) -> None:
            if self.busy:
                messagebox.showwarning('Generation running',
                                       'Close the window after the current run completes')
            else:
                self.root.destroy()

    RawDatasetGUI(window)
    window.mainloop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argument_parser()
    # --gui must be the only command-line argument, even when other options
    # would ordinarily be allowed together
    options = list(sys.argv[1:] if argv is None else argv)
    if '--gui' in options and options != ['--gui']:
        parser.error('--gui cannot be combined with any other command-line option')
    args = parser.parse_args(options)
    if args.gui:
        try:
            return launch_gui()
        except (ImportError, RuntimeError) as exc:
            parser.error(str(exc))
    try:
        settings = resolve_settings(args)
        prepared = prepare_run(settings)
    except (ValueError, TypeError, OSError, ImportError, AttributeError) as exc:
        parser.error(str(exc))
    return run_dataset(settings, prepared)


if __name__ == '__main__':
    # propagate main()'s return value as the process exit status
    raise SystemExit(main())
