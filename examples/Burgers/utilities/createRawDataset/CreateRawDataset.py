#!/usr/bin/env python3
'''Generate Burgers raw datasets from CLI arguments and/or YAML.

Examples
--------
python CreateRawDataset.py --config raw_dataset.yaml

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
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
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
    defaults: dict[str, Any] = {
        'n_probes': 40,
        'setup': '../../setup_Burgers/BCDirichlet_steady_nu_u.py',
        'u0': {'linspace': [0, 1, 10]},
        'uL': {'linspace': [0, 1, 10]},
        'nu0': [0.01],
        'beta': ['monotonic_increase'],
        'datasets_root': 'datasets',
    }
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
             steady: bool, n_x: int, n_t: int, total: int) -> None:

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

    elapsed = timer() - started
    print()
    print(f'Dataset creation time: {elapsed:.3f} s ({timedelta(seconds=elapsed)})')


def main(argv: list[str] | None = None) -> int:
    parser = argument_parser()
    args = parser.parse_args(argv)
    try:
        settings = resolve_settings(args)
        cfg = load_setup(settings.setup)
        steady, n_x, n_t = validate_setup(cfg)
        betas = available_beta_functions(cfg)
        unknown = set(settings.beta) - set(betas)
        if unknown:
            raise ValueError(
                'Unknown beta function(s): ' + ', '.join(sorted(unknown)) +
                '. Available: ' + ', '.join(sorted(betas))
            )
        # serialize functions defined in the user-selected setup by value;
        # this avoids referencing an unimportable dynamic module name
        cloudpickle.register_pickle_by_value(cfg)
    except (ValueError, TypeError, OSError, ImportError, AttributeError) as exc:
        parser.error(str(exc))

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
    generate(settings, cfg, betas, steady, n_x, n_t, total)
    return 0


if __name__ == '__main__':
    # propagate main()'s return value as the process exit status
    raise SystemExit(main())
