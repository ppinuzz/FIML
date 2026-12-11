#!/usr/bin/env python3
'''Create a FIML dataset from a collection of Burgers raw cases.'''

import argparse
import importlib
import re
import sys
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from timeit import default_timer as timer
from typing import Callable

import cloudpickle
import h5py
import jax
jax.config.update('jax_enable_x64', True)
import numpy as np
import yaml

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk
except ImportError:
    tk = None


DEFAULT_DATASET_DIR = Path('./datasets/BCDirichlet_steady_nu_u/raw_beta_monotonic_increase')
DEFAULT_PACKAGE_DIR = Path(r'C:\Andrea\Dottorato\FIML\examples\Burgers')
COMPRESSION_OPTIONS = {'shuffle': True, 'compression': 'gzip', 'compression_opts': 9}

# permit integer, decimal, and scientific-notation values in case directory names
NUMBER = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
CASE_PATTERN = re.compile(
    rf'^u0(?P<u0>{NUMBER})_uL(?P<uL>{NUMBER})_nu0(?P<nu>{NUMBER})_(?P<name>.+)$'
)


@dataclass(frozen=True)
class CaseFailure:
    case_name: str
    u0: float
    uL: float
    nu0: float
    name: str
    error: str


@dataclass(frozen=True)
class RunSummary:
    output_file: Path
    total_cases: int
    successful_cases: int
    failed_cases: tuple[CaseFailure, ...]
    skipped_directories: int
    elapsed_seconds: float


def _resolve_paths(dataset_dir, output_dir, setup_file, output_file):
    dataset_dir = Path(dataset_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve() if output_dir else (
        dataset_dir.parent / 'FIML_beta_monotonic_increase'
    )
    setup_file = Path(setup_file).expanduser().resolve() if setup_file else output_dir / 'setup.yaml'
    output_file = Path(output_file).expanduser().resolve() if output_file else output_dir / 'FIML_dataset.h5'
    return dataset_dir, output_dir, setup_file, output_file


def _load_backend(package_dir):
    if package_dir:
        package_path = Path(package_dir).expanduser().resolve()
        if not package_path.is_dir():
            raise NotADirectoryError(f'FIML package directory does not exist: {package_path}')
        if str(package_path) not in sys.path:
            sys.path.insert(0, str(package_path))
    elif DEFAULT_PACKAGE_DIR.is_dir() and str(DEFAULT_PACKAGE_DIR) not in sys.path:
        # preserve the original project path as a fallback for existing installations
        sys.path.append(str(DEFAULT_PACKAGE_DIR))

    # load MAIN only after its search path is configured
    try:
        return importlib.import_module('MAIN')
    except ModuleNotFoundError as exc:
        if exc.name == 'MAIN':
            raise ModuleNotFoundError(
                'Cannot import MAIN; use --package-dir or provide an importable MAIN module'
            ) from exc
        raise


def _read_template(setup_file):
    if not setup_file.is_file():
        raise FileNotFoundError(f'Setup YAML not found: {setup_file}')

    with setup_file.open('r') as file:
        setup = yaml.safe_load(file)

    if not isinstance(setup, dict) or not isinstance(setup.get('field_inversion'), dict):
        raise ValueError('Setup YAML must contain a field_inversion mapping')

    template = setup['field_inversion']
    files = template.get('files')
    if not isinstance(files, dict):
        raise ValueError('field_inversion must contain a files mapping')
    for key in ('data', 'solution'):
        if not isinstance(files.get(key), str) or not files[key].strip():
            raise ValueError(f'field_inversion.files.{key} must be a nonempty path string')
    return template


def main(
    dataset_dir=DEFAULT_DATASET_DIR,
    output_dir=None,
    setup_file=None,
    output_file=None,
    package_dir=None,
    *,
    overwrite=False,
    progress: Callable[[str], None] = print,
) -> RunSummary:
    '''Generate the HDF5 archive; callable from Python, the CLI, or the GUI.

    Each dataset contains a pickled FIML object as a uint8 array. Loading objects
    from this archive requires trusted data, since unpickling executes code.
    '''
    dataset_dir, output_dir, setup_file, output_file = _resolve_paths(
        dataset_dir, output_dir, setup_file, output_file
    )

    if not dataset_dir.is_dir():
        raise NotADirectoryError(f'Raw dataset directory not found: {dataset_dir}')
    if setup_file == output_file:
        raise ValueError('Setup file and HDF5 output file must be different')
    if output_file.exists() and not overwrite:
        raise FileExistsError(f'Output already exists: {output_file}; use --overwrite to replace it')

    input_template = _read_template(setup_file)
    all_directories = sorted((path for path in dataset_dir.iterdir() if path.is_dir()), key=lambda p: p.name)
    case_dirs = [path for path in all_directories if CASE_PATTERN.fullmatch(path.name)]
    skipped = len(all_directories) - len(case_dirs)
    if not case_dirs:
        raise ValueError(f'No valid raw case directories found in {dataset_dir}')

    backend = _load_backend(package_dir)
    if not callable(getattr(backend, 'main', None)):
        raise AttributeError('The MAIN module has no callable main function')

    progress(f'Found {len(case_dirs)} raw case directories ({skipped} directories skipped)')
    failed = []
    successful = 0
    start = timer()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # write to a temporary file so an interrupted run does not replace the archive
    with tempfile.NamedTemporaryFile(prefix='.fiml_', suffix='.h5', dir=output_file.parent, delete=False) as temp:
        temporary_file = Path(temp.name)

    try:
        with h5py.File(temporary_file, 'w') as out_file:
            for index, case_dir in enumerate(case_dirs, 1):
                match = CASE_PATTERN.fullmatch(case_dir.name)
                u0 = float(match.group('u0'))
                uL = float(match.group('uL'))
                nu0 = float(match.group('nu'))
                name = match.group('name')
                progress(f'Case {index}/{len(case_dirs)}: u0={u0}, uL={uL}, nu0={nu0}, beta={name}')

                try:
                    input_data = deepcopy(input_template)
                    input_data['files']['data'] = str((case_dir / input_data['files']['data']).resolve())
                    input_data['files']['solution'] = str((case_dir / input_data['files']['solution']).resolve())
                    input_data['files']['output_dir'] = str(output_dir / case_dir.name)

                    fiml_obj = backend.main(field_inv_data=input_data)
                    payload = np.frombuffer(cloudpickle.dumps(fiml_obj), dtype=np.uint8)
                    out_file.create_dataset(case_dir.name, data=payload, **COMPRESSION_OPTIONS)
                except Exception as exc:
                    failure = CaseFailure(case_dir.name, u0, uL, nu0, name, f'{type(exc).__name__}: {exc}')
                    failed.append(failure)
                    progress(f'FAILED RUN: {failure.case_name}: {failure.error}')
                else:
                    successful += 1

        if output_file.exists() and not overwrite:
            raise FileExistsError(f'Output already exists: {output_file}; use --overwrite to replace it')
        temporary_file.replace(output_file)
    finally:
        temporary_file.unlink(missing_ok=True)

    elapsed = timer() - start
    progress(f'Database creation time: {elapsed:.2f} s ({timedelta(seconds=elapsed)})')
    progress(f'Successful cases: {successful}/{len(case_dirs)}')
    if failed:
        progress('FAILED SIMULATIONS: u0, uL, nu0, name')
        for failure in failed:
            progress(f'{failure.u0}, {failure.uL}, {failure.nu0}, {failure.name}: {failure.error}')
    progress(f'Dataset saved to: {output_file}')

    return RunSummary(output_file, len(case_dirs), successful, tuple(failed), skipped, elapsed)


def run_gui():
    '''Open a Tkinter GUI that invokes the same main function as the CLI.'''
    if tk is None:
        raise RuntimeError('Tkinter is not installed; use the CLI instead')

    root = tk.Tk()
    root.title('Create FIML dataset')
    root.geometry('920x630')
    root.minsize(720, 490)

    default_output_dir = DEFAULT_DATASET_DIR.parent / 'FIML_beta_monotonic_increase'
    values = {
        'dataset_dir': tk.StringVar(value=str(DEFAULT_DATASET_DIR)),
        'output_dir': tk.StringVar(value=str(default_output_dir)),
        'setup_file': tk.StringVar(value=str(default_output_dir / 'setup.yaml')),
        'output_file': tk.StringVar(value=str(default_output_dir / 'FIML_dataset.h5')),
        'package_dir': tk.StringVar(value=str(DEFAULT_PACKAGE_DIR) if DEFAULT_PACKAGE_DIR.is_dir() else ''),
    }
    events = Queue()
    state = {'running': False}
    status = tk.StringVar(value='Ready')

    # keep dependent paths in sync until the user edits them independently
    previous_paths = {'dataset_dir': values['dataset_dir'].get(), 'output_dir': values['output_dir'].get()}

    def on_output_dir_changed(*_):
        old = Path(previous_paths['output_dir'])
        new = Path(values['output_dir'].get())
        for key, filename in (('setup_file', 'setup.yaml'), ('output_file', 'FIML_dataset.h5')):
            if values[key].get() == str(old / filename):
                values[key].set(str(new / filename))
        previous_paths['output_dir'] = values['output_dir'].get()

    def on_dataset_dir_changed(*_):
        old = Path(previous_paths['dataset_dir'])
        new = Path(values['dataset_dir'].get())
        if values['output_dir'].get() == str(old.parent / 'FIML_beta_monotonic_increase'):
            values['output_dir'].set(str(new.parent / 'FIML_beta_monotonic_increase'))
        previous_paths['dataset_dir'] = values['dataset_dir'].get()

    values['output_dir'].trace_add('write', on_output_dir_changed)
    values['dataset_dir'].trace_add('write', on_dataset_dir_changed)

    content = ttk.Frame(root, padding=12)
    content.pack(fill='both', expand=True)
    content.columnconfigure(1, weight=1)
    content.rowconfigure(7, weight=1)

    fields = (
        ('dataset_dir', 'Raw dataset directory', 'directory'),
        ('output_dir', 'FIML output directory', 'directory'),
        ('setup_file', 'Setup YAML', 'file'),
        ('output_file', 'HDF5 dataset file', 'save'),
        ('package_dir', 'FIML package directory (optional)', 'directory'),
    )

    def browse(variable, kind):
        path = variable.get().strip()
        if kind == 'directory':
            selected = filedialog.askdirectory(parent=root, initialdir=path if Path(path).is_dir() else '.')
        elif kind == 'save':
            selected = filedialog.asksaveasfilename(
                parent=root,
                initialfile=Path(path).name,
                initialdir=str(Path(path).parent),
                defaultextension='.h5',
                filetypes=[('HDF5 files', '*.h5'), ('All files', '*.*')],
            )
        else:
            selected = filedialog.askopenfilename(
                parent=root,
                initialdir=str(Path(path).parent),
                filetypes=[('YAML files', '*.yaml *.yml'), ('All files', '*.*')],
            )
        if selected:
            variable.set(selected)

    for row, (key, title, kind) in enumerate(fields):
        ttk.Label(content, text=title).grid(row=row, column=0, sticky='w', padx=(0, 10), pady=5)
        ttk.Entry(content, textvariable=values[key]).grid(row=row, column=1, sticky='ew', pady=5)
        ttk.Button(content, text='Browse', command=lambda k=key, t=kind: browse(values[k], t)).grid(
            row=row, column=2, padx=(8, 0), pady=5
        )

    controls = ttk.Frame(content)
    controls.grid(row=5, column=0, columnspan=3, sticky='ew', pady=(8, 6))
    start_button = ttk.Button(controls, text='Create dataset')
    start_button.pack(side='left')
    activity = ttk.Progressbar(controls, mode='indeterminate', length=170)
    activity.pack(side='left', padx=12)
    ttk.Label(controls, textvariable=status).pack(side='left')

    ttk.Label(content, text='Progress and errors').grid(row=6, column=0, columnspan=3, sticky='w')
    output = scrolledtext.ScrolledText(content, state='disabled', height=15, wrap='word')
    output.grid(row=7, column=0, columnspan=3, sticky='nsew', pady=(6, 0))

    def write_log(message):
        output.configure(state='normal')
        output.insert('end', f'{message}\n')
        output.see('end')
        output.configure(state='disabled')

    def poll_events():
        try:
            while True:
                kind, value = events.get_nowait()
                if kind == 'log':
                    write_log(value)
                else:
                    state['running'] = False
                    start_button.configure(state='normal')
                    activity.stop()
                    if kind == 'error':
                        status.set('Failed')
                        write_log(f'ERROR: {value}')
                        messagebox.showerror('Dataset creation failed', value, parent=root)
                    else:
                        status.set('Completed')
                        if value.failed_cases:
                            messagebox.showwarning(
                                'Completed with failures',
                                f'Created {value.successful_cases}/{value.total_cases} cases\n'
                                f'See the progress log for {len(value.failed_cases)} failures',
                                parent=root,
                            )
                        else:
                            messagebox.showinfo('Completed', f'Dataset saved to {value.output_file}', parent=root)
        except Empty:
            pass
        if state['running']:
            root.after(100, poll_events)

    def start_run():
        arguments = {key: value.get().strip() for key, value in values.items()}
        if any(not arguments[key] for key in ('dataset_dir', 'output_dir', 'setup_file', 'output_file')):
            messagebox.showerror('Missing path', 'Fill in all required paths', parent=root)
            return

        destination = Path(arguments['output_file']).expanduser()
        overwrite = destination.is_file()
        if overwrite and not messagebox.askyesno(
            'Replace existing file', f'Overwrite existing dataset?\n{destination}', parent=root
        ):
            return

        state['running'] = True
        start_button.configure(state='disabled')
        status.set('Running')
        activity.start(10)
        write_log('Starting dataset creation')

        def worker():
            try:
                result = main(
                    dataset_dir=arguments['dataset_dir'],
                    output_dir=arguments['output_dir'],
                    setup_file=arguments['setup_file'],
                    output_file=arguments['output_file'],
                    package_dir=arguments['package_dir'] or None,
                    overwrite=overwrite,
                    progress=lambda text: events.put(('log', text)),
                )
            except Exception as exc:
                events.put(('error', f'{type(exc).__name__}: {exc}'))
            else:
                events.put(('done', result))

        Thread(target=worker, daemon=True).start()
        root.after(100, poll_events)

    def on_close():
        if state['running']:
            messagebox.showwarning('Dataset creation running', 'Finish the current run before closing', parent=root)
        else:
            root.destroy()

    start_button.configure(command=start_run)
    root.protocol('WM_DELETE_WINDOW', on_close)
    root.mainloop()


def cli(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='Create a FIML dataset from raw Burgers cases',
        allow_abbrev=False,
    )
    parser.add_argument('--gui', action='store_true', help='open the graphical user interface')
    parser.add_argument('--dataset-dir', type=Path, help='directory containing raw case directories')
    parser.add_argument('--output-dir', type=Path, help='directory for FIML case outputs')
    parser.add_argument('--setup-file', type=Path, help='path to the FIML setup YAML file')
    parser.add_argument('--output-file', type=Path, help='path to the HDF5 dataset archive')
    parser.add_argument('--package-dir', type=Path, help='directory containing the MAIN module')
    parser.add_argument('--overwrite', action='store_true', help='replace an existing HDF5 archive')
    args = parser.parse_args(argv)

    if args.gui:
        if any(
            getattr(args, key) is not None
            for key in ('dataset_dir', 'output_dir', 'setup_file', 'output_file', 'package_dir')
        ) or args.overwrite:
            parser.error('--gui cannot be combined with any other option')
        try:
            run_gui()
        except (RuntimeError, tk.TclError if tk is not None else RuntimeError) as exc:
            parser.exit(1, f'ERROR: {exc}\n')
        return 0

    try:
        result = main(
            dataset_dir=args.dataset_dir or DEFAULT_DATASET_DIR,
            output_dir=args.output_dir,
            setup_file=args.setup_file,
            output_file=args.output_file,
            package_dir=args.package_dir,
            overwrite=args.overwrite,
        )
    except (OSError, ValueError, ImportError, AttributeError, yaml.YAMLError) as exc:
        parser.exit(1, f'ERROR: {exc}\n')
    return 1 if result.failed_cases else 0


if __name__ == '__main__':
    sys.exit(cli())
