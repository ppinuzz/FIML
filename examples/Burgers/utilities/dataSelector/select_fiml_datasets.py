#!/usr/bin/env python3
"""Interactive FIML dataset selector.

Terminal:
    python select_fiml_datasets.py input_file.h5
    python select_fiml_datasets.py path/to/dataset_folder/ --output-dir results

Spyder:
    Open THIS FILE in the editor, press Run (F5). With no command-line
    arguments, a file selection dialog opens automatically. Alternatively,
    edit SPYDER_INPUTS below to bypass the dialog.

WARNING: never open untrusted pickle files (loading pickle executes code).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import os
import tkinter as tk
from tkinter import filedialog, messagebox

# Spyder may execute this file with a different working directory.
# Import the private implementation from alongside this launcher.
LAUNCHER_DIR = Path(__file__).resolve().parent
if str(LAUNCHER_DIR) not in sys.path:
    sys.path.insert(0, str(LAUNCHER_DIR))

from selector.selector_core import expand_paths, load_sources
from selector.selector_gui import SelectorWindow
from selector.logging_utils import setup_logging, resolve_output_dir

# Optional: set these to absolute paths to open them directly with Spyder Run.
# Leave empty to use the file selection dialog.
SPYDER_INPUTS: list[str] = []
# Optional root folder containing both fiml/ and examples/Burgers/burgers.py.
SPYDER_PROJECT_ROOT: str | None = None

LOG = logging.getLogger("selector")


def setup_project_imports(root: Path | None, inputs: list[Path]) -> None:
    """Expose real FIML and Burgers modules needed to unpickle FI objects."""
    candidates = []
    if root is not None:
        candidates.append(root)
    if os.getenv("FIML_PROJECT_ROOT"):
        candidates.append(Path(os.environ["FIML_PROJECT_ROOT"]))
    # Find installation automatically when running from inside the FIML tree.
    for location in (Path.cwd(), Path(__file__).resolve(), *inputs):
        candidates.extend((location if location.is_dir() else location.parent).parents)
        candidates.append(location if location.is_dir() else location.parent)
    seen = set()
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "fiml" / "objects.py").is_file():
            # Put Burgers first so 'import burgers' finds the solver module.
            for path in (candidate, candidate / "examples" / "Burgers"):
                if path.is_dir() and str(path) not in sys.path:
                    sys.path.insert(0, str(path))
            LOG.info("Using FIML project root: %s", candidate)
            return
    if root is not None:
        LOG.warning("Specified FIML root %s does not contain fiml/objects.py", root)
    else:
        LOG.info("No local FIML source tree detected; using modules from the active environment")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Interactive beta vs data FIML dataset selector")
    parser.add_argument("inputs", nargs="*", help="One or more .h5/.hdf5/.pkl/.pickle files or folders (opens file dialog if omitted)")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path.cwd() / "selected_datasets",
                        help="Initial output folder shown in the GUI (editable; default: ./selected_datasets)")
    parser.add_argument("--x-key", default=None, help="Name of x/data array (default: u, data, features, ...)")
    parser.add_argument("--y-key", default=None, help="Name of beta array (default: beta, correction, labels)")
    parser.add_argument("--dataset-field", default=None, help="Attribute/key holding a serialized Python dataset collection")
    parser.add_argument("--snapshot", default="all", metavar="N|all",
                        help="For FIML: 'all' plots every time instant (default), or use -1 for final time")
    parser.add_argument("--project-root", type=Path, default=None,
                        help="Path containing fiml/ and examples/Burgers/ (needed if modules are not installed)")
    parser.add_argument("--exporter", default=None, metavar="MODULE:FUNCTION",
                        help="Project-specific selected dataset writer; function(sources, selected_uids, output_path)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        # We construct FigureCanvasTkAgg directly; no pyplot/inline backend needed.
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"Tk GUI unavailable: {exc}", file=sys.stderr)
        return 1
    root.withdraw()
    output_dir = resolve_output_dir(str(args.output_dir))
    session_log = setup_logging()
    messages = session_log.messages
    log_file = session_log.file_path
    LOG.info("Working directory: %s", Path.cwd())
    if args.inputs:
        files = expand_paths(args.inputs)
    elif SPYDER_INPUTS:
        files = expand_paths(SPYDER_INPUTS)
    else:
        paths = filedialog.askopenfilenames(parent=root, title="Choose FIML dataset files",
                                            filetypes=[("FIML datasets", "*.h5 *.hdf5 *.pkl *.pickle"),
                                                       ("All files", "*.*")])
        files = expand_paths(paths)
    if not files:
        LOG.warning("No input files chosen")
        session_log.finalize_to(output_dir)
        root.destroy()
        return 1
    LOG.info("Opening %d input file(s)", len(files))
    setup_project_imports(args.project_root or
                          (Path(SPYDER_PROJECT_ROOT) if SPYDER_PROJECT_ROOT else None), files)
    try:
        snapshot = None if args.snapshot.lower() == "all" else int(args.snapshot)
    except ValueError:
        LOG.error("Invalid --snapshot %r: use 'all' or a Python integer", args.snapshot)
        messagebox.showerror("Invalid snapshot", "Use --snapshot all or an integer", parent=root)
        session_log.finalize_to(output_dir)
        root.destroy()
        return 2
    sources = load_sources(files, x_key=args.x_key, y_key=args.y_key,
                           dataset_field=args.dataset_field, snapshot=snapshot)
    if not sources:
        messagebox.showerror("No readable datasets", "No readable data/beta datasets were found.\n\nSee: " + str(output_dir / log_file.name), parent=root)
        session_log.finalize_to(output_dir)
        root.destroy()
        return 1
    app = SelectorWindow(root, sources, output_dir=output_dir,
                         log_queue=messages, exporter=args.exporter,
                         session_log=session_log)
    root.deiconify()
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
