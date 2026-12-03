# FIML dataset selector — native `CreateFIMLdataset.py` format

This utility opens an interactive **Matplotlib/Tkinter** window for choosing
which field-inversion cases should be retained for machine learning. It was
updated using the real FIML sources (`CreateFIMLdataset.py`, `objects.py`,
`fiml.py`, and `auxiliaries.py`) and the 15-case `FIML_dataset.h5` sample.

## Crucial: how FIML stores a training dataset

`CreateFIMLdataset.py` constructs one complete
`fiml.objects.FieldInversionObject` for each Burgers case, serializes it with
`cloudpickle`, and stores the serialized bytes as a **root-level `uint8`
HDF5 dataset**. For example:

```text
FIML_dataset.h5
  u00.0_uL1.0_nu00.001_cubic                 uint8[...] (pickled FI object)
  u00.0_uL1.0_nu00.001_downward_parabola     uint8[...] (pickled FI object)
  u00.0_uL1.0_nu00.001_oscillating           uint8[...] (pickled FI object)
  ...
```

This is **not** an HDF5 file of numerical `u` and `beta` groups. The selector
recognizes native FIML HDF5 archives and unpickles cases **for plotting only**:

```python
FI = cloudpickle.loads(bytes(h5[case_name][()]))
MAP = FI.MAP
u = MAP.solution.ravel(order="C")   # solution has shape (Nt, Nx)
beta = MAP.beta.ravel(order="F")    # beta has shape (Nx, Nt)
```

This exactly matches `fiml.prepare_training_data()` in the supplied code,
which trains on MAP solutions, not `exp_data.solution` or posterior means.
Data points are sorted by `u` *only for drawing a line*: the source archive is
never sorted or modified. Invalid (NaN/Inf) pairs are omitted from the
visualization, but remain unchanged in an exported FI object.

**Export:** when exporting a native FIML selection, it **copies the original
selected HDF5 datasets**, preserving the complete pickled FI objects and case
IDs. There is no re-pickling or mutation of their contents. The generated
`.h5` file retains the exact root-level structure that
`fiml.auxiliaries._read_machine_learning_input()` expects.

For one or more native FIML archives, export is machine-learning reader
compatible, provided **selected case names are unique**. Duplicate names from
multiple files are rejected rather than silently overwritten. Outputs cannot
overwrite any input file. You can select only cases that can be deserialized
and plotted; failures appear in the logs.

## Dependencies

Run in **your FIML Conda/Python environment** so the original `fiml` and
`burgers` modules and their dependencies (e.g. JAX, SciPy, Optax) are available.
To install the selector's additional packages:

```bash
python -m pip install -r requirements.txt
```

Tkinter may need an OS package on Linux (`python3-tk`). Use Python 3.10+.

**Security:** `cloudpickle.loads()` can execute arbitrary Python code. Open
only trusted FIML dataset archives. The program does not download or execute
source code from the network.

## Run from a terminal

From the extracted utility directory:

```bash
# Normal use: all time points, like FIML GP training
python select_fiml_datasets.py "path/to/FIML_dataset.h5"

# Use the last time instant only for the plot
python select_fiml_datasets.py "path/to/FIML_dataset.h5" --snapshot -1

# Explicitly identify your project modules (useful on Windows)
python select_fiml_datasets.py "path/to/FIML_dataset.h5" \
       --project-root "C:/Andrea/Dottorato/FIML" --output-dir "path/to/results"

# Select from multiple native archives; case IDs must be unique for export
python select_fiml_datasets.py train1.h5 train2.h5

python select_fiml_datasets.py --help
```

The `--output-dir` flag sets the **initial value** of the editable directory
entry in the window. Without it, the entry starts at `./selected_datasets`,
relative to the process working directory. You can change that path in the
GUI before saving, without restarting the program. Both absolute and relative
folder paths are accepted; nonexistent directories are created automatically.
The default avoids placing output files alongside the launcher.


The utility searches for a `fiml/objects.py` folder in parent directories of
the dataset, the current working directory, and the launcher. If needed,
`--project-root` adds both `<root>` and `<root>/examples/Burgers` to the Python
module search path. You can also set `FIML_PROJECT_ROOT` in your environment.

## Run from Spyder (F5)

Open **`select_fiml_datasets.py`** in Spyder and press **Run (F5)**. With no
input argument, a file picker opens. You can alternatively edit these values
at the top of the script:

```python
SPYDER_INPUTS = [r"C:\Andrea\Dottorato\FIML\examples\Burgers\datasets\BCDirichlet_steady_nu_u\FIML\FIML_dataset.h5"]
SPYDER_PROJECT_ROOT = r"C:\Andrea\Dottorato\FIML"
```

Run Spyder using the **same Python environment** as the project. This is a
separate Tk window (with its own Matplotlib canvas), independent of whether
Spyder uses the inline or Qt Matplotlib backend.

## Interface

**Left**: Matplotlib plot of `beta` versus MAP `u`, one coloured curve per
case, with navigation/zoom toolbar. All cases start visible.

**Top right**: Scrollable checkbox panel. The colour swatch beside each
checkbox matches its plotted line. Selected cases have a visible tick and a
coloured label; deselected cases have an empty white box and a grey label.
The colour swatch remains visible for identification even when the line is
hidden. Use the checkboxes, **Select all**, or **Select none** to control
visibility. An **Autoscale** checkbox optionally updates the axes to match
the visible curves.

**Right, save panel**: Enter an **Output directory** (or choose it with
**Browse...**). This is an editable text field, like the YAML and dataset
filename fields. When you click **Write selected datasets**, the directory is
created (including missing parent folders) and the YAML and optional filtered
HDF5 file are saved **inside that directory**. Filenames must be names, not
separate paths. Enter the YAML filename, and optionally tick **Also write
selected dataset object** and provide its HDF5 filename. Overwriting an
existing output file requires confirmation. The input archive cannot be
overwritten.

**Bottom right**: Read-only scrolling console for case loading, user actions,
saves and errors. A temporary log records the same messages while the window
is open. **On closing the window**, the complete log is copied to the directory
currently in the Output directory entry. This happens even if you did not
press the save button. The log filename is `selector_YYYYMMDD_HHMMSS_ffffff.log`
(for example `selector_20261202_114800_123456.log`), using the run's initial
date/time. The logger prints **only message text** to the terminal, GUI console,
and saved log (no time prefix and no `INFO`/`WARNING` prefix). If the selected
folder is invalid or unwritable at close, the GUI stays open and offers you
another chance to edit the directory. No output files are written inside the
launcher directory unless you explicitly choose it as the output directory.

## YAML output

The YAML contains **exact original case IDs**, not source-qualified display
labels:

```yaml
selected_datasets:
- u00.0_uL1.0_nu00.001_cubic
- u00.0_uL1.0_nu00.001_monotonic_increase
```

The file is a *selection manifest*, not a direct replacement for your machine
learning input configuration. To train only on these cases, enable the HDF5
export and pass its path in the existing MachineLearning configuration:

```yaml
machine_learning:
  files:
    training_data: path/to/selected_dataset.h5
    # other existing configuration fields here
```

The ML reader currently does not consult the selection manifest itself.

## Other supported inputs

The previous generic selector formats are still supported: HDF5 groups with
numerical `u` and `beta` fields, single or grouped Python `.pkl`/`.pickle`
objects, and flat `u`/`beta` tables with case-ID fields. Use `--x-key`,
`--y-key`, `--dataset-field` for nonstandard naming. When multiple **generic**
HDF5 files are supplied, the legacy exporter writes a portable HDF5 bundle,
which is **not** compatible with your native FIML machine-learning reader.
The utility disallows mixing native and generic HDF5 archives in a single
export.

The included `fiml_selector/demo_fiml_data.h5` is a **generic numerical demo**,
not a native `FieldInversionObject` archive.

## Validation

Tests in `tests/` exercise exact `(Nt,Nx)` versus `(Nx,Nt)` pairing; both
all-time and one-time plotting; preservation of the complete serialized
payload and HDF5 compression; merged native archives; duplicate-case
rejection; and generic HDF5/pickle compatibility.

```bash
python -m pytest -q fiml_selector/tests
```

A structural check confirms that the supplied real archive has 15 root-level,
`uint8`-encoded pickle datasets. Deserializing those *original* objects
requires the real FIML/Burgers project dependencies, which must be present
in the active environment.

## Source directory layout

The only top-level **Python launcher** is `select_fiml_datasets.py`:

```text
fiml_dataset_selector/
  select_fiml_datasets.py       # the only script to run (terminal or Spyder F5)
  requirements.txt
  README.md
  fiml_selector/               # internal implementation: no need to run these
    __init__.py
    selector_gui.py
    selector_core.py
    native_fiml.py
    logging_utils.py
    make_demo_dataset.py
    demo_fiml_data.h5
    tests/
```

Keep the `fiml_selector/` directory next to `select_fiml_datasets.py`.
The internal Python files are imported as a package; no installation of the
package itself is required. After editing only the launcher settings in Spyder,
press F5 as usual.
