"""Make an example dataset.h5 for trying the GUI without a FIML run."""
from pathlib import Path
import h5py
import numpy as np


def main():
    path = Path(__file__).with_name("demo_fiml_data.h5")
    x = np.linspace(-2.0, 2.0, 90)
    with h5py.File(path, "w") as h5:
        h5.attrs["description"] = "Illustrative synthetic beta(u) curves"
        for k in range(10):
            run = h5.create_group(f"simulations/BC_{k:02d}")
            run.attrs["parameter"] = float(k)
            run.create_dataset("u", data=x)
            run.create_dataset("beta", data=1.0 + 0.25 * np.tanh((x - 0.12 * k) * 2) + 0.025 * k * np.sin(2 * x))
            run.create_dataset("C_beta", data=0.02 * np.eye(len(x)))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
