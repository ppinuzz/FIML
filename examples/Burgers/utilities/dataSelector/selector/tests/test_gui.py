"""Check that coloured dataset controls have visually distinct toggle states."""
from pathlib import Path
from queue import SimpleQueue
import sys
import tkinter as tk

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fiml_selector.selector_core import Curve, Source
from fiml_selector.selector_gui import SelectorWindow


def test_checkbox_selection_visuals(tmp_path):
    root = tk.Tk()
    root.withdraw()
    try:
        curves = [Curve(uid="a", name="a", display_name="case_a", source=tmp_path / "in.h5",
                        token="a", x=np.array([0., 1.]), y=np.array([1., 2.])),
                  Curve(uid="b", name="b", display_name="case_b", source=tmp_path / "in.h5",
                        token="b", x=np.array([0., 1.]), y=np.array([2., 3.]))]
        src = Source(path=tmp_path / "in.h5", kind="hdf5", curves=curves)
        app = SelectorWindow(root, [src], output_dir=tmp_path,
                             log_queue=SimpleQueue())
        assert app.checks["a"].get() is True
        assert app.lines["a"].get_visible() is True
        assert app.check_widgets["a"].cget("selectcolor") == "white"
        assert app.check_widgets["a"].cget("fg") == app.check_colors["a"]
        assert app.check_swatches["a"].cget("bg") == app.check_colors["a"]

        # Real Tk toggle command, including the user-triggered checkbox path.
        app.check_widgets["a"].invoke()
        assert app.checks["a"].get() is False
        assert app.lines["a"].get_visible() is False
        assert app.check_widgets["a"].cget("fg") == "#777777"
        assert app.check_widgets["a"].cget("selectcolor") == "white"
        assert app.check_swatches["a"].cget("bg") == app.check_colors["a"]
        assert app.selection_label.get() == "1 / 2 selected"

        app.check_widgets["a"].invoke()
        assert app.checks["a"].get() is True
        assert app.lines["a"].get_visible() is True
        assert app.check_widgets["a"].cget("fg") == app.check_colors["a"]

        app._set_all(False)
        assert all(not c.get() for c in app.checks.values())
        assert all(not line.get_visible() for line in app.lines.values())
        assert all(w.cget("fg") == "#777777" for w in app.check_widgets.values())
        assert app.selection_label.get() == "0 / 2 selected"

        app._set_all(True)
        assert all(c.get() for c in app.checks.values())
        assert all(line.get_visible() for line in app.lines.values())
        assert all(app.check_widgets[k].cget("fg") == app.check_colors[k]
                   for k in app.check_widgets)
        assert app.selection_label.get() == "2 / 2 selected"
    finally:
        root.destroy()
