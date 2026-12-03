"""Tkinter front end for interactively selecting FIML datasets."""
from __future__ import annotations

import logging
import queue
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk, scrolledtext

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.colors import to_rgb
import numpy as np

from .selector_core import (Source, default_object_suffix, resolve_output,
                           save_selected_object, save_selection_yaml)
from .logging_utils import SessionLog, resolve_output_dir

LOG = logging.getLogger("fiml_selector")


class SelectorWindow:
    def __init__(self, root: tk.Tk, sources: list[Source], *, output_dir: Path,
                 log_queue: queue.SimpleQueue[str], exporter: str | None = None,
                 session_log: SessionLog | None = None):
        self.root = root
        self.sources = sources
        self.curves = [curve for src in sources for curve in src.curves]
        self.output_dir = Path(output_dir)  # initial default from CLI
        self.output_dir_var = tk.StringVar(value=str(self.output_dir))
        self.session_log = session_log
        self.log_queue = log_queue
        self.exporter = exporter
        self.lines: dict[str, object] = {}
        self.checks: dict[str, tk.BooleanVar] = {}
        self.check_widgets: dict[str, tk.Checkbutton] = {}
        self.check_colors: dict[str, str] = {}
        self.check_swatches: dict[str, tk.Label] = {}
        self.auto_scale = tk.BooleanVar(value=False)
        self.save_object = tk.BooleanVar(value=False)
        self.yaml_filename = tk.StringVar(value="selected_datasets.yaml")
        self.object_filename = tk.StringVar(value="selected_dataset" + default_object_suffix(sources))
        self.selection_label = tk.StringVar()

        self.root.title("FIML dataset selector | beta vs data")
        self.root.geometry("1320x810")
        self.root.minsize(900, 580)
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)

        sash = ttk.PanedWindow(root, orient="horizontal")
        sash.grid(row=0, column=0, sticky="nsew")
        plot_side = ttk.Frame(sash, padding=6)
        right = ttk.Frame(sash, padding=8)
        sash.add(plot_side, weight=4)
        sash.add(right, weight=2)
        plot_side.rowconfigure(0, weight=1)
        plot_side.columnconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=3)
        right.rowconfigure(4, weight=2)

        figure = Figure(figsize=(9, 6), dpi=100, constrained_layout=True)
        ax = figure.add_subplot(111)
        ax.set_xlabel("u (data)")
        ax.set_ylabel(r"$\beta$")
        ax.set_title(r"FIML datasets: $\beta$ vs $u$")
        ax.grid(alpha=0.22)
        color_cycle = [f"C{i}" for i in range(10)]
        for index, curve in enumerate(self.curves):
            order = np.argsort(curve.x, kind="stable")
            line, = ax.plot(curve.x[order], curve.y[order], lw=1.25,
                            marker=".", markersize=2.8, color=color_cycle[index % 10],
                            label=curve.display_name)
            self.lines[curve.uid] = line
        self.ax = ax
        self.canvas = FigureCanvasTkAgg(figure, master=plot_side)
        self.canvas.draw()
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        tool_frame = ttk.Frame(plot_side)
        tool_frame.grid(row=1, column=0, sticky="ew")
        self.toolbar = NavigationToolbar2Tk(self.canvas, tool_frame, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side="left", fill="x")

        ttk.Label(right, text="Datasets", font=("TkDefaultFont", 12, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 6))
        list_frame = ttk.Frame(right)
        list_frame.grid(row=1, column=0, sticky="nsew")
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)
        scroll_canvas = tk.Canvas(list_frame, highlightthickness=0, borderwidth=0)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=scroll_canvas.yview)
        scroll_canvas.configure(yscrollcommand=scrollbar.set)
        scroll_canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        inner = ttk.Frame(scroll_canvas)
        inner_id = scroll_canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all")))
        scroll_canvas.bind("<Configure>", lambda e: scroll_canvas.itemconfigure(inner_id, width=e.width))
        self.scroll_canvas = scroll_canvas
        # Mouse wheel behavior only when hovering over the checkbox list.
        scroll_canvas.bind("<Enter>", lambda e: scroll_canvas.bind_all("<MouseWheel>", self._on_mousewheel))
        scroll_canvas.bind("<Leave>", lambda e: scroll_canvas.unbind_all("<MouseWheel>"))
        for index, curve in enumerate(self.curves):
            color = self.lines[curve.uid].get_color()
            rgb = tuple(int(round(v * 255)) for v in to_rgb(color))
            hex_color = "#%02x%02x%02x" % rgb
            checked = tk.BooleanVar(value=True)
            self.checks[curve.uid] = checked
            self.check_colors[curve.uid] = hex_color

            # A separate, always-visible swatch identifies the plotted line.
            # Never use the line colour as the checkbox's selectcolor: some
            # platforms render the check mark in the same colour, making the
            # checked and unchecked states indistinguishable.
            check_row = ttk.Frame(inner)
            check_row.grid(row=index, column=0, sticky="ew", pady=1)
            swatch = tk.Label(check_row, text=" ", width=2, bg=hex_color,
                              relief="solid", borderwidth=1)
            swatch.pack(side="left", padx=(2, 5))
            self.check_swatches[curve.uid] = swatch
            cb = tk.Checkbutton(check_row, text=curve.display_name, variable=checked,
                                command=lambda uid=curve.uid: self._toggle(uid),
                                fg=hex_color, activeforeground=hex_color,
                                selectcolor="white", anchor="w", justify="left",
                                padx=4, wraplength=305, cursor="hand2")
            cb.pack(side="left", fill="x", expand=True, anchor="w")
            self.check_widgets[curve.uid] = cb
        inner.columnconfigure(0, weight=1)

        commands = ttk.Frame(right)
        commands.grid(row=2, column=0, sticky="ew", pady=6)
        ttk.Button(commands, text="Select all", command=lambda: self._set_all(True)).pack(side="left", padx=(0, 5))
        ttk.Button(commands, text="Select none", command=lambda: self._set_all(False)).pack(side="left")
        ttk.Checkbutton(commands, text="Autoscale", variable=self.auto_scale,
                        command=self._redraw).pack(side="left", padx=10)
        ttk.Label(right, textvariable=self.selection_label).grid(row=3, column=0, sticky="w")

        lower = ttk.PanedWindow(right, orient="vertical")
        lower.grid(row=4, column=0, sticky="nsew", pady=(10, 0))
        output_panel = ttk.LabelFrame(lower, text="Save selection", padding=7)
        log_panel = ttk.LabelFrame(lower, text="Console / log", padding=4)
        lower.add(output_panel, weight=1)
        lower.add(log_panel, weight=2)
        output_panel.columnconfigure(1, weight=1)
        ttk.Label(output_panel, text="Output directory:").grid(row=0, column=0, sticky="w", pady=3)
        folder_row = ttk.Frame(output_panel)
        folder_row.grid(row=0, column=1, sticky="ew", pady=3)
        folder_row.columnconfigure(0, weight=1)
        ttk.Entry(folder_row, textvariable=self.output_dir_var).grid(
            row=0, column=0, sticky="ew")
        ttk.Button(folder_row, text="Browse...", command=self._browse_output_dir).grid(
            row=0, column=1, padx=(5, 0))
        ttk.Label(output_panel, text="YAML file:").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(output_panel, textvariable=self.yaml_filename).grid(row=1, column=1, sticky="ew", pady=3)
        ttk.Checkbutton(output_panel, text="Also write selected dataset object", variable=self.save_object,
                        command=self._toggle_object_entry).grid(row=2, column=0, columnspan=2, sticky="w", pady=3)
        ttk.Label(output_panel, text="Dataset file:").grid(row=3, column=0, sticky="w", pady=3)
        self.object_entry = ttk.Entry(output_panel, textvariable=self.object_filename, state="disabled")
        self.object_entry.grid(row=3, column=1, sticky="ew", pady=3)
        ttk.Label(output_panel, text="The directory is created automatically when saving.",
                  wraplength=340).grid(row=4, column=0, columnspan=2,
                                       sticky="w", pady=(4, 6))
        ttk.Button(output_panel, text="Write selected datasets", command=self._save).grid(
            row=5, column=0, columnspan=2, sticky="ew", pady=4)
        log_panel.rowconfigure(0, weight=1)
        log_panel.columnconfigure(0, weight=1)
        self.console = scrolledtext.ScrolledText(log_panel, wrap="word", height=9,
                                                  state="disabled", font=("Consolas", 9))
        self.console.grid(row=0, column=0, sticky="nsew")
        self._update_count()
        self._log_poll_id = None
        self._drain_logs()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        LOG.info("GUI ready: %d datasets from %d input file(s)", len(self.curves), len(self.sources))

    def _on_mousewheel(self, event):
        self.scroll_canvas.yview_scroll(int(-event.delta / 120), "units")

    def _update_count(self):
        selected = sum(bool(v.get()) for v in self.checks.values())
        self.selection_label.set(f"{selected} / {len(self.curves)} selected")

    def _redraw(self):
        if self.auto_scale.get() and any(v.get() for v in self.checks.values()):
            self.ax.relim(visible_only=True)
            self.ax.autoscale_view()
        self.canvas.draw_idle()
        self._update_count()

    def _style_dataset_check(self, uid: str):
        # Checked: coloured label and a visible dark tick on a white box.
        # Unchecked: empty white box and grey label; the colour swatch stays
        # unchanged, so the hidden curve can still be identified at a glance.
        color = self.check_colors[uid] if self.checks[uid].get() else "#777777"
        self.check_widgets[uid].configure(fg=color, activeforeground=color)

    def _toggle(self, uid: str):
        visible = self.checks[uid].get()
        self.lines[uid].set_visible(visible)
        self._style_dataset_check(uid)
        LOG.info("%s: %s", "Selected" if visible else "Ignored",
                 next(c.display_name for c in self.curves if c.uid == uid))
        self._redraw()

    def _set_all(self, enabled: bool):
        for uid, variable in self.checks.items():
            variable.set(enabled)
            self.lines[uid].set_visible(enabled)
            self._style_dataset_check(uid)
        LOG.info("%s all %d datasets", "Selected" if enabled else "Deselected", len(self.curves))
        self._redraw()

    def _toggle_object_entry(self):
        self.object_entry.configure(state="normal" if self.save_object.get() else "disabled")

    def _browse_output_dir(self):
        try:
            initial = resolve_output_dir(self.output_dir_var.get())
            # File dialog should start in an existing folder.
            while not initial.is_dir() and initial != initial.parent:
                initial = initial.parent
        except ValueError:
            initial = Path.cwd()
        selected = filedialog.askdirectory(
            parent=self.root, title="Choose output directory", initialdir=str(initial),
            mustexist=False)
        if selected:
            self.output_dir_var.set(str(Path(selected).resolve()))

    def _get_output_dir(self, *, create: bool) -> Path:
        folder = resolve_output_dir(self.output_dir_var.get())
        if folder.exists() and not folder.is_dir():
            raise NotADirectoryError(f"Output path exists but is not a directory: {folder}")
        if create and not folder.exists():
            folder.mkdir(parents=True, exist_ok=True)
            LOG.info("Created output directory: %s", folder)
        return folder

    @staticmethod
    def _filename(name: str) -> str:
        # The filename controls specify names, not separate output paths.
        # This guarantees both exports are saved inside the chosen folder.
        name = name.strip()
        if not name or Path(name).name != name or name in (".", "..") or "\\" in name:
            raise ValueError("Enter a filename only (without a directory path)")
        return name

    def _save(self):
        selected = {uid for uid, checked in self.checks.items() if checked.get()}
        # Native reader requires the actual root-level HDF5 case IDs,
        # not display labels decorated with source filenames.
        native = {curve.uid for src in self.sources if src.mode == "fiml_hdf5"
                  for curve in src.curves}
        names = [(curve.name if curve.uid in native else curve.display_name)
                 for curve in self.curves if curve.uid in selected]
        try:
            if self.save_object.get() and not selected:
                raise ValueError("Select at least one dataset to write a dataset object")
            output_dir = self._get_output_dir(create=True)
            yaml_path = resolve_output(self._filename(self.yaml_filename.get()), output_dir, ".yaml")
            paths = [yaml_path]
            if self.save_object.get():
                output = resolve_output(self._filename(self.object_filename.get()), output_dir,
                                        default_object_suffix(self.sources))
                if output == yaml_path:
                    raise ValueError("YAML and dataset object filenames must be different")
                paths.append(output)
            exists = [p for p in paths if p.exists()]
            if exists and not messagebox.askyesno("Overwrite existing files?",
                                                   "Overwrite the following file(s)?\n\n" + "\n".join(map(str, exists)),
                                                   parent=self.root):
                LOG.info("Save cancelled (existing output)")
                return
            # Validate and create the dataset object first so a failed export
            # does not replace the previous YAML selection file.
            if self.save_object.get():
                save_selected_object(paths[1], self.sources, selected, self.exporter)
            save_selection_yaml(yaml_path, names)
            LOG.info("Save finished successfully")
        except Exception as exc:
            LOG.exception("Error while saving selection")
            messagebox.showerror("Save failed", str(exc), parent=self.root)

    def _drain_logs(self):
        lines = []
        try:
            while len(lines) < 250:
                lines.append(self.log_queue.get_nowait())
        except queue.Empty:
            pass
        if lines:
            self.console.configure(state="normal")
            self.console.insert("end", "\n".join(lines) + "\n")
            self.console.see("end")
            self.console.configure(state="disabled")
        self._log_poll_id = self.root.after(100, self._drain_logs)

    def _close(self):
        try:
            output_dir = self._get_output_dir(create=True)
            LOG.info("Closing FIML dataset selector")
            if self.session_log is not None:
                self.session_log.finalize_to(output_dir)
        except Exception as exc:
            LOG.exception("Unable to save selector log")
            messagebox.showerror("Log save failed", "Cannot save the log file to the selected "
                                 f"directory:\n\n{exc}\n\nEdit the output directory and try again.",
                                 parent=self.root)
            return
        if self._log_poll_id is not None:
            self.root.after_cancel(self._log_poll_id)
        self.root.destroy()
