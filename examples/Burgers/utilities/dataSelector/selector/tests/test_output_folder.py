"""Output-folder GUI and plain-text log regression tests."""
from pathlib import Path
from queue import SimpleQueue
import sys
import tkinter as tk

import h5py
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fiml_selector.selector_core import load_sources
from fiml_selector.selector_gui import SelectorWindow
from fiml_selector.logging_utils import resolve_output_dir, setup_logging


def make_input(path):
    with h5py.File(path, 'w') as h5:
        for name in ('case_alpha', 'case_beta'):
            g = h5.create_group(name)
            g.create_dataset('u', data=np.linspace(0, 1, 5))
            g.create_dataset('beta', data=np.linspace(1, 2, 5))


def test_output_directory_resolution(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_output_dir('exports/subdir') == (tmp_path / 'exports' / 'subdir')
    with pytest.raises(ValueError, match='output directory'):
        resolve_output_dir('   ')


def test_gui_save_to_typed_folder_and_copy_log_at_close(tmp_path):
    data = tmp_path / 'source.h5'
    make_input(data)
    sources = load_sources([data])
    log = setup_logging()
    root = tk.Tk()
    root.withdraw()
    output = tmp_path / 'new' / 'nested' / 'folder'
    try:
        app = SelectorWindow(root, sources, output_dir=tmp_path / 'unused',
                             log_queue=log.messages, session_log=log)
        app.output_dir_var.set(str(output))
        app.yaml_filename.set('keep_me')
        app.object_filename.set('selected_data')
        app.save_object.set(True)
        app._toggle_object_entry()
        first = sources[0].curves[0]
        second = sources[0].curves[1]
        app.check_widgets[second.uid].invoke()
        assert not output.exists()
        app._save()
        assert output.is_dir()
        manifest = output / 'keep_me.yaml'
        archive = output / 'selected_data.h5'
        assert manifest.is_file()
        assert archive.is_file()
        assert yaml.safe_load(manifest.read_text()) == {'selected_datasets': [first.name]}
        with h5py.File(archive, 'r') as h5:
            assert list(h5) == [first.name]
        # Active log lives outside the user output folder until the window closes.
        assert not list(output.glob('selector_*.log'))
        app._close()
        matching = list(output.glob('selector_*.log'))
        assert len(matching) == 1
        text = matching[0].read_text(encoding='utf-8')
        assert 'Save finished successfully' in text
        assert 'Closing FIML dataset selector' in text
        assert 'Writing session log to' in text
        assert '| INFO' not in text
        assert not log.file_path.exists()
    finally:
        # Already destroyed by _close on success, otherwise clean up.
        try:
            root.destroy()
        except tk.TclError:
            pass


def test_gui_close_without_save_creates_folder_for_log(tmp_path):
    data = tmp_path / 'source.h5'
    make_input(data)
    log = setup_logging()
    root = tk.Tk()
    root.withdraw()
    output = tmp_path / 'only_log'
    try:
        app = SelectorWindow(root, load_sources([data]), output_dir=tmp_path / 'other',
                             log_queue=log.messages, session_log=log)
        app.output_dir_var.set(str(output))
        app._close()
        assert output.is_dir()
        logs = list(output.glob('selector_*.log'))
        assert len(logs) == 1
        assert 'Closing FIML dataset selector' in logs[0].read_text(encoding='utf-8')
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass


def test_filename_controls_are_names_only():
    assert SelectorWindow._filename('result.yaml') == 'result.yaml'
    with pytest.raises(ValueError):
        SelectorWindow._filename('other/subdir/result.yaml')
    with pytest.raises(ValueError):
        SelectorWindow._filename(r'other\\subdir\\result.yaml')
    with pytest.raises(ValueError):
        SelectorWindow._filename('')
