"""Logging utilities: plain messages and a log copied at GUI shutdown.

The temporary log is stored outside the program directory. Only on shutdown
is a complete copy moved to the output directory currently shown in the GUI.
"""
from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
from queue import SimpleQueue
import shutil
import sys
import tempfile


LOG = logging.getLogger("fiml_selector")


def resolve_output_dir(raw: str) -> Path:
    """Interpret a folder entry relative to the process working directory."""
    if not raw.strip():
        raise ValueError("Please specify an output directory")
    return Path(raw.strip()).expanduser().resolve()


class QueueLogHandler(logging.Handler):
    """Thread-safe handoff of log messages to the GUI's Tk event loop."""

    def __init__(self, output_queue: SimpleQueue[str]):
        super().__init__()
        self.output_queue = output_queue

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.output_queue.put(self.format(record))
        except Exception:
            self.handleError(record)


class SessionLog:
    """Keep the active log in a temporary location until the window closes."""

    def __init__(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="fiml_dataset_selector_")
        self.file_path = Path(self._temp.name) / f"selector_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
        self.messages: SimpleQueue[str] = SimpleQueue()
        self._final_path: Path | None = None
        self._file_handler: logging.FileHandler | None = None

        LOG.setLevel(logging.INFO)
        LOG.propagate = False
        # Spyder often executes scripts multiple times in one interpreter.
        for handler in LOG.handlers[:]:
            LOG.removeHandler(handler)
            handler.close()

        formatter = logging.Formatter("%(message)s")
        self._file_handler = logging.FileHandler(self.file_path, encoding="utf-8")
        self._file_handler.setFormatter(formatter)
        LOG.addHandler(self._file_handler)

        stderr_handler = logging.StreamHandler(sys.stderr)
        stderr_handler.setFormatter(formatter)
        LOG.addHandler(stderr_handler)

        queue_handler = QueueLogHandler(self.messages)
        queue_handler.setFormatter(formatter)
        LOG.addHandler(queue_handler)
        LOG.info("Log is being recorded; it will be copied to the selected output directory on exit")

    def finalize_to(self, output_dir: Path) -> Path:
        """Finish the log and copy it to the selected output directory.

        If copying fails, resume the file handler so the GUI can stay open
        and the user can correct the folder entry without losing messages.
        """
        if self._final_path is not None:
            return self._final_path

        folder = Path(output_dir).expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / self.file_path.name
        if dest.exists():
            raise FileExistsError(f"Refusing to overwrite an existing log file: {dest}")

        LOG.info("Writing session log to %s", dest)
        if self._file_handler is None:
            raise RuntimeError("No active file handler to save")
        LOG.removeHandler(self._file_handler)
        self._file_handler.flush()
        self._file_handler.close()
        try:
            shutil.copy2(self.file_path, dest)
        except Exception:
            # Keep logging active if the directory becomes inaccessible.
            self._file_handler = logging.FileHandler(self.file_path, mode="a", encoding="utf-8")
            self._file_handler.setFormatter(logging.Formatter("%(message)s"))
            LOG.addHandler(self._file_handler)
            raise
        self._file_handler = None
        self._final_path = dest
        self._temp.cleanup()
        return dest


def setup_logging() -> SessionLog:
    return SessionLog()
