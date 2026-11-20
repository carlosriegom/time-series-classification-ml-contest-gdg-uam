"""Load a participant ``model.py`` in-process the way the harness worker does (tooling only)."""

from __future__ import annotations

import importlib.util
import itertools
import os
import sys
from pathlib import Path

_counter = itertools.count()


def load_model(model_path: str | Path, chdir: bool = True):
    """Import ``model_path`` with its folder on ``sys.path`` (and as cwd) and build ``Model()``.

    Mirrors ``harness._worker_main``: absolute path, folder first on ``sys.path``, cwd = folder.
    Each call uses a fresh module name, so several models can live in one process.
    """
    model_path = Path(model_path).resolve()
    folder = str(model_path.parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    if chdir:
        os.chdir(folder)
    name = f"participant_model_{next(_counter)}"
    spec = importlib.util.spec_from_file_location(name, model_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.Model()
