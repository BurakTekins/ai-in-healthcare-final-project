"""Check Colab's plotting backend before the isolated Python process starts."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_colab_overrides_inline_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """The isolated environment must not inherit Colab's inline backend."""
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "notebooks/t11_colab.ipynb").read_text())
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    env = {"MPLBACKEND": "module://matplotlib_inline.backend_inline"}
    monkeypatch.setitem(__import__("sys").modules, "google.colab", SimpleNamespace(
        drive=SimpleNamespace(mount=lambda path: None),
        files=SimpleNamespace(upload=lambda: {"input.zip": b""}),
    ))
    import os
    import tempfile
    from zipfile import ZipFile

    monkeypatch.setattr(os, "environ", env)
    monkeypatch.setattr(os, "chdir", lambda path: None)
    monkeypatch.setattr(Path, "mkdir", lambda self, **kwargs: None)
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **kwargs: str(root))
    monkeypatch.setattr(ZipFile, "__init__", lambda self, *args: None)
    monkeypatch.setattr(ZipFile, "extractall", lambda self, path: None)
    monkeypatch.setattr(ZipFile, "close", lambda self: None)
    monkeypatch.setattr("shutil.copyfile", lambda *args: None)
    exec(cells[0], {})
    assert env["MPLBACKEND"] == "Agg"
