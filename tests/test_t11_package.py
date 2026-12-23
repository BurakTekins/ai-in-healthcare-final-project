"""Protect private files and staged inputs in the Colab package."""

import json
from pathlib import Path

import pytest

from scripts.t11_package import inputs, verify_notebook


def test_exclude_unrelated_artifacts(tmp_path: Path) -> None:
    """Keep credentials, personal Git state and raw patient data local."""
    for name in (".env", ".git/config", "runs/output", "results/pid/run.json",
                 "checkpoints/t09/adult_001_transfer.pt", "src/t11.py",
                 "config/t11.yaml", "checkpoints/t10/itr_0.pt",
                 "src/__pycache__/unrelated.pyc"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    names = {str(p.relative_to(tmp_path)) for p in inputs(tmp_path)}
    assert "src/t11.py" in names and "config/t11.yaml" in names
    assert "checkpoints/t09/adult_001_transfer.pt" in names
    assert not names.intersection({".env", ".git/config", "runs/output",
                                   "results/pid/run.json", "checkpoints/t10/itr_0.pt",
                                   "src/__pycache__/unrelated.pyc"})


def test_notebook_has_explicit_launch_and_valid_python() -> None:
    """Keep upload and preflight separate from optional GPU training."""
    path = Path(__file__).resolve().parents[1] / "notebooks/t11_colab.ipynb"
    notebook = json.loads(path.read_text())
    verify_notebook(notebook)
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    assert "RUN_TRAINING = False" in code[-1]
    assert "--run" in code[-1]
    assert all("--run" not in cell for cell in code[:-1])
    with pytest.raises(SyntaxError):
        verify_notebook({"cells": [{"cell_type": "code", "source": ["if"]}]})
