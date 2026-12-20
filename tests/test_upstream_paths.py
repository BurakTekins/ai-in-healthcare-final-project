"""Check configured upstream paths independently of the shell directory."""

import os
import subprocess
from pathlib import Path

import pytest

from src import env, evaluation, pid_tuning


@pytest.mark.parametrize("absolute", [False, True])
def test_environment_upstream_path_from_other_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, absolute: bool,
) -> None:
    """Preserve absolute paths and anchor relative ones to the repository."""
    root = Path(__file__).resolve().parents[1]
    configured = Path(os.environ["RL4BG_ROOT"])
    source = (root / configured).resolve()
    monkeypatch.setenv("RL4BG_ROOT", str(source if absolute else
                                           source.relative_to(root)))
    monkeypatch.chdir(tmp_path)
    obs, info = env.BGEnv("adult#001", 2666660, None).reset()
    assert obs.shape == (48, 2)
    assert info["seeds"]["sensor"] == 2666661


@pytest.mark.parametrize("module", [evaluation, pid_tuning])
def test_provenance_upstream_path_from_other_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module: object,
) -> None:
    """Resolve provenance Git commands against the same configured checkout."""
    root = Path(__file__).resolve().parents[1]
    source = (root / os.environ["RL4BG_ROOT"]).resolve()
    expected = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True,
    ).strip()
    monkeypatch.setenv("RL4BG_ROOT", str(source.relative_to(root)))
    monkeypatch.chdir(tmp_path)
    record = (module._provenance() if module is evaluation
              else module.provenance())
    assert record["upstream_revision"] == expected
