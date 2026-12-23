"""Exercise baseline reuse, report artifacts and publication safeguards."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from test_t16_execution import TerminalEnvironment, pair_job


def test_matching_t09_raw_baseline_is_reused(
    pair_job: dict[str, Any], tmp_path: Path,
) -> None:
    """Keep existing T09 data intact and simulate only the increased arm."""
    from src.t16 import ROOT, _digest, run_pair

    run_pair(pair_job)
    original = (pair_job["directory"]
                / "rollouts/child#002/seed0/rollout_00000/baseline.csv")
    source = tmp_path / "original/rl_scratch/child#002/seed0"
    raw = source / "rollouts/rollout_00000.csv"
    raw.parent.mkdir(parents=True)
    shutil.copyfile(original, raw)
    frozen = source / "rollouts/inputs/selected.pt"
    frozen.parent.mkdir()
    shutil.copyfile(pair_job["checkpoint"], frozen)
    manifest = dict(
        status="complete", method="rl_scratch", patient="child#002", repeat=0,
        rollouts=1, days=1, announce_meals=False, controller_factory=None,
        test_seeds=[2033333], sensor_seeds=[2033334], errors=[],
        checkpoint_input={"sha256": pair_job["sha256"]},
        frozen_checkpoint="rollouts/inputs/selected.pt",
        file_sha256={name: _digest(ROOT / name) for name in (
            "config/env.yaml", "config/meals.yaml", "config/metrics.yaml",
            "config/seeds.yaml", "config/agent.yaml", "src/env.py",
            "src/meals.py", "src/agents/sac_gru.py",
        )},
    )
    (source / "run.json").write_text(json.dumps(manifest))
    prior = raw.read_bytes()
    pair_job.update(directory=tmp_path / "reuse", baseline_root=tmp_path / "original")
    TerminalEnvironment.instances = []
    result = run_pair(pair_job)
    assert result["baseline_reused"] is True
    assert sum(env.steps for env in TerminalEnvironment.instances) == 288
    assert raw.read_bytes() == prior
    manifest["sensor_seeds"] = [2033335]
    (source / "run.json").write_text(json.dumps(manifest))
    pair_job["directory"] = tmp_path / "wrong_seed"
    with pytest.raises(ValueError, match="baseline protocol"):
        run_pair(pair_job)


def test_report_writes_required_artifacts_from_saved_pair(
    pair_job: dict[str, Any],
) -> None:
    """Generate a table and both figures from synthetic audit fixtures only."""
    from src.t16 import run_pair, settings, write_report

    result = run_pair(pair_job)
    directory = pair_job["directory"]
    pd.DataFrame([result]).to_csv(directory / "paired_rollouts.csv", index=False)
    manifest = dict(status="complete", rollouts=1, days=1, settings=settings(),
                    plan=[dict(patient="child#002", repeat=0)])
    (directory / "run.json").write_text(json.dumps(manifest))
    write_report(directory)
    for name in ("comparison.csv", "comparison.md", "time_in_range.png",
                 "glucose_example.png"):
        assert (directory / name).stat().st_size > 0
    comparison = pd.read_csv(directory / "comparison.csv")
    assert len(comparison) == 4
    assert comparison.loc[comparison.metric == "mean_bg", "difference"].item() == 20.0
    previous = (directory / "comparison.csv").read_bytes()
    with pytest.raises(FileExistsError):
        write_report(directory)
    assert (directory / "comparison.csv").read_bytes() == previous


def test_report_rejects_changed_raw_trace_before_publication(
    pair_job: dict[str, Any],
) -> None:
    """A report must remain tied to its saved raw trajectory fingerprints."""
    from src.t16 import run_pair, settings, write_report

    result = run_pair(pair_job)
    directory = pair_job["directory"]
    pd.DataFrame([result]).to_csv(directory / "paired_rollouts.csv", index=False)
    manifest = dict(status="complete", rollouts=1, days=1, settings=settings(),
                    plan=[dict(patient="child#002", repeat=0)])
    (directory / "run.json").write_text(json.dumps(manifest))
    raw = directory / "rollouts/child#002/seed0/rollout_00000/increased.csv"
    frame = pd.read_csv(raw)
    frame.loc[0, "bg"] = 999.0
    frame.to_csv(raw, index=False)
    with pytest.raises(ValueError, match="checksum"):
        write_report(directory)
    assert not (directory / "comparison.csv").exists()


def test_cli_preview_requires_no_weights_or_simulation(tmp_path: Path) -> None:
    """A preview exposes missing inputs without launching an experiment."""
    from src.t16 import ROOT

    output = tmp_path / "preview"
    result = subprocess.run([
        sys.executable, "-m", "scripts.t16_evaluate", "--store", str(tmp_path),
        "--output-dir", str(output),
    ], cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    preview = json.loads(result.stdout)
    assert preview["status"] == "preview_only"
    assert len(preview["plan"]) == 6
    assert not any(row["available"] for row in preview["plan"])
    assert not output.exists()
