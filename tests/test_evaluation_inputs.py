"""Check frozen PID selection and released checkpoint interoperability."""

import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch

from bgp.rlkit.torch.sac.policies import MakeDeterministic
from src.agents.sac_gru import SACGRUController, build_networks
from src.seeds import seed_block


@pytest.fixture
def gains_file(tmp_path: Path) -> Path:
    """Create synthetic selected-gain metadata solely for loader tests."""
    from scripts.tune_pid import append_selected_gains

    block = seed_block("validation", "adult#001", 0)
    path = tmp_path / "gains.csv"
    append_selected_gains({
        "method": "pid", "patient": "adult#001", "repeat": 0,
        "kp": -1e-4, "ki": -1e-6, "kd": -1e-3, "setpoint": 140,
        "validation_median_risk": 1.0, "validation_rollouts": 3,
        "validation_seeds": [block.start, block.start + 2, block.start + 4],
        "days": 10, "search_rounds": 3,
    }, path, "runs/first", "revision")
    return path


def test_load_frozen_gains_and_require_unambiguous_run(gains_file: Path) -> None:
    """Never select coefficients based on test results or file row ordering."""
    from src.evaluation import load_pid_gains

    assert load_pid_gains(gains_file, "pid", "adult#001", 0) == (
        -1e-4, -1e-6, -1e-3
    )
    with gains_file.open() as stream:
        lines = stream.readlines()
    with gains_file.open("a") as stream:
        stream.write(lines[1].replace("runs/first", "runs/second"))
    with pytest.raises(ValueError, match="Ambiguous"):
        load_pid_gains(gains_file, "pid", "adult#001", 0)
    assert load_pid_gains(
        gains_file, "pid", "adult#001", 0, gains_run="runs/first",
    ) == (-1e-4, -1e-6, -1e-3)
    with pytest.raises(ValueError):
        load_pid_gains(gains_file, "pid_ma", "adult#001", 0)


def test_gains_selected_using_test_seeds_are_rejected(gains_file: Path) -> None:
    """Audit declared selection seeds against the patient's validation block."""
    from src.evaluation import load_pid_gains

    with gains_file.open() as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    rows[0]["validation_seeds"] = json.dumps([2000000, 2000002, 2000004])
    with gains_file.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="validation"):
        load_pid_gains(gains_file, "pid", "adult#001", 0)


def test_missing_pid_gains_never_fall_back_to_paper_values(tmp_path: Path) -> None:
    """Require actual completed tuning output for a PID evaluation."""
    from src.evaluation import evaluate

    with pytest.raises(FileNotFoundError):
        evaluate("pid", "adult#001", rollouts=1, days=1,
                 gains_file=tmp_path / "missing.csv", output_root=tmp_path)
    assert not (tmp_path / "pid").exists()


@pytest.mark.parametrize("format", ["snapshot", "state_dict", "bare_state"])
def test_checkpoint_mean_action_matches_t07_controller(
    tmp_path: Path, format: str,
) -> None:
    """Load actual untrained policies without claiming a trained model result."""
    from src.evaluation import load_checkpoint

    torch.manual_seed(7)
    policy, _, _ = build_networks((2, 48), 1)
    reference = SACGRUController(policy)
    if format == "snapshot":
        path = tmp_path / "checkpoint.pkl"
        joblib.dump({"eval_policy": MakeDeterministic(policy),
                     "policy": policy, "epoch": 0}, path)
    else:
        path = tmp_path / "checkpoint.pt"
        data = policy.state_dict()
        torch.save({"policy": data} if format == "state_dict" else data, path)
    controller = load_checkpoint(path)
    for item in (reference, controller):
        item.reset({"basal": 0.02})
    info = {"raw_obs": np.zeros(96)}
    obs = np.zeros((48, 2))
    assert controller.act(obs, info) == pytest.approx(reference.act(obs, info))
    assert all(parameter.device.type == "cpu"
               for parameter in controller.policy.parameters())


def test_invalid_checkpoint_is_not_replaced_by_untrained_policy(
    tmp_path: Path,
) -> None:
    """Reject unsupported/malformed artifacts instead of silently evaluating."""
    from src.evaluation import load_checkpoint

    path = tmp_path / "invalid.pt"
    torch.save({"unrelated": 1}, path)
    with pytest.raises(ValueError, match="policy"):
        load_checkpoint(path)


def test_cli_passes_repeat_and_output_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Expose the documented evaluation command without running its budget."""
    from scripts import evaluate

    received = {}

    def fake_evaluate(*args: object, **kwargs: object) -> Path:
        received.update(kwargs)
        return tmp_path

    monkeypatch.setattr(evaluate, "evaluate", fake_evaluate)
    monkeypatch.setattr("sys.argv", [
        "evaluate", "--method", "bb", "--patient", "adult#001",
        "--seed", "2", "--rollouts", "100", "--days", "10",
        "--workers", "2", "--output-root", str(tmp_path),
    ])
    evaluate.main()
    assert received["seed"] == 2
    assert received["rollouts"] == 100
    assert received["days"] == 10
    assert received["workers"] == 2
    assert received["output_root"] == tmp_path
