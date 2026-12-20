"""Validate the T08 entry point without starting a long experiment."""

import pytest

from scripts.train import parse_args


def test_training_arguments() -> None:
    """Use the requested command and D009 repeat number."""
    args = parse_args([
        "--method", "rl_scratch", "--patient", "adult#001",
        "--seed", "0", "--epochs", "300",
    ])
    assert args.method == "rl_scratch"
    assert args.patient == "adult#001"
    assert args.seed == 0
    assert args.epochs == 300
    assert args.resume is None


@pytest.mark.parametrize("option,value", [
    ("--epochs", "0"), ("--seed", "3"), ("--method", "rl_ma"),
    ("--resume", "../outside"),
])
def test_invalid_training_arguments(option: str, value: str) -> None:
    """Fail before creating any output directory."""
    with pytest.raises(SystemExit):
        parse_args([
            "--method", "rl_scratch", "--patient", "adult#001",
            "--seed", "0", option, value,
        ])
