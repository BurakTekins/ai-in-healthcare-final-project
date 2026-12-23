"""Exercise spawned T06 workers with a D006 export from short T10 training."""

from pathlib import Path

from src.t10 import evaluate_selected, train
from src.training import Schedule


def test_parallel_t10_policy_evaluation(tmp_path: Path) -> None:
    """Load the same selected policy for two independent test rollouts."""
    train("adult#002", 0, Schedule(epochs=2, training_steps=3, validation_steps=4),
          "parallel", root=tmp_path)
    directory = evaluate_selected(
        "parallel", root=tmp_path, rollouts=2, days=1, workers=2,
    )
    assert len((directory / "summary.csv").read_text().splitlines()) == 3
    assert (directory / "policy.json").is_file()
