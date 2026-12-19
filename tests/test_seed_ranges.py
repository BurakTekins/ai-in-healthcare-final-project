"""Verify the approved D009 split boundaries independently of block policy."""

from pathlib import Path

import yaml


def test_seed_ranges_match_d009() -> None:
    """Keep training, validation and test ranges inclusive and disjoint."""
    path = Path(__file__).resolve().parents[1] / "config/seeds.yaml"
    config = yaml.safe_load(path.read_text())
    assert config["ranges"] == {
        "training": {"start": 0, "end": 999_999},
        "validation": {"start": 1_000_000, "end": 1_999_999},
        "test": {"start": 2_000_000, "end": 2_999_999},
    }
    assert config["offsets"] == {"validation": 1_000_000, "test": 2_000_000}
