"""Reject inconsistent split offsets before allocating experiment seeds."""

from pathlib import Path

import pytest
import yaml

from src import seeds


@pytest.fixture
def seed_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Use an isolated copy of the project seed configuration."""
    path = tmp_path / "seeds.yaml"
    path.write_text(seeds.CONFIG_PATH.read_text(), encoding="utf-8")
    monkeypatch.setattr(seeds, "CONFIG_PATH", path)
    return path


@pytest.mark.parametrize("requested_split", ["training", "validation", "test"])
@pytest.mark.parametrize("changed_split", ["validation", "test"])
def test_inconsistent_offset_rejects_every_split(
    seed_config: Path, requested_split: str, changed_split: str
) -> None:
    """Validate the whole offset configuration before returning any block."""
    config = yaml.safe_load(seed_config.read_text())
    config["offsets"][changed_split] += 1
    seed_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="offset"):
        seeds.seed_block(requested_split, "adult#001", 0)


@pytest.mark.parametrize("bound", ["start", "end"])
@pytest.mark.parametrize("split", ["validation", "test"])
def test_offset_must_translate_both_range_bounds(
    seed_config: Path, split: str, bound: str
) -> None:
    """Require split intervals to preserve the launcher's full translation."""
    config = yaml.safe_load(seed_config.read_text())
    config["ranges"][split][bound] += 1
    seed_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="offset"):
        seeds.seed_block(split, "child#001", 0)


@pytest.mark.parametrize("offset", [True, 1.5, "1000000", None, -1, 0])
def test_invalid_offset_values_are_rejected(
    seed_config: Path, offset: object
) -> None:
    """Reject values that cannot define the positive integer split offset."""
    config = yaml.safe_load(seed_config.read_text())
    config["offsets"]["validation"] = offset
    seed_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="offset"):
        seeds.seed_block("validation", "child#001", 0)


@pytest.mark.parametrize("missing", ["offsets", "validation", "test"])
def test_missing_offset_configuration_is_reported(
    seed_config: Path, missing: str
) -> None:
    """Provide a configuration error instead of silently ignoring omissions."""
    config = yaml.safe_load(seed_config.read_text())
    if missing == "offsets":
        del config["offsets"]
    else:
        del config["offsets"][missing]
    seed_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="offset"):
        seeds.seed_block("training", "child#001", 0)


def test_consistent_but_overlapping_ranges_are_rejected(
    seed_config: Path,
) -> None:
    """Matching offset metadata must not allow train/validation leakage."""
    config = yaml.safe_load(seed_config.read_text())
    config["offsets"]["validation"] = 1
    config["ranges"]["validation"] = {"start": 1, "end": 1000000}
    seed_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        seeds.seed_block("validation", "child#001", 0)


def test_valid_offsets_preserve_existing_block_numbers(
    seed_config: Path,
) -> None:
    """Keep the approved allocation unchanged when configuration is valid."""
    training = seeds.seed_block("training", "adult#010", 2)
    for split, offset in (("validation", 1000000), ("test", 2000000)):
        block = seeds.seed_block(split, "adult#010", 2)
        assert block.start == training.start + offset
        assert block.end == training.end + offset
