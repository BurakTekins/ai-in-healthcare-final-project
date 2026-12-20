"""Check D009 allocation isolation, reproducibility and exhaustion handling."""

from pathlib import Path

import pytest
import yaml


def test_all_patient_repeat_blocks_are_disjoint() -> None:
    """Fit 90 equally sized blocks inside each approved split."""
    from src.seeds import seed_block

    config_path = Path(__file__).resolve().parents[1] / "config/seeds.yaml"
    config = yaml.safe_load(config_path.read_text())
    allocation = config["allocation"]
    assert allocation["repeats"] == 3
    assert allocation["block_size"] == 1_000_000 // (30 * 3)
    patients = [
        f"{group}#{number:03d}"
        for group in allocation["patient_groups"]
        for number in range(1, 11)
    ]
    assert len(set(patients)) == 30
    intervals = []
    for split, limits in config["ranges"].items():
        for patient in patients:
            for repeat in range(3):
                block = seed_block(split, patient, repeat)
                assert block.end - block.start + 1 == allocation["block_size"]
                assert limits["start"] <= block.start <= block.end <= limits["end"]
                intervals.append((block.start, block.end))
    intervals.sort()
    assert all(left[1] < right[0] for left, right in zip(intervals, intervals[1:]))


def test_offsets_and_repeat_order_are_reproducible() -> None:
    """Preserve launcher offsets and use patient-major, zero-based repeats."""
    from src.seeds import seed_block

    first = seed_block("training", "child#001", 0)
    assert first.start == 0
    assert seed_block("training", "child#001", 1).start == first.end + 1
    assert seed_block("training", "child#002", 0).start == first.start + 3 * 11111
    for split, offset in (("validation", 1_000_000), ("test", 2_000_000)):
        block = seed_block(split, "adult#010", 2)
        training = seed_block("training", "adult#010", 2)
        assert block.start == training.start + offset
        assert block.end == training.end + offset
        assert block == seed_block(split, "adult#010", 2)


def test_effective_seed_boundaries_and_exhaustion() -> None:
    """Count resets in the effective index; never spill into another block."""
    from src.seeds import seed_block

    block = seed_block("test", "adolescent#002", 1)
    assert block.seed_at(0) == block.start
    assert block.seed_at(11110) == block.end
    assert len({block.seed_at(index) for index in range(100)}) == 100
    with pytest.raises(ValueError, match="exhausted"):
        block.seed_at(11111)
    with pytest.raises(ValueError):
        block.seed_at(-1)


@pytest.mark.parametrize("index", [True, 1.5, "1"])
def test_noninteger_effective_indices_are_rejected(index: object) -> None:
    """Do not silently coerce invalid reset or rollout counters."""
    from src.seeds import seed_block

    with pytest.raises(ValueError):
        seed_block("training", "adult#001", 0).seed_at(index)


@pytest.mark.parametrize(
    ("split", "patient", "repeat"),
    [
        ("unknown", "adult#001", 0),
        ("test", "adult#000", 0),
        ("test", "adult#011", 0),
        ("test", "adult#1", 0),
        ("test", "unknown#001", 0),
        ("test", "adult#001", -1),
        ("test", "adult#001", 3),
        ("test", "adult#001", True),
        ("test", "adult#001", 1.5),
    ],
)
def test_invalid_allocations_are_rejected(
    split: str, patient: str, repeat: object
) -> None:
    """Fail before allocating seeds for unsupported runs."""
    from src.seeds import seed_block

    with pytest.raises(ValueError):
        seed_block(split, patient, repeat)
