"""Bounded patient/repeat seed allocation for the D009 split ranges."""

from dataclasses import dataclass
from pathlib import Path

import yaml


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config/seeds.yaml"


@dataclass(frozen=True)
class SeedBlock:
    """An inclusive seed interval reserved for one patient and repeat."""

    start: int
    end: int

    def seed_at(self, index: int) -> int:
        """Resolve an effective index, including all upstream increments."""
        if type(index) is not int or index < 0:
            raise ValueError("Seed index must be a nonnegative integer")
        seed = self.start + index
        if seed > self.end:
            raise ValueError(
                f"Seed block exhausted: index {index} exceeds "
                f"the reserved interval [{self.start}, {self.end}]"
            )
        return seed


def seed_block(split: str, patient_name: str, repeat: int) -> SeedBlock:
    """Return a patient's block for a zero-based independent repeat."""
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if split not in config["ranges"]:
        raise ValueError(f"Unknown seed split: {split}")
    allocation = config["allocation"]
    repeats = allocation["repeats"]
    if type(repeat) is not int or not 0 <= repeat < repeats:
        raise ValueError(f"Repeat must be an integer in [0, {repeats - 1}]")
    patients = [
        f"{group}#{number:03d}"
        for group in allocation["patient_groups"]
        for number in range(1, allocation["patients_per_group"] + 1)
    ]
    if patient_name not in patients:
        raise ValueError(f"Unknown patient: {patient_name}")
    limits = config["ranges"][split]
    block_size = allocation["block_size"]
    capacity = limits["end"] - limits["start"] + 1
    if block_size <= 0 or len(patients) * repeats * block_size > capacity:
        raise ValueError("Configured seed blocks exceed the split capacity")
    slot = patients.index(patient_name) * repeats + repeat
    start = limits["start"] + slot * block_size
    return SeedBlock(start=start, end=start + block_size - 1)
