"""Check the documented T00 interfaces and D010 patient roles."""

import inspect
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_environment_interface() -> None:
    """Keep the shared constructor and transition argument names available."""
    from src.env import BGEnv

    parameters = inspect.signature(BGEnv).parameters
    assert list(parameters) == [
        "patient_name", "seed", "meal_generator", "announce_meals", "oracle_state"
    ]
    assert parameters["announce_meals"].default is False
    assert parameters["oracle_state"].default is False
    assert list(inspect.signature(BGEnv.reset).parameters) == ["self"]
    assert list(inspect.signature(BGEnv.step).parameters) == [
        "self", "insulin_units"
    ]


def test_controller_interface() -> None:
    """Expose the agreed controller reset and action methods."""
    from src.controllers.base import Controller

    assert list(inspect.signature(Controller.reset).parameters) == [
        "self", "patient_params"
    ]
    assert list(inspect.signature(Controller.act).parameters) == [
        "self", "obs", "info"
    ]


def test_patient_roles_match_d010() -> None:
    """Keep transfer sources outside the six comparison targets."""
    config = yaml.safe_load((ROOT / "config/patients.yaml").read_text())
    groups = ("child", "adolescent", "adult")
    sources = []
    targets = []
    for group in groups:
        entry = config["groups"][group]
        assert entry["transfer_source"] == f"{group}#001"
        assert entry["targets"] == [f"{group}#002", f"{group}#003"]
        sources.append(entry["transfer_source"])
        targets.extend(entry["targets"])
    assert len(set(targets)) == 6
    assert set(sources).isdisjoint(targets)
