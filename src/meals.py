"""Patient-specific access to the bundled Harris-Benedict meal generators."""

import math
import os
from datetime import datetime, time
from pathlib import Path

import pandas as pd
import yaml

from bgp.simglucose.simulation.scenario import Scenario
from bgp.simglucose.simulation.scenario_gen import (
    RandomBalancedScenario,
    SemiRandomBalancedScenario,
)

from src.env import CONFIG_PATH as ENV_CONFIG_PATH


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config/meals.yaml"
PATIENT_TABLE = "bgp/simglucose/params/vpatient_params.csv"


def meal_scenario(
    patient_name: str, seed: int, time_std_hours: float | None = None
) -> Scenario:
    """Return the released six-slot plan, or three fixed-size daily meals.

    Passing time_std_hours selects the three-meal plan and sets the standard
    deviation of its meal times. BGEnv replaces the seed with its own.
    """
    if type(seed) is not int or not 0 <= seed < 2**32 - 1:
        raise ValueError("Seed must be an integer in [0, 4294967294]")
    if time_std_hours is not None and not (
        math.isfinite(time_std_hours) and time_std_hours > 0
    ):
        raise ValueError("Timing deviation must be finite and positive")
    table = pd.read_csv(Path(os.environ["RL4BG_ROOT"]) / PATIENT_TABLE)
    weights = table.set_index("Name")["BW"]
    if patient_name not in weights.index:
        raise ValueError(f"Unknown simulated patient: {patient_name}")
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    with ENV_CONFIG_PATH.open(encoding="utf-8") as stream:
        meal_duration = yaml.safe_load(stream)["meal_duration_minutes"]
    options = {
        "bw": float(weights.loc[patient_name]),
        "kind": patient_name.split("#")[0],
        "start_time": datetime.combine(settings["start_date"], time.min),
        "seed": seed,
        "harrison_benedict": True,
        "meal_duration": meal_duration,
    }
    if time_std_hours is None:
        return RandomBalancedScenario(**options)
    # The upstream base deviation is one hour for every meal.
    return SemiRandomBalancedScenario(
        time_std_multiplier=time_std_hours, **options
    )
