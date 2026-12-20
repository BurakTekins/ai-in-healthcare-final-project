"""Five-minute dose interface around the pinned RL4BG simulator."""

import copy
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray

from bgp.rl.reward_functions import magni_reward
from bgp.simglucose.envs.simglucose_gym_env import DeepSACT1DEnv
from bgp.simglucose.simulation.scenario import Action, Scenario


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config/env.yaml"


class _EpisodeScenario(Scenario):
    """Translate a supplied plan's origin to the initialized episode start."""

    def __init__(
        self, source: Scenario, clock_origin: datetime, episode_start: datetime
    ) -> None:
        super().__init__(start_time=clock_origin)
        self.source = source
        self._source_origin = source.start_time
        self._episode_start = episode_start

    def get_action(self, time: datetime) -> Action:
        """Query the source at the same elapsed time within its own plan."""
        return self.source.get_action(
            self._source_origin + (time - self._episode_start)
        )

    def reset(self) -> None:
        """Reset the copied plan while preserving the simulation clock."""
        self.source.reset()


class BGEnv:
    """Expose history in mg/dL and insulin units per five-minute step."""

    def __init__(
        self,
        patient_name: str,
        seed: int,
        meal_generator: Scenario | None,
        announce_meals: bool = False,
        oracle_state: bool = False,
    ) -> None:
        """Select a patient, seed and optional bundled scenario."""
        patients = {
            f"{group}#{number:03d}"
            for group in ("child", "adolescent", "adult")
            for number in range(1, 11)
        }
        if patient_name not in patients:
            raise ValueError(f"Unknown simulated patient: {patient_name}")
        if type(seed) is not int or not 0 <= seed < 2**32 - 1:
            raise ValueError("Seed must be an integer in [0, 4294967294]")
        if meal_generator is not None:
            if not isinstance(meal_generator, Scenario):
                raise TypeError(
                    "meal_generator must be a bundled Scenario or None"
                )
        with CONFIG_PATH.open(encoding="utf-8") as stream:
            self.settings = yaml.safe_load(stream)
        self.patient_name = patient_name
        self.seed = seed
        self.announce_meals = announce_meals
        self.oracle_state = oracle_state
        self._meal_template = copy.deepcopy(meal_generator)
        self._reward_mode = "training"
        self.upstream: DeepSACT1DEnv | None = None
        self.patient_params: dict[str, Any] = {}

    def set_reward_mode(self, mode: str) -> None:
        """Select training, evaluation or transfer reward behavior (D012)."""
        if mode not in {"training", "evaluation", "transfer"}:
            raise ValueError(f"Unknown reward mode: {mode}")
        self._reward_mode = mode
        if self.upstream is not None:
            self.upstream.termination_penalty = (
                self.settings["training_penalty"]
                if mode == "training" else None
            )
            self.upstream.reward_bias = (
                self.settings["transfer_reward_bias"]
                if mode == "transfer" else 0
            )

    def reset(self) -> tuple[NDArray[np.float64], dict[str, Any]]:
        """Restore the seeded episode and released history initialization."""
        root = os.environ.get("RL4BG_ROOT")
        if root is None or not root.strip():
            raise RuntimeError(
                "RL4BG_ROOT is not configured. Load .env with "
                "uv run --locked --env-file .env; see README.md Agent setup."
            )
        source = (Path(__file__).resolve().parents[1] / root).resolve()
        patient_table = source / "bgp/simglucose/params/vpatient_params.csv"
        if not source.is_dir() or not patient_table.is_file():
            raise FileNotFoundError(
                "RL4BG_ROOT must point to the pinned RL4BG checkout "
                "containing bgp/simglucose/params/vpatient_params.csv: "
                f"{source}. "
                "Check .env and follow README.md Agent setup."
            )
        # The constructor seeds global NumPy; keep that side effect local.
        random_state = np.random.get_state()
        try:
            self.upstream = DeepSACT1DEnv(
                reward_fun=magni_reward,
                source_dir=str(source),
                patient_name=self.patient_name,
                seeds={
                    "numpy": self.seed,
                    "sensor": self.seed,
                    "scenario": self.seed,
                },
                reset_lim={
                    "lower_lim": self.settings["lower_bg_limit"],
                    "upper_lim": self.settings["upper_bg_limit"],
                },
                n_hours=self.settings["history_hours"],
                hist_init=True,
                bw_meals=True,
                harrison_benedict=True,
                meal_duration=self.settings["meal_duration_minutes"],
                action_cap=None,
                action_scale=1,
                action_bias=0,
                basal_scaling=self.settings["basal_scaling"],
                update_seed_on_reset=False,
            )
            self.upstream.reset()
        finally:
            np.random.set_state(random_state)
        if self._meal_template is not None:
            scenario = copy.deepcopy(self._meal_template)
            scenario.seed = self.seed
            scenario.reset()
            self.upstream.env.scenario = _EpisodeScenario(
                scenario,
                clock_origin=self.upstream.env.scenario.start_time,
                episode_start=self.upstream.env.time,
            )
        quest = pd.read_csv(self.upstream.control_quest).set_index("Name")
        row = quest.loc[self.patient_name]
        self.patient_params = {
            "basal": float(self.upstream.ideal_basal),
            "TDI": float(row["TDI"]),
            "body_weight": float(self.upstream.bw),
            "age_group": self.upstream.kind,
            "CR": float(row["CR"]),
            "CF": float(row["CF"]),
        }
        self.set_reward_mode(self._reward_mode)
        return self._observation_and_info()

    def step(
        self, insulin_units: float
    ) -> tuple[NDArray[np.float64], float, bool, bool, dict[str, Any]]:
        """Deliver a dose and leave horizon control to the caller."""
        if not np.isfinite(insulin_units) or insulin_units < 0:
            raise ValueError("Insulin dose must be finite and nonnegative")
        if self.upstream is None:
            raise RuntimeError("Call reset before stepping the environment")
        rate = float(insulin_units) / self.settings["sample_minutes"]
        _, reward, terminated, _ = self.upstream.step(rate)
        obs, info = self._observation_and_info()
        return obs, float(reward), bool(terminated), False, info

    def _observation_and_info(
        self,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        if self.upstream is None:
            raise RuntimeError("Call reset before reading the environment")
        simulator = self.upstream.env
        raw = np.asarray(self.upstream.get_state(), dtype=np.float64).copy()
        minutes = self.settings["sample_minutes"]
        if self.oracle_state:
            obs = np.asarray(simulator.patient.state, dtype=np.float64).copy()
        else:
            obs = raw.reshape(2, -1).T.copy()
            obs[:, 1] *= minutes
        announced = 0.0
        if self.announce_meals:
            # Scenario queries can generate tomorrow's plan at midnight.
            scenario = copy.deepcopy(simulator.scenario)
            announced = sum(
                float(scenario.get_action(
                    simulator.time + timedelta(minutes=i)
                ).meal)
                for i in range(minutes)
            )
        info = {
            "bg": float(simulator.BG_hist[-1]),
            "cgm": float(simulator.CGM_hist[-1]),
            "meal_carbs_announced": announced,
            "time": simulator.time,
            "patient_params": self.patient_params.copy(),
            "raw_obs": raw,
            "insulin": float(simulator.insulin_hist[-1]) * minutes,
            "carbs": float(simulator.CHO_hist[-1]) * minutes,
            "seeds": {
                "numpy": self.seed,
                "scenario": self.seed,
                "sensor": simulator.sensor.seed,
            },
        }
        return obs, info
