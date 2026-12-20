"""Basal-bolus baseline built on the released ManualBBController (D004)."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml
from numpy.typing import NDArray

from bgp.simglucose.controller.basal_bolus_ctrller import ManualBBController

from src.env import CONFIG_PATH as ENV_CONFIG_PATH


CONFIG_PATH = Path(__file__).resolve().parents[2] / "config/controllers.yaml"


class BasalBolusController:
    """Deliver basal insulin plus announced meal and correction boluses."""

    def __init__(self) -> None:
        """Load the approved target, low limit, cooldown and sample rate."""
        with CONFIG_PATH.open(encoding="utf-8") as stream:
            self.settings = yaml.safe_load(stream)["basal_bolus"]
        with ENV_CONFIG_PATH.open(encoding="utf-8") as stream:
            self.sample_minutes = int(yaml.safe_load(stream)["sample_minutes"])
        # The released controller for the selected patient, built on reset.
        self.controller: ManualBBController | None = None

    def reset(self, patient_params: Mapping[str, Any]) -> None:
        """Build the released controller for the current patient."""
        values: dict[str, float] = {}
        for key in ("basal", "CR", "CF"):
            value = float(patient_params[key])
            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    f"patient_params['{key}'] must be finite and positive"
                )
            values[key] = value
        self.controller = ManualBBController(
            target=self.settings["target_glucose"],
            cr=values["CR"],
            cf=values["CF"],
            basal=values["basal"],
            sample_rate=self.sample_minutes,
            use_cf=True,
            use_bol=True,
            cooldown=self.settings["cooldown_minutes"],
            corrected=True,
            use_low_lim=True,
            low_lim=self.settings["low_limit_glucose"],
        )

    def meal_bolus(self, carbs: float, glucose: float) -> float:
        """Return the signed bolus in units for one five-minute step.

        The released low-limit reduction can make this negative. Callers add
        it to their own basal or PID action and clamp the total at zero. Call
        it exactly once per step, because it advances the cooldown counter.
        """
        if self.controller is None:
            raise RuntimeError("Call reset before requesting a bolus")
        if not np.isfinite(carbs) or carbs < 0:
            raise ValueError(
                "Announced carbohydrates must be finite and nonnegative"
            )
        if not np.isfinite(glucose) or glucose <= 0:
            raise ValueError("Glucose must be finite and positive")
        action = self.controller.manual_bb_policy(
            carbs=float(carbs), glucose=float(glucose)
        )
        return float(action.bolus) * self.sample_minutes

    def act(
        self, obs: NDArray[np.float64], info: Mapping[str, Any]
    ) -> float:
        """Choose this step's dose from the announced meal and current CGM."""
        if self.controller is None:
            raise RuntimeError("Call reset before choosing a dose")
        basal = float(self.controller.basal) * self.sample_minutes
        bolus = self.meal_bolus(
            info["meal_carbs_announced"], info["cgm"]
        )
        return max(0.0, basal + bolus)
