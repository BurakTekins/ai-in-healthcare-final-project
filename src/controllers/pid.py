"""Released signed-error PID and T04 meal-bolus composition for T05."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml
from numpy.typing import NDArray

from bgp.rl.pid import PID

from src.controllers.basal_bolus import BasalBolusController
from src.env import CONFIG_PATH as ENV_CONFIG_PATH


CONFIG_PATH = Path(__file__).resolve().parents[2] / "config/pid.yaml"


class PIDController:
    """Convert released PID rates plus patient basal into nonnegative doses."""

    def __init__(self, kp: float, ki: float, kd: float) -> None:
        """Select finite, nonpositive gains without changing their signs."""
        gains = (float(kp), float(ki), float(kd))
        if not all(np.isfinite(gain) and gain <= 0 for gain in gains):
            raise ValueError("PID gains must be finite and nonpositive")
        self.gains = gains
        with CONFIG_PATH.open(encoding="utf-8") as stream:
            self.setpoint = float(yaml.safe_load(stream)["target_glucose"])
        if not np.isfinite(self.setpoint) or self.setpoint <= 0:
            raise ValueError("PID target glucose must be finite and positive")
        with ENV_CONFIG_PATH.open(encoding="utf-8") as stream:
            settings = yaml.safe_load(stream)
        self.sample_minutes = settings["sample_minutes"]
        self.pid: PID | None = None

    def reset(self, patient_params: Mapping[str, Any]) -> None:
        """Clear PID history and use the current patient's basal."""
        basal = float(patient_params["basal"])
        if not np.isfinite(basal) or basal <= 0:
            raise ValueError("Patient basal must be finite and positive")
        self.pid = PID(self.setpoint, *self.gains, basal=basal)

    def _signed_dose(self, glucose: float) -> float:
        """Retain the signed action until all control components are summed."""
        if self.pid is None:
            raise RuntimeError("Call reset before choosing a PID dose")
        if not np.isfinite(glucose) or glucose <= 0:
            raise ValueError("CGM must be finite and positive")
        dose = float(self.pid.step(float(glucose))) * self.sample_minutes
        if not np.isfinite(dose):
            raise FloatingPointError("PID produced a nonfinite insulin dose")
        return dose

    def act(
        self, obs: NDArray[np.float64], info: Mapping[str, Any]
    ) -> float:
        """Use the current CGM without meal announcements."""
        return max(0.0, self._signed_dose(info["cgm"]))


class PIDMAController(PIDController):
    """Add the unchanged signed T04 meal bolus to the patient-specific PID."""

    def __init__(self, kp: float, ki: float, kd: float) -> None:
        """Configure the PID and the released stateful meal-bolus helper."""
        super().__init__(kp, ki, kd)
        self.meal_controller = BasalBolusController()

    def reset(self, patient_params: Mapping[str, Any]) -> None:
        """Clear both PID history and the meal-correction cooldown."""
        super().reset(patient_params)
        self.meal_controller.reset(patient_params)

    def act(
        self, obs: NDArray[np.float64], info: Mapping[str, Any]
    ) -> float:
        """Combine signed actions, then clamp once at the physical boundary."""
        carbs = info["meal_carbs_announced"]
        if not np.isfinite(carbs) or carbs < 0:
            raise ValueError("Announced carbs must be finite and nonnegative")
        dose = self._signed_dose(info["cgm"])
        bolus = self.meal_controller.meal_bolus(carbs, info["cgm"])
        return max(0.0, dose + bolus)
