"""T10 SAC-GRU control with exact meal announcements."""

from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

from src.agents.sac_gru import SACGRUController
from src.controllers.basal_bolus import BasalBolusController


class RLMAController:
    """Combine a deterministic SAC dose with the T04 meal bolus."""

    def __init__(self, agent: SACGRUController) -> None:
        self.agent = agent
        self.meals = BasalBolusController()

    def reset(self, patient_params: Mapping[str, Any]) -> None:
        """Set patient scaling and clear the correction cooldown."""
        self.agent.reset(patient_params)
        self.meals.reset(patient_params)

    def act(
        self, obs: NDArray[np.float64], info: Mapping[str, Any]
    ) -> float:
        """Return total insulin units for the upcoming five minutes."""
        dose = self.agent.act(obs, info)
        carbs = info["meal_carbs_announced"]
        bolus = self.meals.meal_bolus(carbs, info["cgm"])
        return max(0.0, dose + bolus)
