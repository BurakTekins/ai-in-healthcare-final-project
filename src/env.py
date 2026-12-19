"""T00 environment interface; simulator integration belongs to T01."""

from typing import Any

import numpy as np
from numpy.typing import NDArray


class BGEnv:
    """Define the shared glucose environment contract for T01."""

    def __init__(
        self,
        patient_name: str,
        seed: int,
        meal_generator: Any,
        announce_meals: bool = False,
        oracle_state: bool = False,
    ) -> None:
        """Reserve the agreed constructor without running a simulator."""
        raise NotImplementedError("Simulator integration is assigned to T01")

    def reset(self) -> tuple[NDArray[np.float64], dict[str, Any]]:
        """Return (48, 2) history and info, or true state in oracle mode."""
        raise NotImplementedError("Simulator integration is assigned to T01")

    def step(
        self, insulin_units: float
    ) -> tuple[NDArray[np.float64], float, bool, bool, dict[str, Any]]:
        """Apply a five-minute insulin dose and return the transition."""
        raise NotImplementedError("Simulator integration is assigned to T01")
