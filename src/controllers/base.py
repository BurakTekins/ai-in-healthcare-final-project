"""Shared controller contract for baselines and learned policies."""

from typing import Any, Mapping, Protocol

import numpy as np
from numpy.typing import NDArray


class Controller(Protocol):
    """Return nonnegative insulin doses in units per five-minute step."""

    def reset(self, patient_params: Mapping[str, Any]) -> None:
        """Reset controller state using the current patient's parameters."""
        ...

    def act(
        self, obs: NDArray[np.float64], info: Mapping[str, Any]
    ) -> float:
        """Choose an insulin dose from history and environment information."""
        ...
