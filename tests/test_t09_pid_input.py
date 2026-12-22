"""Check the matched PID entry point uses the approved T05 table."""

from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from scripts import t09_evaluate


def test_pid_uses_frozen_t05_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Never consume partial candidates from a failed tuning run."""
    monkeypatch.setattr(t09_evaluate, "ROOT", tmp_path)
    monkeypatch.setattr(t09_evaluate, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(sys, "argv", ["t09_evaluate", "--method", "pid",
                                     "--workers", "2"])
    with patch.object(t09_evaluate, "evaluate") as evaluate:
        t09_evaluate.main()
    assert len(evaluate.call_args_list) == 6
    for call, patient in zip(evaluate.call_args_list, t09_evaluate.TARGETS):
        assert call.args == ("pid", patient, 0)
        assert call.kwargs["gains_file"] == tmp_path / "results/pid_gains.csv"
