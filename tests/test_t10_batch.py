"""Check T10 scheduling without launching a GPU job."""

import csv
from pathlib import Path
from typing import Any

import pytest

from scripts import t10_queue
from src import t10


def test_t10_batch_records_failures_and_prevents_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the failure and avoid a second launch into an existing log."""
    calls = []

    def fail(**kwargs: Any) -> None:
        calls.append(kwargs)
        raise RuntimeError("seed block exhausted")

    monkeypatch.setattr(t10, "train", fail)
    log = tmp_path / "training_runs.csv"
    with pytest.raises(RuntimeError, match="exhausted"):
        t10_queue.run_batch(["child#002"], log)
    with pytest.raises(FileExistsError):
        t10_queue.run_batch(["child#002"], log)
    assert len(calls) == 1
    assert calls[0]["patient"] == "child#002"
    assert calls[0]["device"] == "cuda"
    assert calls[0]["schedule"].epochs == 100
    assert calls[0]["repeat"] == 0
    rows = list(csv.DictReader(log.read_text().splitlines()))
    assert [row["status"] for row in rows] == ["started", "failed"]
    assert rows[0]["run_id"] == rows[1]["run_id"]
