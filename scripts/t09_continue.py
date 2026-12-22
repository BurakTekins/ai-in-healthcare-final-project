"""Recover the D009-exhausted T09 run without changing the original archive."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import time

import torch
import yaml

from src import training
from src.agents.sac_gru import SACGRU
from src.checkpoints import restore_epochs, save_epoch
from src.seeds import SeedBlock
from src.training import Schedule


CONFIG = training.CONFIG / "t09_continuation.yaml"
PLAN = yaml.safe_load(CONFIG.read_text())
ROOT = training.ROOT


def extension_block(
    patient: str, repeat: int, schedule: Schedule, completed: int,
) -> SeedBlock:
    """Reserve every epoch reset, possible terminal reset and last sensor."""
    if (patient != PLAN["patient"] or repeat != PLAN["repeat"]
            or schedule != Schedule(epochs=PLAN["epochs"])
            or completed != PLAN["completed_epochs"]):
        raise ValueError("Run outside the T09 supplemental allocation")
    path = training.CONFIG / "seeds.yaml"
    ranges = yaml.safe_load(path.read_text())["ranges"]
    block = SeedBlock(**PLAN["extension"])
    if block.start <= max(item["end"] for item in ranges.values()):
        raise ValueError("Supplemental block overlaps the original allocation")
    resets = (schedule.epochs - completed) * (schedule.training_steps + 1)
    block.seed_at(resets + 1)
    return block


def restore_continuation(
    agent: SACGRU, parent: Path, models: Path, metadata: dict,
    block: SeedBlock, completed: int,
) -> tuple[list[dict], dict]:
    """Verify the parent, then build or resume a separate checkpoint chain."""
    if parent.resolve() == models.resolve() or completed < 1:
        raise ValueError("Expected separate continuation and parent archives")
    if len(list(parent.glob("itr_*.pt"))) != completed:
        raise ValueError("Incomplete or unexpected parent archive")
    rows = restore_epochs(agent, parent, metadata)
    extended = dict(
        metadata, extension=asdict(block), continuation_of=parent.name,
        completed_before=completed,
        recovery_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        plan_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
    )
    env = agent.training_env
    if not models.exists():
        # Retain all replay deltas and the zero-based indices used by D006.
        # The copies carry the new lineage. Parent files remain immutable.
        with tempfile.TemporaryDirectory(dir=models.parent) as temp:
            for index in range(completed):
                name = f"itr_{index}.pt"
                state = torch.load(parent / name, map_location="cpu",
                                   weights_only=True, mmap=True)
                state["metadata"] = extended
                torch.save(state, Path(temp) / name)
            Path(temp).rename(models)
    count = len(list(models.glob("itr_*.pt")))
    if count < completed or count > agent.num_epochs:
        raise ValueError("Unexpected continuation checkpoint count")
    if count > completed:
        env.block = block
    restored = restore_epochs(agent, models, extended)
    if restored[:completed] != rows:
        raise ValueError("Parent and continuation histories disagree")
    if count == completed:
        # Only the next training reset moves. Keep validation and RNG state.
        env.block = block
        env.seeds = dict.fromkeys(env.seeds, block.start)
    previous = block.start
    for row in restored[completed:]:
        if not (previous + 1 == row["training_first_seed"]
                <= row["training_seed"] < row["training_sensor"] <= block.end
                and row["training_sensor"] == row["training_seed"] + 1):
            raise ValueError("Invalid supplemental training sequence")
        previous = row["training_seed"]
    return restored, extended


def main() -> None:
    """Validate the historical failure and continue at the next full epoch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    patient, repeat = PLAN["patient"], PLAN["repeat"]
    completed = PLAN["completed_epochs"]
    schedule = Schedule(epochs=PLAN["epochs"])
    block = extension_block(patient, repeat, schedule, completed)
    source = PLAN["parent_run"]
    run_id = source + "_continued"
    results = ROOT / "results/t08"
    checkpoints = ROOT / "checkpoints/t08"
    original = results / source
    output = results / run_id
    models = checkpoints / run_id
    metadata = training._metadata(patient, repeat, schedule, "cuda")
    if json.loads((original / "metadata.json").read_text()) != metadata:
        raise ValueError("Original run metadata changed")
    events = (original / "attempts.jsonl").read_text().splitlines()
    failure = json.loads(events[-1])
    if (failure["status"] != "failed"
            or "Seed block exhausted" not in failure["error"]):
        raise ValueError("The original run did not stop on D009 exhaustion")
    torch.set_num_threads(training.SETTINGS["cpu_threads"])
    agent = training.build_agent(patient, repeat, schedule, device="cuda")
    if args.check_only:
        rows = restore_epochs(agent, checkpoints / source, metadata)
        if len(rows) != completed:
            raise ValueError("Unexpected parent epoch")
        print(f"Verified {completed} checkpoints, "
              f"{agent._n_train_steps_total} updates, "
              f"{agent.replay_buffer.num_steps_can_sample()} samples")
        return
    rows, extended = restore_continuation(
        agent, checkpoints / source, models, metadata, block, completed,
    )
    output.mkdir(exist_ok=True)
    info = output / "metadata.json"
    if info.exists():
        if json.loads(info.read_text()) != extended:
            raise ValueError("Continuation settings changed")
    else:
        info.write_text(json.dumps(extended, indent=2) + "\n")
    log = ROOT / "results/rl_scratch/training_runs.csv"

    def record(status: str, code: str) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with log.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(
                [stamp, patient, repeat, schedule.epochs, run_id, status, code]
            )

    record("started", "")
    training._event(output, "resuming", parent=source, completed=len(rows))
    try:
        training._publish(rows, output, models, patient)
        for epoch in range(len(rows) + 1, schedule.epochs + 1):
            start = time.monotonic()
            row = dict(epoch=epoch, **training.train_epoch(agent))
            row.update(training.validate(agent, epoch))
            row["epoch_seconds"] = time.monotonic() - start
            save_epoch(agent, models, row, extended)
            rows.append(row)
            training._publish(rows, output, models, patient)
            training._event(output, "checkpoint", **row)
    except BaseException as error:
        training._event(output, "failed", error=repr(error))
        record("failed", "1")
        raise
    training._event(output, "completed")
    record("completed", "0")


if __name__ == "__main__":
    main()
