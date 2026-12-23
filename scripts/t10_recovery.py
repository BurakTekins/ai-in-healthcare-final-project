"""Watch the T10 queue and recover only confirmed D009 training exhaustion."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import pandas as pd
import torch
import yaml

from scripts.export_policy import export_policy
from scripts.t10_queue import ROOT, SETTINGS, _source_digest
from src import t10, training
from src.agents.sac_gru import SACGRU
from src.checkpoints import restore_epochs, save_epoch
from src.seeds import SeedBlock, seed_block


CONFIG = ROOT / "config/t10_recovery.json"
PLAN = json.loads(CONFIG.read_text())
ORDER = PLAN["order"]
REPEAT = SETTINGS["repeat"]
SCHEDULE = training.Schedule(epochs=SETTINGS["epochs"])
LOG = ROOT / "results/t10/training_runs.csv"
RUNTIME = ROOT / "runs/t10"
EXIT = RUNTIME / "queue_after_t09.exit"


def extension(patient: str, repeat: int, schedule: training.Schedule) -> SeedBlock:
    """Reserve one bounded supplemental interval per target and repeat zero."""
    groups = yaml.safe_load((training.CONFIG / "patients.yaml").read_text())["groups"]
    targets = [p for group in groups.values() for p in group["targets"]]
    if (sorted(ORDER) != sorted(targets) or patient not in ORDER
            or repeat != REPEAT or repeat != 0 or schedule != SCHEDULE):
        raise ValueError("Outside the T10 recovery plan")
    ranges = yaml.safe_load((training.CONFIG / "seeds.yaml").read_text())["ranges"]
    if PLAN["first_seed"] <= max(PLAN["previous_reservation_end"],
                                 *(v["end"] for v in ranges.values())):
        raise ValueError("Overlapping supplemental allocation")
    start = PLAN["first_seed"] + ORDER.index(patient) * PLAN["stride"]
    block = SeedBlock(start, start + PLAN["stride"] - 1)
    block.seed_at(schedule.epochs * (schedule.training_steps + 1) + 1)
    return block


def exhausted(patient: str, event: dict) -> bool:
    """Match the precise training guard, never a validation or CUDA failure."""
    block = seed_block("training", patient, REPEAT)
    try:
        block.seed_at(block.end - block.start + 1)
    except ValueError as error:
        return event.get("status") == "failed" and event.get("error") == repr(error)
    raise RuntimeError("Training guard unavailable")


def pending(records: list[dict]) -> tuple[int, str | None]:
    """Validate every start/end pair and return the first unresolved patient."""
    index = 0
    parent = None
    if len(records) % 2:
        raise ValueError("Training still active or missing terminal record")
    for start, end in zip(records[::2], records[1::2], strict=True):
        run = start["run_id"]
        if (index >= len(ORDER) or start["patient"] != ORDER[index]
                or start["repeat"] != str(REPEAT)
                or start["epochs"] != str(SCHEDULE.epochs)
                or start["status"] != "started"
                or any(start[k] != end[k] for k in ("patient", "run_id",
                                                    "epochs", "repeat"))
                or (parent and run != parent + "_continued")):
            raise ValueError("Unexpected T10 batch history")
        if end["status"] == "completed":
            index += 1
            parent = None
        elif end["status"] == "failed" and not parent:
            parent = run
        else:
            raise ValueError("Unexpected T10 terminal status")
    return index, parent


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore(
    agent: SACGRU, parent: Path, models: Path, metadata: dict, block: SeedBlock,
) -> tuple[list[dict], dict]:
    """Retain the full T10 replay chain, changing only the next reset counter."""
    if parent.resolve() == models.resolve():
        raise ValueError("Separate archives required")
    history = restore_epochs(agent, parent, metadata)
    count = len(history)
    if not 0 < count < agent.num_epochs:
        raise ValueError("Expected a partial training archive")
    extended = dict(metadata, continuation_of=parent.name,
                    completed_before=count, extension=asdict(block),
                    recovery_sha256=_hash(Path(__file__)), plan_sha256=_hash(CONFIG))
    if not models.exists():
        with TemporaryDirectory(dir=models.parent) as tmp:
            for i in range(count):
                name = f"itr_{i}.pt"
                state = torch.load(parent / name, weights_only=True,
                                   map_location="cpu", mmap=True)
                state["metadata"] = extended
                torch.save(state, Path(tmp) / name)
            Path(tmp).rename(models)
    total = len(list(models.glob("itr_*.pt")))
    if not count <= total <= agent.num_epochs:
        raise ValueError("Invalid continuation length")
    env = agent.training_env
    if total > count:
        env.block = block
    rows = restore_epochs(agent, models, extended)
    if rows[:count] != history:
        raise ValueError("Continuation disagrees with parent")
    if total == count:
        env.block = block
        env.seeds = dict.fromkeys(env.seeds, block.start)
    previous = block.start
    for row in rows[count:]:
        if (row["training_first_seed"] != previous + 1
                or not previous < row["training_seed"] < row["training_sensor"] <= block.end
                or row["training_sensor"] != row["training_seed"] + 1):
            raise ValueError("Invalid supplemental training sequence")
        previous = row["training_seed"]
    agent.training_env = t10.MealTrainingEnv(env)
    return rows, extended


def _metadata(patient: str, original: Path) -> dict:
    expected = training._metadata(patient, REPEAT, SCHEDULE, "cuda")
    expected["method"] = "rl_ma"
    for key in ("controllers", "t10", "patients"):
        path = training.CONFIG / f"{key}.yaml"
        expected["config"][key] = yaml.safe_load(path.read_text())
    for name in ("scripts/t10_queue.py", "scripts/export_policy.py"):
        expected["sha256"][name] = _hash(ROOT / name)
    if json.loads((original / "metadata.json").read_text()) != expected:
        raise ValueError("Original CUDA environment or T10 inputs changed")
    return expected


def _last_event(original: Path) -> dict:
    return json.loads((original / "attempts.jsonl").read_text().splitlines()[-1])


def _recover(patient: str, parent_id: str) -> None:
    original, parent = t10._paths(ROOT, parent_id)
    if not exhausted(patient, _last_event(original)):
        raise RuntimeError("Expected the exact D009 training failure")
    metadata = _metadata(patient, original)
    block = extension(patient, REPEAT, SCHEDULE)
    output, models = t10._paths(ROOT, parent_id + "_continued")
    torch.set_num_threads(training.SETTINGS["cpu_threads"])
    agent = training.build_agent(patient, REPEAT, SCHEDULE, "cuda")
    rows, extended = restore(agent, parent, models, metadata, block)
    output.mkdir(exist_ok=True)
    info = output / "metadata.json"
    if info.exists():
        if json.loads(info.read_text()) != extended:
            raise ValueError("Conflicting continuation metadata")
    else:
        info.write_text(json.dumps(extended, indent=2) + "\n")
    training._event(output, "resuming", parent=parent_id, completed=len(rows))
    try:
        for epoch in range(len(rows) + 1, SCHEDULE.epochs + 1):
            start = time.monotonic()
            row = dict(epoch=epoch, **training.train_epoch(agent))
            row.update(t10.validate(agent, epoch))
            row["epoch_seconds"] = time.monotonic() - start
            save_epoch(agent, models, row, extended)
            rows.append(row)
            training._event(output, "checkpoint", **row)
        pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
        choice = training.select_checkpoints(rows, models)
        (output / "selection.json").write_text(json.dumps(choice, indent=2))
        export_policy(models / f"itr_{choice['released'] - 1}.pt", models / "selected.pt")
    except BaseException as error:
        training._event(output, "failed", error=repr(error))
        raise
    training._event(output, "completed")


def _record(patient: str, run_id: str, status: str) -> None:
    with LOG.open("a", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow([datetime.now(timezone.utc).isoformat(),
                                     patient, REPEAT, SCHEDULE.epochs, run_id, status])


def _history() -> list[dict]:
    with LOG.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _fingerprint() -> tuple[str, str, str]:
    return _source_digest(), _hash(CONFIG), _hash(Path(__file__))


def watch() -> None:
    """Wait for the original shell exit marker and finish the same batch."""
    expected = _fingerprint()
    for patient in ORDER:
        extension(patient, REPEAT, SCHEDULE)
    print("Armed for", LOG, "waiting for", EXIT, flush=True)
    while not EXIT.exists() or not EXIT.read_text().strip():
        time.sleep(PLAN["poll_seconds"])
    code = int(EXIT.read_text())
    index, parent = pending(_history())
    if code == 0:
        if index != len(ORDER):
            raise RuntimeError("Unexpected early exit")
        print("Original batch completed without recovery")
        return
    if code != 1 or not parent:
        raise RuntimeError("Original queue did not exit on training exhaustion")
    while index < len(ORDER):
        if _fingerprint() != expected:
            raise RuntimeError("T10 inputs changed while waiting")
        patient = ORDER[index]
        if parent:
            original, _ = t10._paths(ROOT, parent)
            if not exhausted(patient, _last_event(original)):
                raise RuntimeError("Unrelated training failure, stopping")
            _metadata(patient, original)
            run_id = parent + "_continued"
        else:
            run_id = datetime.now(timezone.utc).strftime("ma_%Y%m%dT%H%M%S%fZ")
        _record(patient, run_id, "started")
        try:
            if parent:
                _recover(patient, parent)
            else:
                t10.train(patient, REPEAT, SCHEDULE, run_id, device="cuda")
        except BaseException as error:
            _record(patient, run_id, "failed")
            if parent or not exhausted(patient, dict(status="failed", error=repr(error))):
                raise
        else:
            _record(patient, run_id, "completed")
        index, parent = pending(_history())
    print("T10 batch completed", flush=True)


def main() -> None:
    """Check live metadata without updating the agent, or arm one watcher."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--check", metavar="RUN_ID")
    args = parser.parse_args()
    if args.check:
        output, models = t10._paths(ROOT, args.check)
        patient = json.loads((output / "metadata.json").read_text())["patient"]
        metadata = _metadata(patient, output)
        block = extension(patient, REPEAT, SCHEDULE)
        torch.set_num_threads(training.SETTINGS["cpu_threads"])
        agent = training.build_agent(patient, REPEAT, SCHEDULE, "cuda")
        rows = restore_epochs(agent, models, metadata)
        print(patient, len(rows), agent._n_train_steps_total, block)
        return
    with (RUNTIME / "recovery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        watch()


if __name__ == "__main__":
    main()
