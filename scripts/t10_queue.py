"""Run the six D010 RL-MA targets once the T09 GPU batch succeeds."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import yaml


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = yaml.safe_load((ROOT / "config/t10.yaml").read_text())


def ready_targets(log: Path) -> list[str]:
    """Require a completed T09 repeat with no unresolved failed attempts."""
    config = ROOT / "config/patients.yaml"
    groups = yaml.safe_load(config.read_text())["groups"]
    repeat = str(SETTINGS["repeat"])
    targets = [name for group in groups.values() for name in group["targets"]]
    required = set(targets) | {g["transfer_source"] for g in groups.values()}
    finished = set()
    failed = {}
    active = {}
    with log.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            patient = row["patient"]
            if patient not in required or row["repeat"] != repeat:
                continue
            if row["epochs"] != str(SETTINGS["epochs"]):
                raise RuntimeError(f"Unexpected T09 budget for {patient}")
            run_id = row["run_id"]
            status = row["status"]
            if patient in failed and run_id != failed[patient] + "_continued":
                raise RuntimeError(f"Unmatched T09 recovery for {patient}")
            if status == "started":
                finished.discard(patient)
                active[patient] = run_id
            elif (status == "completed" and row["exit_code"] == "0"
                  and active.get(patient) == run_id):
                failed.pop(patient, None)
                active.pop(patient)
                finished.add(patient)
            elif (status == "failed" and patient == "adolescent#002"
                  and patient not in failed and active.get(patient) == run_id):
                failed[patient] = active.pop(patient)
            else:
                raise RuntimeError(f"T09 did not succeed for {patient}")
    if failed:
        raise RuntimeError(f"T09 did not succeed for {next(iter(failed))}")
    return targets if finished == required else []


def _source_digest() -> str:
    files = [*ROOT.glob("src/**/*.py"), *ROOT.glob("config/*.yaml"),
             Path(__file__), ROOT / "scripts/export_policy.py",
             ROOT / "uv.lock"]
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run_batch(targets: list[str], log: Path) -> None:
    """Train serially, saving progress and stopping on a failed attempt."""
    from src.t10 import train
    from src.training import Schedule

    expected = _source_digest()
    schedule = Schedule(epochs=SETTINGS["epochs"])
    repeat = SETTINGS["repeat"]
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["utc", "patient", "repeat", "epochs",
                         "run_id", "status"])
        for patient in targets:
            run_id = datetime.now(timezone.utc).strftime("ma_%Y%m%dT%H%M%S%fZ")

            def record(status: str) -> None:
                stamp = datetime.now(timezone.utc).isoformat()
                writer.writerow([stamp, patient, repeat, schedule.epochs,
                                 run_id, status])
                stream.flush()

            record("started")
            try:
                if _source_digest() != expected:
                    raise RuntimeError("T10 code or configuration changed")
                train(patient=patient, repeat=repeat, schedule=schedule,
                      run_id=run_id, device="cuda")
            except BaseException:
                record("failed")
                raise
            record("completed")


def main() -> None:
    """Wait for T09, resume an interrupted GPU run or evaluate D006."""
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--wait-for", type=Path, metavar="T09_CSV")
    action.add_argument("--resume", metavar="RUN_ID")
    action.add_argument("--evaluate", metavar="RUN_ID")
    args = parser.parse_args()
    if args.wait_for:
        expected = _source_digest()
        print(f"Waiting for T09 completion in {args.wait_for}", flush=True)
        while not (targets := ready_targets(args.wait_for)):
            time.sleep(SETTINGS["poll_seconds"])
        if _source_digest() != expected:
            raise RuntimeError("T10 inputs changed while waiting")
        run_batch(targets, ROOT / "results/t10/training_runs.csv")
        return

    from src import t10
    from src.training import Schedule

    if args.evaluate:
        print(t10.evaluate_selected(args.evaluate))
    else:
        output, _ = t10._paths(ROOT, args.resume)
        metadata = json.loads((output / "metadata.json").read_text())
        t10.train(patient=metadata["patient"], repeat=metadata["repeat"],
                  schedule=Schedule(**metadata["schedule"]),
                  run_id=args.resume,
                  resume=True, device=metadata["hardware"]["device"])


if __name__ == "__main__":
    main()
