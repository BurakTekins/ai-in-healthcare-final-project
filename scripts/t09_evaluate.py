"""Export fixed validation selections and run T06 on the T09 cohort."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
import yaml

from scripts.export_policy import export_policy
from src.evaluation import evaluate


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "rl_scratch"
MODELS = ROOT / "checkpoints"
GROUPS = yaml.safe_load((ROOT / "config/patients.yaml").read_text())["groups"]
TARGETS = [p for group in GROUPS.values() for p in group["targets"]]
SOURCES = [group["transfer_source"] for group in GROUPS.values()]
REPEAT = 0


def successful_runs(log: Path, patients: set[str], repeat: int) -> dict[str, str]:
    """Require a unique completed training run for each intended patient."""
    runs = {}
    with log.open(newline="") as stream:
        for row in csv.DictReader(stream):
            patient = row["patient"]
            if (patient in patients and row["repeat"] == str(repeat)
                    and row["status"] == "completed" and row["exit_code"] == "0"):
                if patient in runs:
                    raise ValueError(f"Duplicate completion for {patient}")
                runs[patient] = row["run_id"]
    if runs.keys() != patients:
        raise ValueError(f"Missing training for {patients - runs.keys()}")
    return runs


def checkpoint_plan(selection: dict, target: bool) -> dict[int, list[str]]:
    """Group rules by absolute epoch without using any test observation."""
    rules = ["released"]
    if target:
        rules.extend(["strict", "minimum_risk", "final"])
    plan = {}
    for rule in rules:
        epoch = selection[rule]
        if rule == "strict" and epoch is None:
            continue
        if type(epoch) is not int or not 1 <= epoch <= selection["final"]:
            raise ValueError(f"Invalid checkpoint for {rule}")
        plan.setdefault(epoch, []).append(rule)
    return plan


def export_models() -> list[dict]:
    """Save the policy inputs and full T11 source networks before testing."""
    runs = successful_runs(OUT / "training_runs.csv", set(TARGETS + SOURCES),
                           REPEAT)
    exports = MODELS / "t09"
    exports.mkdir(exist_ok=True)
    records = []
    for patient, run_id in runs.items():
        run = RESULTS / "t08" / run_id
        selection = json.loads((run / "selection.json").read_text())
        meta = json.loads((run / "metadata.json").read_text())
        if (meta["patient"] != patient or meta["repeat"] != REPEAT
                or meta["method"] != "rl_scratch"
                or selection["final"] != meta["schedule"]["epochs"]):
            raise ValueError(f"Inconsistent training metadata for {patient}")
        for epoch, rules in checkpoint_plan(selection, patient in TARGETS).items():
            source = MODELS / "t08" / run_id / f"itr_{epoch - 1}.pt"
            state = torch.load(source, weights_only=True, map_location="cpu")
            if state["metadata"] != meta or state["row"]["epoch"] != epoch:
                raise ValueError(f"Incorrect checkpoint {source}")
            name = patient.replace("#", "_")
            path = exports / f"{name}_epoch{epoch}.pt"
            if not path.exists():
                export_policy(source, path)
            saved = torch.load(path, weights_only=True, map_location="cpu")
            if saved["epoch"] != epoch or saved["metadata"] != meta:
                raise ValueError(f"Conflicting policy {path}")
            torch.testing.assert_close(saved["policy"], state["networks"]["policy"],
                                       rtol=0, atol=0)
            if patient in SOURCES:
                transfer = exports / f"{name}_transfer.pt"
                if not transfer.exists():
                    with transfer.open("xb") as stream:
                        torch.save(dict(epoch=epoch, metadata=meta,
                                        networks=state["networks"]), stream)
                loaded = torch.load(transfer, weights_only=True, map_location="cpu")
                if loaded["epoch"] != epoch or loaded["metadata"] != meta:
                    raise ValueError(f"Conflicting transfer model {transfer}")
                torch.testing.assert_close(loaded["networks"], state["networks"],
                                           rtol=0, atol=0)
            output = RESULTS if "released" in rules else RESULTS / f"t09_{rules[0]}"
            records.append(dict(
                patient=patient, repeat=REPEAT, role="target" if patient in TARGETS
                else "source", run_id=run_id, epoch=epoch, rules=rules,
                fallback=selection["fallback"], strict_available=selection["strict"]
                is not None, checkpoint=str(path.relative_to(ROOT)),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                transfer=str(transfer.relative_to(ROOT)) if patient in SOURCES else None,
                output_root=str(output.relative_to(ROOT)),
            ))
    plan = OUT / "checkpoint_plan.json"
    if plan.exists():
        if json.loads(plan.read_text()) != records:
            raise ValueError("Checkpoint plan changed")
    else:
        plan.write_text(json.dumps(records, indent=2) + "\n")
    return records


def main() -> None:
    """Run distinct checkpoints or the matched T05 PID inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--method", choices=["rl_scratch", "pid"], required=True)
    args = parser.parse_args()
    jobs = export_models() if args.method == "rl_scratch" else [
        dict(patient=p, output_root="results") for p in TARGETS
    ]
    errors = []
    for job in jobs:
        patient = job["patient"]
        root = ROOT / job["output_root"]
        directory = root / args.method / patient / f"seed{REPEAT}"
        if directory.exists():
            print("Retained", directory, flush=True)
            continue
        if args.method == "pid":
            inputs = {"gains_file": RESULTS / "pid_gains.csv"}
        else:
            inputs = {"checkpoint": ROOT / job["checkpoint"]}
        print("Starting", directory, flush=True)
        try:
            evaluate(args.method, patient, REPEAT, workers=args.workers,
                     output_root=root, **inputs)
        except (RuntimeError, ValueError, OSError) as error:
            print("Retained error", directory, repr(error), flush=True)
            errors.append(str(directory))
    if errors:
        raise RuntimeError(f"Inspect T06 error manifests in {errors}")


if __name__ == "__main__":
    main()
