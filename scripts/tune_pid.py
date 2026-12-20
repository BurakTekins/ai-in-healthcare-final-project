"""Plan or explicitly run a validation-only per-patient PID gain search."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping

import yaml

from src.env import CONFIG_PATH as ENV_CONFIG_PATH
from src.pid_tuning import (
    AXES, MINUTES_PER_DAY, ROOT, load_search_settings, search_gains,
    validation_seeds,
)

GAIN_COLUMNS = (
    "method", "patient", "repeat", "kp", "ki", "kd", "setpoint",
    "validation_median_risk", "validation_rollouts", "validation_seeds",
    "days", "search_rounds", "source_run", "code_revision",
)


def append_selected_gains(
    selected: Mapping[str, Any], path: Path, source_run: str, revision: str,
) -> None:
    """Append a completed selection while preserving all existing run rows."""
    exists = path.exists()
    if exists:
        with path.open(newline="", encoding="utf-8") as stream:
            if next(csv.reader(stream), None) != list(GAIN_COLUMNS):
                raise ValueError(
                    "Existing gains CSV has an incompatible schema"
                )
    row = dict(selected, source_run=source_run, code_revision=revision)
    row["validation_seeds"] = json.dumps(selected["validation_seeds"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=GAIN_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    """Print a search plan unless the caller explicitly requests execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("pid", "pid_ma"), required=True)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--run", action="store_true",
                        help="Execute the full search; plan only by default")
    parser.add_argument("--output-dir", type=Path,
                        help="New run directory; required with --run")
    parser.add_argument("--gains-output", type=Path,
                        default=ROOT / "results/pid_gains.csv")
    args = parser.parse_args()
    settings = load_search_settings()
    seeds = validation_seeds(
        args.patient, args.repeat, settings["validation_rollouts"]
    )
    with ENV_CONFIG_PATH.open(encoding="utf-8") as stream:
        minutes = yaml.safe_load(stream)["sample_minutes"]
    initial_count = 1
    for axis in AXES:
        initial_count *= len(settings["initial_grid"][axis])
    candidates = [initial_count] + [settings["refinement_points"] ** 3] * (
        settings["rounds"] - 1
    )
    if not args.run:
        print(json.dumps({
            "status": "plan_only", "method": args.method,
            "patient": args.patient, "repeat": args.repeat,
            "round_candidates": candidates, "validation_seeds": seeds,
            "validation_rollouts": settings["validation_rollouts"],
            "days": settings["days"],
            "total_simulator_steps": sum(candidates) * len(seeds)
            * settings["days"] * MINUTES_PER_DAY // minutes,
        }, indent=2))
        return
    if args.output_dir is None:
        parser.error("--run requires a new --output-dir to retain run records")
    result = search_gains(
        args.method, args.patient, args.repeat, args.output_dir,
    )
    manifest = json.loads((args.output_dir / "run.json").read_text())
    directory = args.output_dir.resolve()
    try:
        source_run = str(directory.relative_to(ROOT))
    except ValueError:
        source_run = str(directory)
    append_selected_gains(
        result, args.gains_output, source_run, manifest["code_revision"],
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
