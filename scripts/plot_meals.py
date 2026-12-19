"""Plot simulated meal times and sizes and summarize daily carbohydrates."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timedelta, timezone
from importlib.metadata import distributions
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from bgp.simglucose.simulation.scenario_gen import harris_benedict

from src.meals import CONFIG_PATH, meal_scenario


ROOT = Path(__file__).resolve().parents[1]
MAIN_PROBABILITY = 0.95
SNACK_PROBABILITY = 0.3
ACTIVITY_FACTOR = 1.2
BIN_MINUTES = 15


def main() -> None:
    """Save the meal distribution and provenance, preserving prior outputs."""
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)["validation"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "figures/meal_distribution.png",
    )
    parser.add_argument(
        "--summary", type=Path, default=ROOT / "results/t02_meals.json",
    )
    args = parser.parse_args()
    for path in (args.output, args.summary):
        if path.exists():
            raise FileExistsError(
                f"Preserve existing output; choose a new path: {path}"
            )
    if args.output.resolve() == args.summary.resolve():
        raise ValueError("Figure and summary must have different paths")
    patients = settings["patients"]
    days = settings["days"]
    figure, axes = plt.subplots(
        2, len(patients), figsize=(4 * len(patients), 6),
        sharex=True, sharey="row", squeeze=False,
    )
    summaries = {}
    for column, patient in enumerate(patients):
        scenario = meal_scenario(patient, settings["seed"])
        times: list[float] = []
        amounts: list[float] = []
        daily = []
        for day in range(days):
            scenario.get_action(scenario.start_time + timedelta(days=day))
            meals = scenario.scenario["meal"]
            times.extend(meals["time"])
            amounts.extend(meals["amount"])
            daily.append(sum(meals["amount"]))
        breakfast, lunch, dinner, snack = harris_benedict(
            scenario.bw, scenario.kind
        )
        main_meals = breakfast + lunch + dinner
        all_slots = main_meals + 3 * snack
        expected = (
            MAIN_PROBABILITY * main_meals + SNACK_PROBABILITY * 3 * snack
        )
        summaries[patient] = {
            "body_weight_kg": scenario.bw,
            "simulated_mean_daily_carbs_g": float(np.mean(daily)),
            "simulated_std_daily_carbs_g": float(np.std(daily)),
            "expected_daily_carbs_g": expected,
            "all_slots_daily_carbs_g": all_slots,
            "expected_carbs_without_activity_factor_g": (
                all_slots / ACTIVITY_FACTOR
            ),
            "mean_meals_per_day": len(times) / days,
        }
        hours = np.asarray(times) / 60
        axes[0, column].hist(
            hours, bins=np.arange(0, 24 + BIN_MINUTES / 60, BIN_MINUTES / 60)
        )
        axes[0, column].set_title(patient)
        axes[1, column].scatter(hours, amounts, s=4, alpha=0.25)
        axes[1, column].set_xlabel("Time of day (hours)")
        axes[1, column].set_xticks(range(0, 25, 4))
    axes[0, 0].set_ylabel(f"Meals per {BIN_MINUTES} minutes")
    axes[1, 0].set_ylabel("Carbohydrates per meal (g)")
    figure.suptitle(f"Generated meals over {days:,} simulated days")
    figure.tight_layout()
    code_paths = [
        "src/meals.py", "config/meals.yaml", "config/env.yaml",
        "scripts/plot_meals.py", "uv.lock",
    ]
    provenance = {
        "purpose": "Meal generator validation; no glucose simulation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "settings": settings,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "code_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "working_tree_status": subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True
        ).splitlines(),
        "upstream_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.environ["RL4BG_ROOT"], text=True,
        ).strip(),
        "file_sha256": {
            path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for path in code_paths
        },
        "packages": {
            package.metadata["Name"]: package.version
            for package in distributions()
        },
        "patients": summaries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=150)
    plt.close(figure)
    with args.summary.open("x", encoding="utf-8") as stream:
        json.dump(provenance, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
