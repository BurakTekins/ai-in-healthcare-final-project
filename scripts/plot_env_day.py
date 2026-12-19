"""Plot zero-insulin and basal-only simulator sanity trajectories."""

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from bgp.simglucose.simulation.scenario import CustomScenario

from src.env import BGEnv, CONFIG_PATH


ROOT = Path(__file__).resolve().parents[1]
MINUTES_PER_DAY = 1440


def main() -> None:
    """Save a one-day figure and provenance, preserving prior outputs."""
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    defaults = settings["sanity_check"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", default=defaults["patient"])
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "figures/t01_glucose_sanity.png",
    )
    parser.add_argument(
        "--summary", type=Path, default=ROOT / "results/t01_sanity.json",
    )
    args = parser.parse_args()
    for path in (args.output, args.summary):
        if path.exists():
            raise FileExistsError(
                f"Preserve existing output; choose a new path: {path}"
            )
    if args.output.resolve() == args.summary.resolve():
        raise ValueError("Figure and summary must have different paths")
    sample_minutes = settings["sample_minutes"]
    steps = defaults["days"] * MINUTES_PER_DAY // sample_minutes
    hours = np.arange(steps + 1) * sample_minutes / 60
    figure, axis = plt.subplots(figsize=(9, 4.5))
    summaries = {}
    for condition in ("zero_insulin", "basal_only"):
        no_meals = CustomScenario(datetime(2018, 1, 1), [(0, 0.0)])
        env = BGEnv(args.patient, args.seed, no_meals)
        env.set_reward_mode("evaluation")
        _, info = env.reset()
        initial = info
        dose = info["patient_params"]["basal"] * sample_minutes
        if condition == "zero_insulin":
            dose = 0.0
        glucose = [info["bg"]]
        terminal_steps = []
        for step in range(steps):
            _, _, terminated, _, info = env.step(dose)
            glucose.append(info["bg"])
            if terminated:
                terminal_steps.append(step + 1)
        axis.plot(hours, glucose, label=condition.replace("_", " "))
        summaries[condition] = {
            "initial_bg_mg_dl": glucose[0],
            "final_bg_mg_dl": glucose[-1],
            "min_bg_mg_dl": min(glucose),
            "max_bg_mg_dl": max(glucose),
            "requested_dose_u_per_step": dose,
            "terminal_steps": terminal_steps,
            "steps": steps,
            "initial_time": initial["time"].isoformat(),
            "final_time": info["time"].isoformat(),
            "effective_seeds": initial["seeds"],
            "patient_params": initial["patient_params"],
        }
    axis.axhspan(70, 180, alpha=0.12, color="green", label="70–180 mg/dL")
    axis.set(
        xlabel="Elapsed time (hours)", ylabel="Blood glucose (mg/dL)",
        title=f"Simulator sanity check: {args.patient}, no meals",
    )
    axis.legend()
    figure.tight_layout()
    code_paths = [
        "src/env.py", "config/env.yaml", "scripts/plot_env_day.py", "uv.lock",
    ]
    provenance = {
        "purpose": (
            "Simulator sanity check; no training or replication experiment"
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "patient": args.patient,
        "seed": args.seed,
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
            cwd=env.upstream.source_dir, text=True,
        ).strip(),
        "file_sha256": {
            path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for path in code_paths
        },
        "packages": {
            package.metadata["Name"]: package.version
            for package in distributions()
        },
        "conditions": summaries,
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
