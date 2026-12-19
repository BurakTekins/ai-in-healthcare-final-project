"""Plot the Magni risk function for comparison with the paper's Figure 1."""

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

from src.metrics import CONFIG_PATH, magni_risk


ROOT = Path(__file__).resolve().parents[1]
# The paper states risk(70) = risk(280) = 25.
REFERENCE_POINTS = (70.0, 280.0)


def main() -> None:
    """Save the risk curve and provenance, preserving prior outputs."""
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    figure_settings = settings["risk_figure"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "figures/fig1_magni_risk.png",
    )
    parser.add_argument(
        "--summary", type=Path, default=ROOT / "results/t03_risk.json",
    )
    args = parser.parse_args()
    for path in (args.output, args.summary):
        if path.exists():
            raise FileExistsError(
                f"Preserve existing output; choose a new path: {path}"
            )
    if args.output.resolve() == args.summary.resolve():
        raise ValueError("Figure and summary must have different paths")
    glucose = np.linspace(
        figure_settings["min_glucose"],
        figure_settings["max_glucose"],
        figure_settings["points"],
    )
    risk = magni_risk(glucose)
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(glucose, risk, color="tab:red")
    axis.axvspan(
        settings["euglycemic_low"], settings["euglycemic_high"],
        alpha=0.12, color="green", label="Euglycemic (70–180 mg/dL)",
    )
    for point in REFERENCE_POINTS:
        axis.plot(point, magni_risk([point])[0], "ko", markersize=4)
    axis.set(
        xlabel="Blood glucose (mg/dL)", ylabel="Magni risk",
        title="Magni risk function (paper Figure 1)",
        xlim=(figure_settings["min_glucose"], figure_settings["max_glucose"]),
        ylim=(0, None),
    )
    axis.legend()
    figure.tight_layout()
    summary = {
        "minimum_risk": float(risk.min()),
        "minimum_risk_glucose_mg_dl": float(glucose[risk.argmin()]),
        "reference_points": {
            str(point): float(magni_risk([point])[0])
            for point in REFERENCE_POINTS
        },
        "risk_at": {
            str(value): float(magni_risk([value])[0])
            for value in (5, 10, 40, 70, 100, 180, 250, 400, 600)
        },
    }
    code_paths = [
        "src/metrics.py", "config/metrics.yaml", "scripts/plot_risk.py",
        "uv.lock",
    ]
    provenance = {
        "purpose": "Risk function sanity check; no glucose simulation",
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
        "file_sha256": {
            path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for path in code_paths
        },
        "packages": {
            package.metadata["Name"]: package.version
            for package in distributions()
        },
        "curve": summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=150)
    plt.close(figure)
    with args.summary.open("x", encoding="utf-8") as stream:
        json.dump(provenance, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
