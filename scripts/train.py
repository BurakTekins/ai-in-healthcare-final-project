"""Train or resume a single T08 RL-Scratch run from the project root."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.seeds import seed_block
from src.training import Schedule, run_training


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Validate the patient, independent repeat and run identifier."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["rl_scratch"], required=True)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--seed", type=int, required=True, help="D009 repeat")
    parser.add_argument("--epochs", type=int, default=Schedule().epochs)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", metavar="RUN_ID")
    args = parser.parse_args(argv)
    try:
        seed_block("training", args.patient, args.seed)
        Schedule(epochs=args.epochs)
    except ValueError as error:
        parser.error(str(error))
    if args.resume is not None and not re.fullmatch(r"[\w-]+", args.resume):
        parser.error("Use a run identifier without directory components")
    return args


def main() -> None:
    """Create a unique run or resume the requested one."""
    args = parse_args()
    prefix = "gpu_" if args.device == "cuda" else ""
    run_id = args.resume or prefix + datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    print(f"Run ID: {run_id}", flush=True)
    run_training(
        patient=args.patient, repeat=args.seed,
        schedule=Schedule(epochs=args.epochs),
        run_id=run_id, resume=args.resume is not None, device=args.device,
    )


if __name__ == "__main__":
    main()
