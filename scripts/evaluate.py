"""Evaluate a controller on independent, paired D009 test scenarios."""

import argparse
from pathlib import Path

from src.evaluation import METHODS, ROOT, evaluate, evaluation_settings


def main() -> None:
    """Run the documented test protocol and print its output directory."""
    settings = evaluation_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--seed", type=int, default=0,
                        help="Independent repeat index: 0, 1 or 2")
    parser.add_argument("--rollouts", type=int, default=settings["rollouts"])
    parser.add_argument("--days", type=int, default=settings["days"])
    parser.add_argument("--workers", type=int, default=settings["workers"])
    parser.add_argument("--output-root", type=Path, default=ROOT / "results")
    parser.add_argument("--gains-file", type=Path)
    parser.add_argument("--gains-run")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    directory = evaluate(
        method=args.method, patient=args.patient, seed=args.seed,
        rollouts=args.rollouts, days=args.days, workers=args.workers,
        output_root=args.output_root, gains_file=args.gains_file,
        gains_run=args.gains_run, checkpoint=args.checkpoint,
    )
    print(directory)


if __name__ == "__main__":
    main()
