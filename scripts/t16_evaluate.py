"""Preview or explicitly run the paired D013 carbohydrate extension."""

import argparse
import json
from pathlib import Path

from src.evaluation import ROOT, evaluation_settings
from src.t16 import load_plan, run_experiment, settings, write_report


def main() -> None:
    """Keep full simulations behind --run; default to a read-only preview."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=ROOT,
                        help="Checkout with T09 checkpoints and raw results")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results/t16")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rollouts", type=int)
    parser.add_argument("--days", type=int)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--no-reuse-baseline", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        if args.run:
            parser.error("--report-only cannot be combined with --run")
        write_report(args.output_dir)
        return
    if args.run:
        run_experiment(args.store, args.output_dir, args.workers,
                       args.rollouts, args.days, not args.no_reuse_baseline)
        return
    budget = evaluation_settings()
    plan = load_plan(args.store, verify=args.check_inputs)
    print(json.dumps(dict(
        status="inputs_verified" if args.check_inputs else "preview_only",
        rollouts=(budget["rollouts"] if args.rollouts is None
                  else args.rollouts),
        days=budget["days"] if args.days is None else args.days,
        settings=settings(),
        plan=[dict(row, checkpoint=str(row["checkpoint"]),
                   available=row["checkpoint"].is_file()) for row in plan],
    ), indent=2))


if __name__ == "__main__":
    main()
