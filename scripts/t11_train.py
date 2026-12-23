"""Preflight or explicitly run the six T11 targets."""

import argparse
import os
from pathlib import Path

from src import training
from src.t11 import EPOCHS, SETTINGS, TARGETS, source_path, train_target


def main() -> None:
    """Check all input hashes before allocating GPU training work."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--store", type=Path, default=training.ROOT)
    parser.add_argument("--patient", choices=list(TARGETS))
    parser.add_argument("--stop-after", type=int, choices=range(1, EPOCHS + 1))
    args = parser.parse_args()
    upstream = Path(os.environ["RL4BG_ROOT"]).resolve()
    if training._revision(upstream) != SETTINGS["upstream"]:
        raise ValueError("Unexpected RL4BG revision")
    patients = [args.patient] if args.patient else list(TARGETS)
    sources = {p: source_path(p) for p in patients}
    print(f"Verified {len(sources)} targets for {EPOCHS} epochs", flush=True)
    if not args.run:
        return
    if args.stop_after and not args.patient:
        parser.error("--stop-after requires --patient")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before training")
    for patient, path in sources.items():
        print(patient, flush=True)
        train_target(patient, path, training.Schedule(epochs=EPOCHS), "cuda",
                     args.store, training.ROOT / "runs/t11", args.stop_after)


if __name__ == "__main__":
    main()
