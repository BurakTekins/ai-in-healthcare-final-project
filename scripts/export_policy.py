"""Export a T08 checkpoint for the T06 evaluation harness."""

import argparse
from pathlib import Path

import torch


def export_policy(source: Path, target: Path) -> None:
    """Copy only the policy and provenance to a new CPU checkpoint."""
    snapshot = torch.load(source, map_location="cpu", weights_only=True)
    policy = snapshot["networks"]["policy"]
    if not isinstance(policy, dict) or not policy or not all(
        isinstance(value, torch.Tensor) and torch.isfinite(value).all()
        for value in policy.values()
    ):
        raise ValueError("Expected a nonempty policy with finite weights")
    payload = {
        "policy": policy,
        "epoch": snapshot["row"]["epoch"],
        "metadata": snapshot["metadata"],
    }
    with target.open("xb") as stream:
        torch.save(payload, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    export_policy(args.source, args.target)
