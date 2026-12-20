"""Compare real BB serial and spawned-process evaluation outputs."""

from pathlib import Path


def test_serial_and_parallel_real_rollouts_match(tmp_path: Path) -> None:
    """Make worker scheduling irrelevant to metrics and raw trajectory files."""
    from src.evaluation import evaluate

    serial = evaluate("bb", "adult#001", seed=0, rollouts=2, days=1,
                      workers=1, output_root=tmp_path / "serial")
    parallel = evaluate("bb", "adult#001", seed=0, rollouts=2, days=1,
                        workers=2, output_root=tmp_path / "parallel")
    for name in ("summary.csv", "aggregate.json"):
        assert (serial / name).read_bytes() == (parallel / name).read_bytes()
    first = sorted((serial / "rollouts").glob("*.csv"))
    second = sorted((parallel / "rollouts").glob("*.csv"))
    assert len(first) == len(second) == 2
    for left, right in zip(first, second, strict=True):
        assert left.read_bytes() == right.read_bytes()
