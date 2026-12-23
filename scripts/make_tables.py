"""Regenerate our Table 1 and the T12 significance tests from raw results."""

import argparse
from pathlib import Path

from src.tables import (
    ROOT,
    check_coverage,
    cohort_sources,
    load_rollouts,
    run_comparisons,
    table1,
    table_settings,
    to_markdown,
    with_paper,
)


def _source_present(source: dict, root: Path) -> bool:
    """Report whether one configured arm's result files exist."""
    path = root / source["path"]
    if source.get("kind", "table") == "t06":
        return (path / source["method"]).is_dir()
    return path.is_file()


def main() -> None:
    """Build the configured cohort's tables and write them to results/."""
    settings = table_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", default="core",
                        choices=sorted(settings["cohorts"]))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--suffix", default="",
                        help="Appended to each output file name")
    parser.add_argument("--skip-missing", action="store_true",
                        help="Omit arms whose result files are not present")
    args = parser.parse_args()

    patients = settings["cohorts"][args.cohort]
    configured = cohort_sources(settings, args.cohort)
    sources = configured
    if args.skip_missing:
        sources = [
            source for source in sources
            if _source_present(source, args.root)
        ]
        omitted = [
            source["method"] for source in configured
            if source not in sources
        ]
        if omitted:
            print(f"omitted arms without results: {', '.join(omitted)}")
    rollouts = load_rollouts(sources, root=args.root, patients=patients)
    check_coverage(rollouts, settings["cohort_patients"][args.cohort])
    table = with_paper(
        table1(rollouts, methods=settings["methods"]), settings["paper"]
    )
    tests = run_comparisons(rollouts, settings["comparisons"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"table1_ours{args.suffix}"
    table.to_csv(args.output_dir / f"{stem}.csv", index=False)
    heading = (
        f"# Our Table 1 ({args.cohort} cohort, "
        f"{int(table['patients'].max())} patients)\n\n"
    )
    (args.output_dir / f"{stem}.md").write_text(
        heading + to_markdown(table) + "\n", encoding="utf-8"
    )
    tests.to_csv(args.output_dir / f"stat_tests{args.suffix}.csv", index=False)
    print(args.output_dir / f"{stem}.csv")
    print(args.output_dir / f"stat_tests{args.suffix}.csv")


if __name__ == "__main__":
    main()
