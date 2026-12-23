"""Prepare a local Colab archive with shallow code provenance and T09 inputs."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from src import training
from src.t11 import SETTINGS, TARGETS, digest, source_path


ROOT = training.ROOT
NOTEBOOK = ROOT / "notebooks/t11_colab.ipynb"


def inputs(root: Path) -> list[Path]:
    """Allow only project code, configuration, test files and D010 sources."""
    patterns = (
        ".gitignore", ".env.example", ".python-version", "uv.lock", "pyproject.toml",
        "src/**/*.py", "scripts/*.py", "tests/*.py", "config/*.yaml",
        "config/*.csv", "checkpoints/t09/*_001_transfer.pt",
    )
    return sorted(p for pattern in patterns for p in root.glob(pattern)
                  if p.is_file() and not p.is_symlink())


def verify_notebook(notebook: dict) -> None:
    """Compile every Python cell before packaging."""
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"cell_{index}", "exec")


def snapshot(repo: Path, destination: Path, archive: ZipFile, prefix: str) -> None:
    """Include the current commit without remote URLs, reflogs or credentials."""
    revision = training._revision(repo)
    subprocess.run(["git", "init", "-q", str(destination)], check=True)
    subprocess.run(["git", "fetch", "-q", "--depth=1", "--no-tags",
                    str(repo), revision], cwd=destination, check=True)
    subprocess.run(["git", "checkout", "-q", "--detach", revision],
                   cwd=destination, check=True)
    archive.mkdir(prefix + ".git/refs/")
    for path in destination.rglob("*"):
        rel = path.relative_to(destination)
        if not path.is_file():
            continue
        if rel.parts[0] == ".git":
            if rel.parts[1] not in {"objects", "HEAD", "shallow", "index", "config"}:
                continue
        elif not prefix:
            continue
        archive.write(path, prefix + rel.as_posix())


def main() -> None:
    """Create a fresh archive and print its digest without uploading it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify_notebook(json.loads(NOTEBOOK.read_text()))
    vendor = ROOT / "vendor/RL4BG"
    if training._revision(vendor) != SETTINGS["upstream"] or subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=vendor
    ):
        raise ValueError("Expected a clean pinned RL4BG checkout")
    sources = {source_path(p) for p in TARGETS}
    files = inputs(ROOT)
    if {p for p in files if p.suffix == ".pt"} != sources:
        raise ValueError("Unexpected transfer files")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp, ZipFile(args.output, "x", ZIP_DEFLATED) as archive:
        snapshot(ROOT, Path(temp) / "project", archive, "")
        snapshot(vendor, Path(temp) / "vendor", archive, "vendor/RL4BG/")
        for path in files:
            archive.write(path, path.relative_to(ROOT))
    print(args.output, digest(args.output))


if __name__ == "__main__":
    main()
