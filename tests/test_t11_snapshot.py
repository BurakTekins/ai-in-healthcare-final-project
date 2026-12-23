"""Ensure the unpacked training code has independent Git provenance."""

from pathlib import Path
import subprocess
from zipfile import ZipFile

from scripts.t11_package import snapshot


def test_snapshot_preserves_checkout_root(tmp_path: Path) -> None:
    """Git must resolve the extracted repo even with no local branch refs."""
    repo = Path(__file__).resolve().parents[1]
    path = tmp_path / "bundle.zip"
    with ZipFile(path, "x") as output:
        snapshot(repo, tmp_path / "git", output, "")
    extracted = tmp_path / "extracted"
    with ZipFile(path) as archive:
        archive.extractall(extracted)
    assert Path(subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=extracted, text=True,
    ).strip()) == extracted
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo) == (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=extracted)
    )
