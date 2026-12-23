"""Verify the December 23 T4 archive and stage a separate RTX resume copy."""

import argparse
import json
from pathlib import Path
import shutil
from typing import Any
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from src import training
from src.checkpoints import restore_epochs
from src.t11 import (
    EPOCHS, GROUPS, REPEAT, SETTINGS, build_transfer, digest, source_for,
    source_path,
)


ROOT = training.ROOT
ARCHIVE_SHA256 = "3ab8456bc0e622c1e1d9875c4dd135db30b4ede4584456643ab2b158f519a604"
HISTORY = {"child#002": EPOCHS, "child#003": 21}
SCHEDULE = training.Schedule(epochs=EPOCHS)


def check_runtime(original: dict, local: dict) -> None:
    """Allow only the specific T4 to 4070 migration on the same Python minor."""
    old, new = original["hardware"], local["hardware"]
    if (old["gpu"] != "Tesla T4" or new["gpu"] != "NVIDIA GeForce RTX 4070 Laptop GPU"
            or old["device"] != "cuda" or not original["python"].startswith("3.12.")
            or not local["python"].startswith("3.12.")):
        raise ValueError("Unexpected transfer endpoints")
    allowed = dict(original, python=local["python"], platform=local["platform"],
                   hardware=dict(old, gpu=new["gpu"], driver=new["driver"]))
    if allowed != local:
        raise ValueError("Colab and local training inputs differ")


def load(path: Path) -> dict:
    """Load only tensor-safe checkpoint data."""
    return torch.load(path, weights_only=True, map_location="cpu")


def _identical(left: Any, right: Any) -> None:
    if type(left) is not type(right):
        raise ValueError("Checkpoint field type changed")
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError("Checkpoint fields changed")
        for key in left:
            _identical(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        for a, b in zip(left, right, strict=True):
            _identical(a, b)
    elif left != right:
        raise ValueError("Checkpoint scalar changed")


def copy_state(src: Path, dest: Path, original: dict, local: dict) -> None:
    """Repackage an immutable parent in a new local resume chain."""
    state = load(src)
    if state["metadata"] != original:
        raise ValueError(f"Wrong metadata in {src}")
    state["metadata"] = local
    with dest.open("xb") as stream:
        torch.save(state, stream)
    saved = load(dest)
    if saved.pop("metadata") != state.pop("metadata"):
        raise ValueError("Unexpected saved metadata")
    _identical(saved, state)


def prepare(patient: str, parent: Path, stage: Path) -> None:
    """Check lineage, epoch logs, exported policies and CUDA state."""
    count = HISTORY[patient]
    source = source_path(patient)
    local = training._metadata(patient, REPEAT, SCHEDULE, "cuda")
    local.update(method="rl_trans", source=source_for(patient), source_sha256=digest(source))
    local["config"].update(t11=SETTINGS, patients=GROUPS)
    for file in ("scripts/t11_train.py", "scripts/export_policy.py"):
        local["sha256"][file] = digest(ROOT / file)
    result = Path("results/t11") / patient
    model = Path("checkpoints/t11") / patient
    output, models = parent / result, parent / model
    original = json.loads((output / "metadata.json").read_text())
    check_runtime(original, local)
    agent = build_transfer(patient, source, SCHEDULE, "cuda")
    rows = restore_epochs(agent, models, original)
    events = [json.loads(line) for line in (output / "attempts.jsonl").read_text().splitlines()]
    recorded = [{k: v for k, v in event.items() if k not in ("time", "status")}
                for event in events if event["status"] == "checkpoint"]
    if len(rows) != count or rows != recorded:
        raise ValueError("Incomplete or inconsistent Colab history")
    final = load(models / f"itr_{count - 1}.pt")
    torch.testing.assert_close(torch.cuda.get_rng_state(), final["cuda_rng"])
    for key, network in final["networks"].items():
        torch.testing.assert_close(getattr(agent, key).cpu().state_dict(), network,
                                   rtol=0, atol=0)
    if (agent._n_train_steps_total != rows[-1]["updates"]
            or agent.replay_buffer.num_steps_can_sample() != count * SCHEDULE.training_steps):
        raise ValueError("Unexpected update or replay count")
    print(patient, count, "epochs", agent._n_train_steps_total, "updates",
          agent.replay_buffer.num_steps_can_sample(), "samples")
    del agent
    for path in models.glob("epoch_*.pt"):
        epoch = int(path.stem.split("_")[1])
        saved = load(path)
        if saved["epoch"] != epoch or saved["metadata"] != original:
            raise ValueError(f"Policy mismatch in {path}")
        weights = load(source if not epoch else models / f"itr_{epoch-1}.pt")
        torch.testing.assert_close(saved["policy"], weights["networks"]["policy"],
                                   rtol=0, atol=0)
    shutil.copytree(output, stage / result)
    if count == EPOCHS:
        choice = json.loads((output / "selection.json").read_text())
        if (events[-1]["status"] != "completed" or choice["final"] != count
                or digest(models / "selected.pt") !=
                digest(models / f"epoch_{choice['released']}.pt")):
            raise ValueError("Incomplete selected policy")
        shutil.copytree(models, stage / model)
        return
    target = stage / model
    target.mkdir(parents=True)
    for path in models.glob("*.pt"):
        copy_state(path, target / path.name, original, local)
    agent = build_transfer(patient, source, SCHEDULE, "cuda")
    if restore_epochs(agent, target, local) != rows:
        raise ValueError("Migrated history differs")
    (stage / result / "metadata.json").write_text(json.dumps(local, indent=2) + "\n")
    lineage = dict(original_metadata=original, original_epochs=count,
                   first_local_epoch=count + 1, archive_sha256=ARCHIVE_SHA256,
                   importer_sha256=digest(Path(__file__)),
                   original_files={p.name: digest(p) for p in models.glob("*.pt")})
    (stage / result / "migration.json").write_text(json.dumps(lineage, indent=2) + "\n")


def main() -> None:
    """Publish only if both patients pass the independent preflight checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    if digest(args.archive) != ARCHIVE_SHA256:
        raise ValueError("Expected the verified December 23 ZIP")
    for directory in ("results/t11", "checkpoints/t11", "runs/t11"):
        if (ROOT / directory).exists():
            raise FileExistsError(directory)
    torch.set_num_threads(training.SETTINGS["cpu_threads"])
    with TemporaryDirectory(dir=ROOT / "runs") as temp:
        stage = Path(temp) / "stage"
        with ZipFile(args.archive) as archive:
            archive.extractall(temp)
        for patient in HISTORY:
            prepare(patient, Path(temp) / "T11", stage)
        for directory in ("checkpoints/t11", "results/t11"):
            (stage / directory).rename(ROOT / directory)
    print("Ready for child#003 epoch 22")


if __name__ == "__main__":
    main()
