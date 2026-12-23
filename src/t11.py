"""D010 transfer from T09 and resumable patient-specific SAC training."""

import hashlib
import json
from pathlib import Path
import shutil
import time
from uuid import uuid4

import pandas as pd
import torch
import yaml

from scripts.export_policy import export_policy
from src import training
from src.agents.sac_gru import SACGRU
from src.checkpoints import restore_epochs, save_epoch


CONFIG = training.CONFIG
SETTINGS = yaml.safe_load((CONFIG / "t11.yaml").read_text())
GROUPS = yaml.safe_load((CONFIG / "patients.yaml").read_text())["groups"]
TARGETS = {p: g["transfer_source"] for g in GROUPS.values() for p in g["targets"]}
EPOCHS = SETTINGS["epochs"]
POINTS = SETTINGS["evaluation_epochs"]
REPEAT = SETTINGS["repeat"]


def source_for(patient: str) -> str:
    """Resolve only the configured comparison targets."""
    if patient not in TARGETS:
        raise ValueError(f"Unknown T11 target {patient}")
    return TARGETS[patient]


def digest(path: Path) -> str:
    """Hash one source model or epoch checkpoint."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_path(patient: str) -> Path:
    """Verify the exact T09 bundle before starting the production schedule."""
    name = source_for(patient)
    expected = SETTINGS["sources"][name]
    path = training.ROOT / "checkpoints/t09" / (name.replace("#", "_") + "_transfer.pt")
    if digest(path) != expected["sha256"]:
        raise ValueError(f"Unexpected source weights for {name}")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (state["epoch"] != expected["epoch"]
            or state["metadata"]["upstream"] != SETTINGS["upstream"]):
        raise ValueError(f"Incorrect source provenance for {name}")
    return path


def build_transfer(
    patient: str, source: Path, schedule: training.Schedule, device: str,
) -> SACGRU:
    """Match RL4BG warm start with a fresh target replay and optimizer."""
    expected = source_for(patient)
    state = torch.load(source, weights_only=True, map_location="cpu")
    meta = state["metadata"]
    if (meta["patient"], meta["method"], meta["repeat"]) != (
        expected, "rl_scratch", REPEAT
    ):
        raise ValueError("Source patient, method or repeat mismatch")
    agent = training.build_agent(patient, REPEAT, schedule, device)
    for name in ("policy", "qf", "vf"):
        weights = state["networks"][name]
        if not all(torch.isfinite(w).all() for w in weights.values()):
            raise ValueError(f"Nonfinite source weights in {name}")
        getattr(agent, name).load_state_dict(weights, strict=True)
    agent.target_vf.load_state_dict(agent.vf.state_dict())
    agent.training_env.termination_penalty = None
    agent.training_env.reward_bias = training.ENV["transfer_reward_bias"]
    return agent


def copy_verified(source: Path, target: Path) -> None:
    """Publish a verified file without assuming Drive supports hard links."""
    if target.exists():
        if digest(source) != digest(target):
            raise ValueError(f"Conflicting file {target}")
        return
    partial = target.with_name(f".pending-{uuid4().hex}")
    shutil.copyfile(source, partial)
    if digest(source) != digest(partial):
        raise IOError(f"Copy error for {target}")
    partial.rename(target)


def _policy(payload: dict, target: Path) -> None:
    if target.exists():
        saved = torch.load(target, map_location="cpu", weights_only=True)
        if (saved["metadata"] != payload["metadata"]
                or saved["epoch"] != payload["epoch"]):
            raise ValueError("Epoch zero provenance changed")
        torch.testing.assert_close(saved["policy"], payload["policy"], rtol=0, atol=0)
        return
    temp = target.with_name(f".pending-{uuid4().hex}")
    with temp.open("xb") as stream:
        torch.save(payload, stream)
    temp.rename(target)


def train_target(
    patient: str, source: Path, schedule: training.Schedule, device: str,
    store: Path, cache: Path, stop_after: int | None = None,
) -> None:
    """Restore completed epochs from persistent storage and train the next."""
    name = source_for(patient)
    models = store / "checkpoints/t11" / patient
    output = store / "results/t11" / patient
    local = cache / patient
    for folder in (models, output, local):
        folder.mkdir(parents=True, exist_ok=True)
    meta = training._metadata(patient, REPEAT, schedule, device)
    meta.update(method="rl_trans", source=name, source_sha256=digest(source))
    meta["config"].update(t11=SETTINGS, patients=GROUPS)
    for file in ("scripts/t11_train.py", "scripts/export_policy.py"):
        meta["sha256"][file] = digest(training.ROOT / file)
    info = output / "metadata.json"
    if info.exists():
        if json.loads(info.read_text()) != meta:
            raise ValueError(f"Incompatible T11 resume for {patient}")
    else:
        if list(models.glob("*.pt")) or list(local.glob("itr_*.pt")):
            raise ValueError("Missing metadata for existing checkpoints")
        info.write_text(json.dumps(meta, indent=2) + "\n")
    training._event(output, "starting", patient=patient)
    try:
        torch.set_num_threads(training.SETTINGS["cpu_threads"])
        agent = build_transfer(patient, source, schedule, device)
        _policy(dict(policy={k: v.detach().cpu() for k, v in agent.policy.state_dict().items()}, metadata=meta,
                     epoch=0), models / "epoch_0.pt")
        for path in models.glob("itr_*.pt"):
            copy_verified(path, local / path.name)
        rows = restore_epochs(agent, local, meta)
        for row in rows:
            path = local / f"itr_{row['epoch'] - 1}.pt"
            if not (models / path.name).exists():
                copy_verified(path, models / path.name)
        end = schedule.epochs if stop_after is None else stop_after
        if not 1 <= end <= schedule.epochs:
            raise ValueError("Invalid stopping epoch")
        for epoch in range(len(rows) + 1, end + 1):
            start = time.monotonic()
            row = dict(epoch=epoch, **training.train_epoch(agent))
            row.update(training.validate(agent, epoch))
            row["epoch_seconds"] = time.monotonic() - start
            save_epoch(agent, local, row, meta)
            path = local / f"itr_{epoch - 1}.pt"
            copy_verified(path, models / path.name)
            rows.append(row)
            training._event(output, "checkpoint", **row)
        pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
        if len(rows) < schedule.epochs:
            training._event(output, "paused", epoch=len(rows))
            return
        choice = training.select_checkpoints(rows, local)
        for epoch in sorted({*POINTS, choice["released"]}):
            if 0 < epoch <= schedule.epochs:
                path = local / f"epoch_{epoch}.pt"
                if not path.exists():
                    export_policy(local / f"itr_{epoch - 1}.pt", path)
                copy_verified(path, models / path.name)
        copy_verified(models / f"epoch_{choice['released']}.pt", models / "selected.pt")
        (output / "selection.json").write_text(json.dumps(choice, indent=2) + "\n")
    except BaseException as error:
        training._event(output, "failed", error=repr(error))
        raise
    training._event(output, "completed", epoch=len(rows))
