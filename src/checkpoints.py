"""Epoch checkpoints with incremental, lossless RL4BG replay data."""

import os
from pathlib import Path
import random
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from src.agents.sac_gru import SACGRU
from src.seeds import SeedBlock


NETWORKS = ("policy", "qf", "vf", "target_vf")
OPTIMIZERS = ("policy_optimizer", "qf_optimizer", "vf_optimizer",
              "alpha_optimizer")
FIELDS = ("_observations", "_actions", "_rewards", "_terminals",
          "_next_obs")
COUNTERS = ("_n_env_steps_total", "_n_train_steps_total", "_n_rollouts_total")


def validation_pair(block: SeedBlock, epoch: int) -> tuple[int, int]:
    """Reserve a disjoint base and sensor pair for each one-based epoch."""
    if type(epoch) is not int or epoch < 1:
        raise ValueError("Expected a positive validation epoch")
    sensor_index = 2 * epoch
    return block.seed_at(sensor_index - 1), block.seed_at(sensor_index)


def _indices(agent: SACGRU, end: int) -> np.ndarray:
    start = end - agent.num_env_steps_per_epoch
    return np.arange(start, end) % agent.replay_buffer_size


def save_epoch(
    agent: SACGRU, directory: Path, row: dict, metadata: dict
) -> None:
    """Publish only complete epochs, retaining all previous checkpoints."""
    target = directory / f"itr_{row['epoch'] - 1}.pt"
    if target.exists():
        raise FileExistsError(target)
    indices = _indices(agent, agent._n_env_steps_total)
    rng, keys, position, cached, gaussian = np.random.get_state()
    state = {
        "row": row, "metadata": metadata,
        "networks": {k: getattr(agent, k).state_dict() for k in NETWORKS},
        "optimizers": {k: getattr(agent, k).state_dict() for k in OPTIMIZERS},
        "log_alpha": agent.log_alpha.detach(),
        "replay": {
            k: torch.from_numpy(getattr(agent.replay_buffer, k)[indices])
            for k in FIELDS
        },
        "counters": {k: getattr(agent, k) for k in COUNTERS},
        "path_length": len(agent._current_path_builder),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": (rng, torch.from_numpy(keys.astype(np.int64)),
                      position, cached, gaussian),
        "python_rng": random.getstate(),
    }
    if agent.log_alpha.is_cuda:
        state["cuda_rng"] = torch.cuda.get_rng_state(agent.log_alpha.device)
    temporary = directory / f".pending-{uuid4().hex}"
    with temporary.open("xb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, target)
    temporary.unlink()


def restore_epochs(
    agent: SACGRU, directory: Path, metadata: dict
) -> list[dict[str, Any]]:
    """Rebuild replay in order and resume at the next fresh epoch reset."""
    rows = []
    count = len(list(directory.glob("itr_*.pt")))
    for index in range(count):
        path = directory / f"itr_{index}.pt"
        state = torch.load(
            path, weights_only=True, map_location="cpu", mmap=True
        )
        row = state["row"]
        if state["metadata"] != metadata or row["epoch"] != index + 1:
            raise ValueError(f"Incompatible checkpoint {path}")
        expected = validation_pair(agent.env.block, row["epoch"])
        if (row["validation_seed"], row["validation_sensor"]) != expected:
            raise ValueError(f"Inconsistent validation counters in {path}")
        end = state["counters"]["_n_env_steps_total"]
        if end != (index + 1) * agent.num_env_steps_per_epoch:
            raise ValueError(f"Unexpected replay length in {path}")
        indices = _indices(agent, end)
        for key in FIELDS:
            array = getattr(agent.replay_buffer, key)
            array[indices] = state["replay"][key].numpy()
        rows.append(row)
    if not rows:
        return rows

    agent.replay_buffer._size = min(end, agent.replay_buffer_size)
    agent.replay_buffer._top = end % agent.replay_buffer_size
    for key in NETWORKS:
        getattr(agent, key).load_state_dict(state["networks"][key])
    with torch.no_grad():
        agent.log_alpha.copy_(state["log_alpha"])
    for key in OPTIMIZERS:
        getattr(agent, key).load_state_dict(state["optimizers"][key])
    for key in COUNTERS:
        setattr(agent, key, state["counters"][key])
    # RL4BG carries its path-length limit across epoch resets. Past path
    # samples only feed upstream logging, which T08 replaces with metrics.
    agent._current_path_builder._path_length = state["path_length"]
    env = agent.training_env
    offset = row["training_seed"] - env.block.start
    if env.block.seed_at(offset + 1) != row["training_sensor"]:
        raise ValueError("Inconsistent saved sensor seed")
    env.seeds = dict.fromkeys(env.seeds, env.block.seed_at(offset))
    rng, keys, position, cached, gaussian = state["numpy_rng"]
    np.random.set_state((rng, keys.numpy().astype(np.uint32),
                         position, cached, gaussian))
    torch.set_rng_state(state["torch_rng"])
    if agent.log_alpha.is_cuda:
        torch.cuda.set_rng_state(state["cuda_rng"], agent.log_alpha.device)
    random.setstate(state["python_rng"])
    return rows
