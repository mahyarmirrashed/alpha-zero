from pathlib import Path
from typing import cast

import numpy as np
import torch

from alphazero.buffer import Example, ReplayBuffer
from alphazero.model import Model


def save(
    path: Path,
    iteration: int,
    model: Model,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    rng: np.random.Generator,
) -> None:
    examples, next_index = buffer.get_state()
    state: dict[str, object] = {
        "iteration": iteration,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "examples": examples,
        "next_index": next_index,
        "numpy_rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
    }

    # Write to a temporary file first, so a killed job cannot leave a broken file.
    temporary_path = path.with_suffix(".pt.tmp")
    torch.save(state, temporary_path)
    _ = temporary_path.replace(path)


def load(
    path: Path,
    model: Model,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    rng: np.random.Generator,
) -> int:
    """Restores everything in place and returns the last finished iteration."""
    state = cast(
        dict[str, object],
        torch.load(path, map_location="cpu", weights_only=False),
    )

    _ = model.load_state_dict(cast(dict[str, torch.Tensor], state["model"]))
    optimizer.load_state_dict(cast(dict[str, object], state["optimizer"]))
    buffer.load_state(
        cast(list[Example], state["examples"]), cast(int, state["next_index"])
    )
    rng.bit_generator.state = cast(dict[str, object], state["numpy_rng"])
    torch.set_rng_state(cast(torch.Tensor, state["torch_rng"]))

    return cast(int, state["iteration"])
