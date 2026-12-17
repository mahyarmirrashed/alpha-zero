import json
from dataclasses import dataclass
from pathlib import Path
from typing import Self


@dataclass
class Config:
    # Run
    game: str = "connect4"
    seed: int = 0
    device: str = "cpu"

    # Network
    blocks: int = 4
    filters: int = 64
    policy_filters: int = 2
    value_filters: int = 1

    # Loop
    iterations: int = 20
    games_per_iteration: int = 20
    steps_per_iteration: int = 50

    # Self-play
    workers: int = 1  # 1 plays in the main process
    simulations_per_move: int = 50
    c_puct: float = 2.0
    noise_epsilon: float = 0.25
    noise_alpha: float = 1.0
    sampled_moves: int = 10
    augment: bool = True

    # Training
    buffer_size: int = 20_000  # counts examples, not games
    batch_size: int = 128
    learning_rate: float = 0.02
    momentum: float = 0.9
    weight_decay: float = 1e-4

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls(**json.loads(path.read_text()))  # pyright: ignore[reportAny]
