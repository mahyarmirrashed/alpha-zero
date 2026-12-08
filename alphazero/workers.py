# pyright: reportPrivateImportUsage=false
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from types import TracebackType
from typing import Self

import numpy as np
import torch

from alphazero.buffer import Example
from alphazero.config import Config
from alphazero.games.base import Game
from alphazero.games.registry import GAMES
from alphazero.mcts import Evaluator, model_evaluator
from alphazero.model import Model
from alphazero.selfplay import generate_game_examples


@dataclass
class _Worker:
    config: Config
    game: Game
    evaluator: Evaluator


_worker: _Worker | None = None


class WorkerPool:
    """Worker processes that read one shared-memory copy of the weights."""

    def __init__(self, config: Config, model: Model):
        weights: dict[str, torch.Tensor] = model.state_dict()
        self._shared_weights: dict[str, torch.Tensor] = {}
        for name, tensor in weights.items():
            self._shared_weights[name] = tensor.cpu().clone().share_memory_()

        self._executor: ProcessPoolExecutor = ProcessPoolExecutor(
            config.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_worker,
            initargs=(config, self._shared_weights),
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._executor.shutdown()

    def play_games(self, games: int, rng: np.random.Generator) -> list[list[Example]]:
        seeds = [int(rng.integers(1 << 32)) for _ in range(games)]

        return list(self._executor.map(_play_game, seeds))

    def update_weights(self, model: Model) -> None:
        """Call only while no game is being played."""
        weights: dict[str, torch.Tensor] = model.state_dict()
        for name, tensor in weights.items():
            _ = self._shared_weights[name].copy_(tensor)


def _initialize_worker(config: Config, shared_weights: dict[str, torch.Tensor]) -> None:
    global _worker
    torch.set_num_threads(1)

    game = GAMES[config.game]()
    model = Model(game, config.blocks, config.filters)
    for name, parameter in model.named_parameters():
        parameter.data = shared_weights[name]
    for name, buffer in model.named_buffers():
        buffer.data = shared_weights[name]
    _ = model.eval()

    _worker = _Worker(config, game, model_evaluator(model))


def _play_game(seed: int) -> list[Example]:
    assert _worker is not None

    return generate_game_examples(
        _worker.game,
        _worker.evaluator,
        _worker.config.simulations_per_move,
        c_puct=_worker.config.c_puct,
        noise_epsilon=_worker.config.noise_epsilon,
        noise_alpha=_worker.config.noise_alpha,
        sampled_moves=_worker.config.sampled_moves,
        augment=_worker.config.augment,
        rng=np.random.default_rng(seed),
    )
