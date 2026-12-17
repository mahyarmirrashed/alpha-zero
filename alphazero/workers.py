# pyright: reportPrivateImportUsage=false
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing.queues import Queue
from types import TracebackType
from typing import Self

import numpy as np
import torch

from alphazero.buffer import Example
from alphazero.config import Config
from alphazero.games.base import Game
from alphazero.games.registry import GAMES
from alphazero.mcts import BatchedEvaluator, model_evaluator_batched
from alphazero.model import Model
from alphazero.selfplay import draw_seeds, generate_game_examples_batched


@dataclass
class _Worker:
    config: Config
    game: Game
    model: Model
    evaluator: BatchedEvaluator
    shared_weights: dict[str, torch.Tensor]


_worker: _Worker | None = None


class WorkerPool:
    """Worker processes that each play a batch of games, from shared weights."""

    def __init__(self, config: Config, model: Model):
        self._workers: int = config.workers

        weights: dict[str, torch.Tensor] = model.state_dict()
        self._shared_weights: dict[str, torch.Tensor] = {}
        for name, tensor in weights.items():
            self._shared_weights[name] = tensor.cpu().clone().share_memory_()

        context = multiprocessing.get_context("spawn")
        self._devices: Queue[str] = context.Queue()
        for device in _worker_devices(config):
            self._devices.put(device)

        self._executor: ProcessPoolExecutor = ProcessPoolExecutor(
            config.workers,
            mp_context=context,
            initializer=_initialize_worker,
            initargs=(config, self._shared_weights, self._devices),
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
        seeds = draw_seeds(rng, games)
        batches = [seeds[start :: self._workers] for start in range(self._workers)]

        results = self._executor.map(_play_games, [batch for batch in batches if batch])
        return [examples for batch in results for examples in batch]

    def update_weights(self, model: Model) -> None:
        """Call only while no game is being played."""
        weights: dict[str, torch.Tensor] = model.state_dict()
        for name, tensor in weights.items():
            _ = self._shared_weights[name].copy_(tensor)


def _initialize_worker(
    config: Config,
    shared_weights: dict[str, torch.Tensor],
    devices: Queue[str],
) -> None:
    global _worker
    torch.set_num_threads(1)

    device = devices.get()
    game = GAMES[config.game]()
    model = (
        Model(
            game,
            config.blocks,
            config.filters,
            config.policy_filters,
            config.value_filters,
        )
        .to(device)
        .eval()
    )

    _worker = _Worker(
        config, game, model, model_evaluator_batched(model), shared_weights
    )


def _play_games(seeds: list[int]) -> list[list[Example]]:
    assert _worker is not None
    _ = _worker.model.load_state_dict(_worker.shared_weights)

    return generate_game_examples_batched(
        _worker.game,
        _worker.evaluator,
        _worker.config.simulations_per_move,
        [np.random.default_rng(seed) for seed in seeds],
        c_puct=_worker.config.c_puct,
        noise_epsilon=_worker.config.noise_epsilon,
        noise_alpha=_worker.config.noise_alpha,
        sampled_moves=_worker.config.sampled_moves,
        augment=_worker.config.augment,
    )


def _worker_devices(config: Config) -> list[str]:
    if config.device != "cuda":
        return [config.device] * config.workers

    gpus = torch.cuda.device_count()
    return [f"cuda:{index % gpus}" for index in range(config.workers)]
