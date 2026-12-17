# pyright: reportPrivateImportUsage=false
import json
import logging
import time
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from alphazero import train_state
from alphazero.buffer import Example, ReplayBuffer
from alphazero.config import Config
from alphazero.games.registry import GAMES
from alphazero.mcts import model_evaluator_batched
from alphazero.model import Model
from alphazero.selfplay import draw_seeds, generate_game_examples_batched
from alphazero.workers import WorkerPool

logger = logging.getLogger(__name__)


def run(config: Config, resume_dir: Path | None = None) -> Path:
    """Trains one network and returns the run directory."""
    start_time = time.perf_counter()
    game = GAMES[config.game]()
    rng = np.random.default_rng(config.seed)
    _ = torch.manual_seed(config.seed)  # pyright: ignore[reportUnknownMemberType]

    if resume_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = Path("runs") / f"{config.game}-{timestamp}"
        run_dir.mkdir(parents=True)
        _ = (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2))
    else:
        run_dir = resume_dir

    model = Model(
        game,
        config.blocks,
        config.filters,
        config.policy_filters,
        config.value_filters,
    ).to(config.device)
    evaluator = model_evaluator_batched(model)
    buffer = ReplayBuffer(config.buffer_size, rng)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )

    first_iteration = 1
    if resume_dir is not None:
        last_iteration = train_state.load(
            run_dir / "state.pt", model, optimizer, buffer, rng
        )
        first_iteration = last_iteration + 1

    pool_context = WorkerPool(config, model) if config.workers > 1 else nullcontext()
    with pool_context as pool:
        for iteration in range(first_iteration, config.iterations + 1):
            if pool is None:
                seeds = draw_seeds(rng, config.games_per_iteration)
                games = generate_game_examples_batched(
                    game,
                    evaluator,
                    config.simulations_per_move,
                    [np.random.default_rng(seed) for seed in seeds],
                    c_puct=config.c_puct,
                    noise_epsilon=config.noise_epsilon,
                    noise_alpha=config.noise_alpha,
                    sampled_moves=config.sampled_moves,
                    augment=config.augment,
                )
            else:
                pool.update_weights(model)
                games = pool.play_games(config.games_per_iteration, rng)

            for examples in games:
                buffer.add(examples)

            if len(buffer) < config.batch_size:
                logger.warning(
                    "buffer has %d examples, fewer than batch_size %d",
                    len(buffer),
                    config.batch_size,
                )

            batch_size = min(config.batch_size, len(buffer))
            policy_losses: list[float] = []
            value_losses: list[float] = []
            for _ in range(config.steps_per_iteration):
                batch = buffer.sample(batch_size)
                policy_loss, value_loss = train_step(
                    model, optimizer, batch, config.device
                )
                policy_losses.append(policy_loss)
                value_losses.append(value_loss)

            torch.save(model.state_dict(), run_dir / f"checkpoint-{iteration}.pt")
            train_state.save(
                run_dir / "state.pt", iteration, model, optimizer, buffer, rng
            )

            mean_policy_loss = float(np.mean(policy_losses))
            mean_value_loss = float(np.mean(value_losses))
            metrics = {
                "iteration": iteration,
                "policy_loss": mean_policy_loss,
                "value_loss": mean_value_loss,
            }
            with (run_dir / "metrics.jsonl").open("a") as metrics_file:
                _ = metrics_file.write(json.dumps(metrics) + "\n")
            logger.info(
                "iteration %d/%d  policy_loss %.3f  value_loss %.3f",
                iteration,
                config.iterations,
                mean_policy_loss,
                mean_value_loss,
            )

    elapsed_seconds = time.perf_counter() - start_time
    logger.info("finished in %.0f seconds", elapsed_seconds)

    return run_dir


def train_step(
    model: Model,
    optimizer: torch.optim.Optimizer,
    batch: list[Example],
    device: str,
) -> tuple[float, float]:
    """Returns the policy loss and the value loss, which are weighted equally."""
    observations = torch.tensor(
        np.stack([example.observation for example in batch]), device=device
    )
    policies = torch.tensor(
        np.stack([example.policy for example in batch]).astype(np.float32),
        device=device,
    )
    values = torch.tensor(
        np.array([example.value for example in batch], dtype=np.float32),
        device=device,
    )

    _ = model.train()
    logits: torch.Tensor
    predicted_values: torch.Tensor
    logits, predicted_values = model(observations)  # pyright: ignore[reportAny]

    log_probabilities = F.log_softmax(logits, dim=1)
    policy_loss = -(policies * log_probabilities).sum(dim=1).mean()
    value_loss = F.mse_loss(predicted_values, values)
    loss = policy_loss + value_loss

    optimizer.zero_grad()
    _ = loss.backward()  # pyright: ignore[reportUnknownMemberType]
    _ = optimizer.step()

    return policy_loss.item(), value_loss.item()
