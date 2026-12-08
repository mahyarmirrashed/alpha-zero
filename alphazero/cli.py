import logging
from pathlib import Path

import numpy as np
import typer

from alphazero import evaluate, players, train
from alphazero.config import Config
from alphazero.games.registry import GAMES

app = typer.Typer(no_args_is_help=True)


@app.callback()
def callback() -> None:
    """AlphaZero from scratch."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")


@app.command("eval")
def eval_command(
    checkpoint: Path,
    opponent: str = "random",
    games: int = 100,
    simulations: int = 50,
    opponent_simulations: int | None = None,
    seed: int = 0,
) -> None:
    """Plays a checkpoint against random, mcts or another checkpoint's path."""
    rng = np.random.default_rng(seed)
    opponent_simulations = opponent_simulations or simulations
    game, model = evaluate.load_checkpoint(checkpoint)
    player = players.model_player(model, simulations, rng)

    if opponent == "random":
        opponent_player = players.random_player(rng)
    elif opponent == "mcts":
        rollouts = players.rollout_evaluator(rng)
        opponent_player = players.mcts_player(rollouts, opponent_simulations, rng)
    else:
        _, opponent_model = evaluate.load_checkpoint(Path(opponent))
        opponent_player = players.model_player(
            opponent_model, opponent_simulations, rng
        )

    wins, draws, losses = evaluate.play_match(
        game, player, opponent_player, games, rng=rng
    )
    typer.echo(f"wins {wins}  draws {draws}  losses {losses}")


@app.command("play")
def play_command(
    checkpoint: Path,
    simulations: int = 50,
    human_first: bool = True,
    seed: int = 0,
) -> None:
    """Plays a checkpoint as a human, who types the number of an action."""
    rng = np.random.default_rng(seed)
    game, model = evaluate.load_checkpoint(checkpoint)
    agent = players.model_player(model, simulations, rng)
    evaluate.play_human(game, agent, human_first=human_first)


@app.command("train")
def train_command(
    game: str = "connect4",
    config: Path | None = None,
    resume: Path | None = None,
) -> None:
    """Trains a network by self-play. --config and --resume are mutually exclusive."""
    if game not in GAMES:
        raise typer.BadParameter(f"unknown game {game!r}, choose from {list(GAMES)}")
    if resume is not None and config is not None:
        raise typer.BadParameter("--resume and --config cannot be used together")

    if resume is not None:
        run_config = Config.load(resume / "config.json")
    elif config is None:
        run_config = GAMES[game].default_config()
    else:
        run_config = Config.load(config)

    run_dir = train.run(run_config, resume)
    checkpoint = run_dir / f"checkpoint-{run_config.iterations}.pt"
    typer.echo(f"final checkpoint: {checkpoint}")
