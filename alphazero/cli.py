import logging
from pathlib import Path

import typer

from alphazero import train
from alphazero.config import Config
from alphazero.games.registry import GAMES

app = typer.Typer(no_args_is_help=True)


@app.callback()
def callback() -> None:
    """AlphaZero from scratch."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")


@app.command("train")
def train_command(game: str = "connect4", config: Path | None = None) -> None:
    """Trains a network by self-play. --config replaces the game's defaults."""
    if game not in GAMES:
        raise typer.BadParameter(f"unknown game {game!r}, choose from {list(GAMES)}")

    if config is None:
        run_config = GAMES[game].default_config()
    else:
        run_config = Config.load(config)

    run_dir = train.run(run_config)
    checkpoint = run_dir / f"checkpoint-{run_config.iterations}.pt"
    typer.echo(f"final checkpoint: {checkpoint}")
