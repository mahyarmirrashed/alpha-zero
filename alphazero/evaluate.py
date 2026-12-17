from pathlib import Path

import numpy as np
import torch

from alphazero.config import Config
from alphazero.games.base import Game, State
from alphazero.games.registry import GAMES
from alphazero.model import Model
from alphazero.players import Player, random_player


def load_checkpoint(checkpoint: Path) -> tuple[Game, Model]:
    """Reads the config.json that sits next to the checkpoint."""
    config = Config.load(checkpoint.parent / "config.json")
    game = GAMES[config.game]()

    model = Model(
        game,
        config.blocks,
        config.filters,
        config.policy_filters,
        config.value_filters,
    )
    weights: dict[str, torch.Tensor] = torch.load(  # pyright: ignore[reportAny]
        checkpoint, map_location="cpu", weights_only=True
    )
    _ = model.load_state_dict(weights)

    return game, model


def play_human(game: Game, agent: Player, *, human_first: bool) -> None:
    state = game.initial_state()
    human_to_move = human_first

    while not state.is_terminal():
        if human_to_move:
            print(state.render())
            action = _prompt_action(state)
        else:
            action = agent(state)
            print(f"agent plays {action}")
        state = state.play(action)
        human_to_move = not human_to_move

    print(f"final position, seen by {'you' if human_to_move else 'the agent'}")
    print(state.render())

    # The outcome is for the player to move.
    result = state.outcome() if human_to_move else -state.outcome()
    print({1: "you won", 0: "draw", -1: "you lost"}[int(result)])


def play_match(
    game: Game,
    player_a: Player,
    player_b: Player,
    games: int,
    *,
    opening_moves: int = 4,
    rng: np.random.Generator,
) -> tuple[int, int, int]:
    """Returns the wins, draws and losses of player A."""
    opening_player = random_player(rng)
    wins = 0
    draws = 0
    losses = 0

    for index in range(games):
        a_moves_first = index % 2 == 0
        players = (player_a, player_b) if a_moves_first else (player_b, player_a)

        state = game.initial_state()
        ply = 0
        while not state.is_terminal():
            if ply < opening_moves:
                action = opening_player(state)
            else:
                action = players[ply % 2](state)
            state = state.play(action)
            ply += 1

        # The outcome is for the player to move, who is A when the parities agree.
        result = state.outcome()
        player_to_move_is_a = (ply % 2 == 0) == a_moves_first
        if not player_to_move_is_a:
            result = -result

        if result > 0:
            wins += 1
        elif result < 0:
            losses += 1
        else:
            draws += 1

    return wins, draws, losses


def _prompt_action(state: State) -> int:
    mask = state.legal_action_mask()
    legal_answers = [str(action) for action in range(len(mask)) if mask.item(action)]

    while True:
        answer = input("your move: ")
        if answer in legal_answers:
            return int(answer)
        print("illegal move")
