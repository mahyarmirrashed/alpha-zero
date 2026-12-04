from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from alphazero.games.base import State
from alphazero.mcts import Evaluator, model_evaluator, search
from alphazero.model import Model

# Maps a state to the action to play.
Player = Callable[[State], int]


def mcts_player(
    evaluator: Evaluator, simulations: int, rng: np.random.Generator
) -> Player:
    def play(state: State) -> int:
        counts = search(state, evaluator, simulations, noise_epsilon=0, rng=rng)
        return int(np.argmax(counts))

    return play


def model_player(model: Model, simulations: int, rng: np.random.Generator) -> Player:
    return mcts_player(model_evaluator(model), simulations, rng)


def random_player(rng: np.random.Generator) -> Player:
    def play(state: State) -> int:
        legal_actions = np.flatnonzero(state.legal_action_mask())
        choice = int(rng.integers(len(legal_actions)))
        return legal_actions.item(choice)

    return play


def rollout_evaluator(rng: np.random.Generator) -> Evaluator:
    playout_player = random_player(rng)

    def evaluate(state: State) -> tuple[npt.NDArray[np.float32], float]:
        priors = np.ones(len(state.legal_action_mask()), dtype=np.float32)

        sign = 1.0
        while not state.is_terminal():
            state = state.play(playout_player(state))
            sign = -sign

        return priors, sign * state.outcome()

    return evaluate
