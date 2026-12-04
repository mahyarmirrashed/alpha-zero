from typing import final, override

import numpy as np
import numpy.typing as npt

from alphazero.games.base import State
from alphazero.games.connect4 import Connect4
from alphazero.players import mcts_player, random_player, rollout_evaluator


@final
class _CountdownState(State):
    def __init__(self, remaining: int):
        self.remaining: int = remaining

    @override
    def is_terminal(self) -> bool:
        return self.remaining == 0

    @override
    def key(self) -> bytes:
        return bytes([self.remaining])

    @override
    def legal_action_mask(self) -> npt.NDArray[np.bool_]:
        return np.array([True])

    @override
    def observation(self) -> npt.NDArray[np.float32]:
        return np.zeros(1, dtype=np.float32)

    @override
    def outcome(self) -> float:
        return -1.0

    @override
    def play(self, action: int) -> State:
        return _CountdownState(self.remaining - 1)

    @override
    def render(self) -> str:
        return str(self.remaining)


def test_random_player_plays_legal_actions():
    state = Connect4().initial_state()
    for _ in range(6):
        state = state.play(0)  # column 0 is full

    player = random_player(np.random.default_rng(0))
    assert all(player(state) != 0 for _ in range(50))


def test_rollout_player_finds_one_move_win():
    rng = np.random.default_rng(0)
    state = Connect4().initial_state()
    for action in (0, 1, 0, 1, 0, 1):
        state = state.play(action)

    player = mcts_player(rollout_evaluator(rng), 200, rng)
    assert player(state) == 0


def test_rollout_value_is_for_the_player_to_move():
    evaluate = rollout_evaluator(np.random.default_rng(0))
    _, value_after_one_move = evaluate(_CountdownState(1))
    _, value_after_two_moves = evaluate(_CountdownState(2))
    assert (value_after_one_move, value_after_two_moves) == (1.0, -1.0)
