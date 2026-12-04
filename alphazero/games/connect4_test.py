import random

import numpy as np
import pytest

from alphazero.games.base import State
from alphazero.games.connect4 import Connect4

# A full board with no four in a row (found by a seeded random search).
DRAW = [
    *[3, 6, 1, 3, 1, 3, 6, 4, 5, 5, 3, 4, 3, 1, 1, 0, 4, 3, 0, 4, 6, 6, 2, 6, 1, 0],
    *[5, 5, 2, 4, 5, 1, 5, 6, 0, 0, 2, 2, 4, 2, 2, 0],
]

# Each sequence ends with player 1 completing four in a row.
HORIZONTAL = [0, 0, 1, 1, 2, 2, 3]
VERTICAL = [0, 1, 0, 1, 0, 1, 0]
DIAGONAL = [0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3]
ANTI_DIAGONAL = [6 - column for column in DIAGONAL]


def play(moves: list[int]) -> State:
    state = Connect4().initial_state()
    for action in moves:
        state = state.play(action)
    return state


def test_initial_state():
    state = Connect4().initial_state()
    assert state.legal_action_mask().tolist() == [True] * 7
    assert not state.is_terminal()
    with pytest.raises(ValueError):
        _ = state.outcome()


def test_render_shows_the_player_to_move_as_x():
    # Player 1 played column 3, so player 2 is to move and sees it as o.
    lines = play([3]).render().splitlines()
    assert lines[5] == ". . . o . . ."
    assert lines[6] == "0 1 2 3 4 5 6"


def test_pieces_fall_to_the_bottom():
    obs = play([3, 3]).observation()
    # Player 1 moved first, so after two moves they are to move again.
    assert obs[0, 5, 3] == 1  # the first piece, now the mover's
    assert obs[1, 4, 3] == 1  # the second piece, on top of it


def test_states_are_immutable():
    state = Connect4().initial_state()
    _ = state.play(3)
    assert state.observation().sum() == 0
    assert state.key() == Connect4().initial_state().key()


def test_full_column_is_illegal():
    state = play([0] * 6)
    assert state.legal_action_mask().tolist() == [False] + [True] * 6
    with pytest.raises(ValueError):
        _ = state.play(0)


@pytest.mark.parametrize(
    "moves",
    [HORIZONTAL, VERTICAL, DIAGONAL, ANTI_DIAGONAL],
    ids=["horizontal", "vertical", "diagonal", "anti-diagonal"],
)
def test_wins(moves: list[int]):
    assert not play(moves[:-1]).is_terminal()
    state = play(moves)
    assert state.is_terminal()
    assert state.outcome() == -1  # the player to move has lost
    assert not state.legal_action_mask().any()
    with pytest.raises(ValueError):
        _ = state.play(0)


def test_player_two_can_win():
    state = play([6, 0, 6, 1, 5, 2, 5, 3])
    assert state.is_terminal()
    assert state.outcome() == -1


def test_draw():
    assert not play(DRAW[:-1]).is_terminal()
    state = play(DRAW)
    assert state.is_terminal()
    assert state.outcome() == 0


def test_observation_is_canonical():
    state = play([0, 1])
    obs = state.observation()
    assert obs.shape == Connect4.observation_shape
    assert obs.dtype == np.float32
    # Player 1 is to move again: their piece (col 0) is plane 0.
    assert obs[0, 5, 0] == 1
    assert obs[1, 5, 1] == 1
    assert obs.sum() == 2


def test_key_identifies_position():
    assert play([0, 1, 2]).key() == play([2, 1, 0]).key()
    assert play([0, 1]).key() != play([1, 0]).key()


def test_symmetries():
    state = play([0, 1, 1])
    policy = np.arange(7, dtype=np.float32)
    (observation, _), (mirrored_observation, mirrored_policy) = state.symmetries(policy)
    assert np.array_equal(observation, state.observation())
    assert np.array_equal(mirrored_observation, observation[:, :, ::-1])
    assert np.array_equal(mirrored_policy, policy[::-1])
    # Playing the mirrored moves gives the mirrored position.
    assert np.array_equal(play([6, 5, 5]).observation(), mirrored_observation)


def test_random_game_runs_to_completion():
    rng = random.Random(0)
    state = Connect4().initial_state()
    for _ in range(42):
        if state.is_terminal():
            break
        mask = state.legal_action_mask()
        legal = [action for action in range(7) if mask.item(action)]
        state = state.play(rng.choice(legal))
    assert state.is_terminal()
    assert state.outcome() in (-1, 0)
