import numpy as np
import numpy.typing as npt
import pytest

from alphazero.games.base import State
from alphazero.games.connect4 import COLS, Connect4
from alphazero.mcts import (
    model_evaluator_batched,
    model_evaluator,
    search,
    visit_policy,
)
from alphazero.model import Model
from alphazero.testing import uniform_evaluator


def test_finds_one_move_win():
    # The player to move has three in column 0, the opponent three in column 1.
    state = _play_moves(0, 1, 0, 1, 0, 1)
    counts = search(state, uniform_evaluator, 200, rng=np.random.default_rng(0))
    assert counts.argmax() == 0


def test_avoids_one_move_loss():
    # The opponent has three in the bottom row and wins at column 3.
    state = _play_moves(0, 6, 1, 6, 2)
    counts = search(state, uniform_evaluator, 400, rng=np.random.default_rng(0))
    assert counts.argmax() == 3


def test_visits_only_legal_actions():
    state = _play_moves(0, 0, 0, 0, 0, 0)  # column 0 is full
    counts = search(state, uniform_evaluator, 50, rng=np.random.default_rng(0))
    assert counts[0] == 0
    assert counts.sum() == 50


def test_zero_noise_epsilon_draws_no_noise():
    rng = np.random.default_rng(0)
    state_before = rng.bit_generator.state
    _ = search(
        Connect4().initial_state(), uniform_evaluator, 10, noise_epsilon=0, rng=rng
    )
    assert rng.bit_generator.state == state_before


def test_terminal_root_raises():
    state = _play_moves(0, 1, 0, 1, 0, 1, 0)  # four in column 0
    with pytest.raises(ValueError):
        _ = search(state, uniform_evaluator, 10)


def test_zero_priors_fall_back_to_legal_actions():
    state = _play_moves(0, 0, 0, 0, 0, 0)  # column 0 is full
    counts = search(state, _zero_evaluator, 30, rng=np.random.default_rng(0))
    assert counts[0] == 0
    assert counts.sum() == 30


def test_value_is_negated_after_one_move():
    # Playing column 2 leaves the opponent in a state the evaluator likes.
    def evaluator(state: State) -> tuple[npt.NDArray[np.float32], float]:
        observation: npt.NDArray[np.float32] = state.observation()
        pieces = float(np.sum(observation))
        opponent_piece = observation.item(1, 5, 2)
        liked = pieces == 1 and opponent_piece == 1
        return np.ones(COLS, dtype=np.float32), 1.0 if liked else 0.0

    counts = search(
        Connect4().initial_state(), evaluator, 300, rng=np.random.default_rng(0)
    )
    assert counts[2] < counts.mean()


def test_value_is_negated_after_two_moves():
    # After column 2 and any reply, the evaluator likes the root player's state.
    def evaluator(state: State) -> tuple[npt.NDArray[np.float32], float]:
        observation: npt.NDArray[np.float32] = state.observation()
        pieces = float(np.sum(observation))
        own_piece = observation.item(0, 5, 2)
        liked = pieces == 2 and own_piece == 1
        return np.ones(COLS, dtype=np.float32), 1.0 if liked else 0.0

    counts = search(
        Connect4().initial_state(), evaluator, 300, rng=np.random.default_rng(0)
    )
    assert counts.argmax() == 2


def test_untrained_model_finds_one_move_win():
    model = Model(Connect4(), blocks=1, filters=8)
    state = _play_moves(0, 1, 0, 1, 0, 1)
    counts = search(state, model_evaluator(model), 200, rng=np.random.default_rng(0))
    assert counts.argmax() == 0


def test_batched_model_evaluation_matches_single_evaluations():
    model = Model(Connect4(), blocks=1, filters=8)
    states = [_play_moves(), _play_moves(0, 1), _play_moves(3, 3, 2)]

    batched = model_evaluator_batched(model)(states)

    for state, (probabilities, value) in zip(states, batched):
        single_probabilities, single_value = model_evaluator(model)(state)
        assert np.allclose(probabilities, single_probabilities, atol=1e-6)
        assert value == pytest.approx(single_value, abs=1e-6)  # pyright: ignore[reportUnknownMemberType]


def test_model_evaluator_keeps_training_mode():
    model = Model(Connect4(), blocks=1, filters=8).train()
    _ = model_evaluator(model)(Connect4().initial_state())
    assert model.training


def test_model_evaluator_keeps_eval_mode():
    model = Model(Connect4(), blocks=1, filters=8).eval()
    _ = model_evaluator(model)(Connect4().initial_state())
    assert not model.training


def test_visit_policy():
    counts = np.array([1.0, 3.0, 0.0])
    assert visit_policy(counts, 0).tolist() == [0, 1, 0]
    assert np.allclose(visit_policy(counts, 1), [0.25, 0.75, 0])
    assert np.allclose(visit_policy(counts, 0.5), [0.1, 0.9, 0])


def test_visit_policy_with_small_temperature():
    policy = visit_policy(np.array([10.0, 5.0]), 0.003)
    assert np.allclose(policy, [1, 0])


def _zero_evaluator(_state: State) -> tuple[npt.NDArray[np.float32], float]:
    return np.zeros(COLS, dtype=np.float32), 0.0


def _play_moves(*actions: int) -> State:
    state = Connect4().initial_state()
    for action in actions:
        state = state.play(action)
    return state
