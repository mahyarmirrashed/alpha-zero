import numpy as np
import numpy.typing as npt

from alphazero.buffer import ReplayBuffer
from alphazero.games.base import State
from alphazero.games.connect4 import COLS, ROWS, Connect4
from alphazero.mcts import Evaluation
from alphazero.selfplay import generate_game_examples, generate_game_examples_batched
from alphazero.testing import uniform_evaluator


def test_examples_have_the_right_shapes_and_policies():
    examples = generate_game_examples(
        Connect4(), uniform_evaluator, 10, rng=np.random.default_rng(0)
    )

    assert 7 <= len(examples) <= ROWS * COLS
    for example in examples:
        assert example.observation.shape == (2, ROWS, COLS)
        assert example.policy.shape == (COLS,)
        assert np.isclose(np.sum(example.policy), 1.0)
        assert example.value in (-1.0, 0.0, 1.0)


def test_policy_is_zero_on_full_columns():
    examples = generate_game_examples(
        Connect4(), uniform_evaluator, 10, rng=np.random.default_rng(0)
    )

    for example in examples:
        column_pieces = np.sum(example.observation, axis=(0, 1))  # pyright: ignore[reportAny]
        full_columns: npt.NDArray[np.bool_] = column_pieces == ROWS  # pyright: ignore[reportAny]
        assert (example.policy[full_columns] == 0).all()  # pyright: ignore[reportAny]


def test_value_flips_sign_each_move_and_the_last_mover_wins():
    decisive_games = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        examples = generate_game_examples(Connect4(), uniform_evaluator, 10, rng=rng)
        values = [example.value for example in examples]

        # The player who made the last move won, or the game was drawn.
        assert values[-1] in (0.0, 1.0)
        if values[-1] == 1.0:
            decisive_games += 1
            for earlier, later in zip(values, values[1:]):
                assert earlier == -later
        else:
            assert all(value == 0.0 for value in values)

    assert decisive_games > 0


def test_augment_adds_the_mirrored_position():
    plain = generate_game_examples(
        Connect4(), uniform_evaluator, 10, rng=np.random.default_rng(0)
    )
    augmented = generate_game_examples(
        Connect4(), uniform_evaluator, 10, augment=True, rng=np.random.default_rng(0)
    )

    assert len(augmented) == 2 * len(plain)
    original, mirrored = augmented[0], augmented[1]
    assert np.array_equal(original.observation, plain[0].observation)
    assert np.array_equal(mirrored.observation, original.observation[:, :, ::-1])
    assert np.array_equal(mirrored.policy, original.policy[::-1])
    assert mirrored.value == original.value


def test_policy_target_is_not_one_hot_when_moves_are_greedy():
    examples = generate_game_examples(
        Connect4(),
        uniform_evaluator,
        30,
        sampled_moves=0,
        rng=np.random.default_rng(0),
    )

    assert examples[0].policy.max() < 1.0


def test_games_are_reproducible_with_a_seed():
    first = generate_game_examples(
        Connect4(), uniform_evaluator, 10, rng=np.random.default_rng(3)
    )
    second = generate_game_examples(
        Connect4(), uniform_evaluator, 10, rng=np.random.default_rng(3)
    )

    assert len(first) == len(second)
    for a, b in zip(first, second):
        assert np.array_equal(a.observation, b.observation)
        assert np.array_equal(a.policy, b.policy)
        assert a.value == b.value


def test_many_games_match_single_games_and_share_evaluator_calls():
    batch_sizes: list[int] = []

    def evaluate_batch(states: list[State]) -> list[Evaluation]:
        batch_sizes.append(len(states))
        return [uniform_evaluator(state) for state in states]

    together = generate_game_examples_batched(
        Connect4(),
        evaluate_batch,
        10,
        [np.random.default_rng(seed) for seed in range(3)],
    )

    assert max(batch_sizes) == 3
    for seed, examples in enumerate(together):
        alone = generate_game_examples(
            Connect4(), uniform_evaluator, 10, rng=np.random.default_rng(seed)
        )
        assert len(examples) == len(alone)
        for a, b in zip(examples, alone):
            assert np.array_equal(a.observation, b.observation)
            assert np.array_equal(a.policy, b.policy)
            assert a.value == b.value


def test_a_batch_of_games_fills_the_buffer():
    buffer = ReplayBuffer(1000, np.random.default_rng(0))
    for seed in range(3):
        rng = np.random.default_rng(seed)
        buffer.add(generate_game_examples(Connect4(), uniform_evaluator, 10, rng=rng))

    batch = buffer.sample(8)
    assert len(batch) == 8
    for example in batch:
        assert example.observation.shape == (2, ROWS, COLS)
        assert example.policy.shape == (COLS,)
