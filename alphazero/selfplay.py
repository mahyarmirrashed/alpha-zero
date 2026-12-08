import numpy as np
import numpy.typing as npt

from alphazero.buffer import Example
from alphazero.games.base import Game, State
from alphazero.mcts import (
    BatchedEvaluator,
    Evaluator,
    Steps,
    run_steps,
    run_steps_batched,
    search_steps,
    visit_policy,
)


def draw_seeds(rng: np.random.Generator, count: int) -> list[int]:
    return [int(rng.integers(1 << 32)) for _ in range(count)]


def game_steps(
    game: Game,
    simulations: int,
    *,
    c_puct: float = 2.0,
    noise_epsilon: float = 0.25,
    noise_alpha: float = 1.0,
    sampled_moves: int = 10,
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> Steps[list[Example]]:
    rng = rng or np.random.default_rng()

    state = game.initial_state()
    positions: list[tuple[State, npt.NDArray[np.float64]]] = []

    while not state.is_terminal():
        counts = yield from search_steps(
            state,
            simulations,
            c_puct=c_puct,
            noise_epsilon=noise_epsilon,
            noise_alpha=noise_alpha,
            rng=rng,
        )
        policy = visit_policy(counts, 1.0)
        positions.append((state, policy))

        temperature = 1.0 if len(positions) <= sampled_moves else 0.0
        move_policy = visit_policy(counts, temperature)
        action = int(rng.choice(len(move_policy), p=move_policy))
        state = state.play(action)

    return _examples(positions, state.outcome(), augment)


def generate_game_examples(
    game: Game,
    evaluator: Evaluator,
    simulations: int,
    *,
    c_puct: float = 2.0,
    noise_epsilon: float = 0.25,
    noise_alpha: float = 1.0,
    sampled_moves: int = 10,
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> list[Example]:
    """Plays one game. Early moves are sampled, later moves are the most visited."""
    steps = game_steps(
        game,
        simulations,
        c_puct=c_puct,
        noise_epsilon=noise_epsilon,
        noise_alpha=noise_alpha,
        sampled_moves=sampled_moves,
        augment=augment,
        rng=rng,
    )
    return run_steps(steps, evaluator)


def generate_game_examples_batched(
    game: Game,
    evaluator: BatchedEvaluator,
    simulations: int,
    rngs: list[np.random.Generator],
    *,
    c_puct: float = 2.0,
    noise_epsilon: float = 0.25,
    noise_alpha: float = 1.0,
    sampled_moves: int = 10,
    augment: bool = False,
) -> list[list[Example]]:
    """Plays one game per generator, all together, so their evaluations are batched."""
    all_steps = [
        game_steps(
            game,
            simulations,
            c_puct=c_puct,
            noise_epsilon=noise_epsilon,
            noise_alpha=noise_alpha,
            sampled_moves=sampled_moves,
            augment=augment,
            rng=rng,
        )
        for rng in rngs
    ]
    return run_steps_batched(all_steps, evaluator)


def _examples(
    positions: list[tuple[State, npt.NDArray[np.float64]]],
    final_outcome: float,
    augment: bool,
) -> list[Example]:
    """The final outcome is for the player to move after the last position."""
    examples: list[Example] = []

    for index, (state, policy) in enumerate(positions):
        moves_left = len(positions) - index
        sign = 1.0 if moves_left % 2 == 0 else -1.0
        value = final_outcome * sign

        if augment:
            pairs = state.symmetries(policy)
        else:
            pairs = [(state.observation(), policy)]

        for observation, pair_policy in pairs:
            examples.append(Example(observation, pair_policy, value))

    return examples
