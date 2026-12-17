import numpy as np
import numpy.typing as npt

from alphazero.buffer import Example
from alphazero.config import Config
from alphazero.games.registry import GAMES
from alphazero.model import Model
from alphazero.workers import WorkerPool


def test_games_repeat_for_a_seed_and_follow_updated_weights():
    config = Config(blocks=1, filters=8, simulations_per_move=8, workers=2)
    model = Model(
        GAMES[config.game](),
        config.blocks,
        config.filters,
        config.policy_filters,
        config.value_filters,
    )

    with WorkerPool(config, model) as pool:

        def play() -> npt.NDArray[np.float64]:
            return _policies(pool.play_games(2, np.random.default_rng(1)))

        first = play()
        again = play()

        for parameter in model.parameters():
            _ = parameter.data.add_(1.0)
        pool.update_weights(model)
        updated = play()

    assert np.array_equal(first, again)
    assert not np.array_equal(first, updated)


def _policies(games: list[list[Example]]) -> npt.NDArray[np.float64]:
    policies = [example.policy for examples in games for example in examples]
    return np.stack(policies)
