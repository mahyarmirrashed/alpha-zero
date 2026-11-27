import numpy as np
import torch

from alphazero.games.connect4 import Connect4
from alphazero.model import Model


def test_output_shapes_and_value_range():
    game = Connect4()
    model = Model(game, blocks=2, filters=16)
    batch = torch.randn(5, *game.observation_shape) * 10
    policy: torch.Tensor
    value: torch.Tensor
    policy, value = model(batch)  # pyright: ignore[reportAny]
    assert policy.shape == (5, game.num_actions)
    assert value.shape == (5,)
    assert value.detach().abs().max().item() <= 1


def test_accepts_state_observation():
    game = Connect4()
    model = Model(game, blocks=1, filters=8).eval()
    observation = game.initial_state().play(3).observation()
    batch = torch.tensor(np.stack([observation]))  # pyright: ignore[reportPrivateImportUsage]
    policy: torch.Tensor
    value: torch.Tensor
    with torch.no_grad():
        policy, value = model(batch)  # pyright: ignore[reportAny]
    assert policy.shape == (1, game.num_actions)
    assert value.shape == (1,)
