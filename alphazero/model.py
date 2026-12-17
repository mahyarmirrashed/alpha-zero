from typing import final, override

import torch
from torch import nn
from torch.nn import functional as F

from alphazero.games.base import Game


@final
class ResidualBlock(nn.Module):
    def __init__(self, filters: int):
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.conv1: nn.Conv2d = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.norm1: nn.BatchNorm2d = nn.BatchNorm2d(filters)
        self.conv2: nn.Conv2d = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.norm2: nn.BatchNorm2d = nn.BatchNorm2d(filters)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y: torch.Tensor = F.relu(self.norm1(self.conv1(x)))  # pyright: ignore[reportAny]
        y = self.norm2(self.conv2(y))  # pyright: ignore[reportAny]
        return F.relu(x + y)


@final
class Model(nn.Module):
    """Based on https://ai6034.mit.edu/wiki/images/Nature24270_AlphaGoZero.pdf"""

    def __init__(
        self,
        game: Game,
        blocks: int = 4,
        filters: int = 64,
        policy_filters: int = 2,
        value_filters: int = 1,
    ):
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        channels, height, width = game.observation_shape

        # The stem turns the input planes into `filters` feature maps.
        self.stem: nn.Sequential = nn.Sequential(
            nn.Conv2d(channels, filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(filters),
            nn.ReLU(),
        )
        # The tower of residual blocks is shared by both heads.
        self.tower: nn.Sequential = nn.Sequential(
            *[ResidualBlock(filters) for _ in range(blocks)]
        )
        # The policy head scores each action.
        self.policy_head: nn.Sequential = nn.Sequential(
            nn.Conv2d(filters, policy_filters, 1, bias=False),
            nn.BatchNorm2d(policy_filters),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(policy_filters * height * width, game.num_actions),
        )
        # The value head estimates the outcome, as a single number.
        self.value_head: nn.Sequential = nn.Sequential(
            nn.Conv2d(filters, value_filters, 1, bias=False),
            nn.BatchNorm2d(value_filters),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(value_filters * height * width, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Tanh(),
        )

    @override
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features: torch.Tensor = self.tower(self.stem(x))  # pyright: ignore[reportAny]
        policy: torch.Tensor = self.policy_head(features)  # pyright: ignore[reportAny]
        value: torch.Tensor = self.value_head(features)  # pyright: ignore[reportAny]
        return policy, value.squeeze(1)
