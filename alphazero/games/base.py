from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt

from alphazero.config import Config


class State(ABC):
    @abstractmethod
    def is_terminal(self) -> bool: ...

    @abstractmethod
    def key(self) -> bytes: ...

    @abstractmethod
    def legal_action_mask(self) -> npt.NDArray[np.bool_]:
        """Boolean array over all actions, True where the action is legal."""

    @abstractmethod
    def observation(self) -> np.ndarray:
        """The position as seen by the player to move."""

    @abstractmethod
    def outcome(self) -> float:
        """1 win, 0 draw, -1 loss, for the player to move. Terminal states only."""

    @abstractmethod
    def play(self, action: int) -> "State": ...

    @abstractmethod
    def render(self) -> str:
        """The position as text, as seen by the player to move."""

    def symmetries(self, policy: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Equivalent (observation, policy) pairs."""
        return [(self.observation(), policy)]


class Game(ABC):
    num_actions: int  # length of the legal_action_mask() and of the policy
    observation_shape: tuple[int, ...]  # shape of State.observation()

    @staticmethod
    @abstractmethod
    def default_config() -> Config: ...

    @abstractmethod
    def initial_state(self) -> State: ...
