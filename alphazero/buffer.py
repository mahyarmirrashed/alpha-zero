from typing import NamedTuple, final

import numpy as np
import numpy.typing as npt


class Example(NamedTuple):
    observation: npt.NDArray[np.float32]
    policy: npt.NDArray[np.float64]
    value: float  # outcome for the player to move


@final
class ReplayBuffer:
    """Keeps the most recent examples. The capacity counts examples."""

    def __init__(self, capacity: int, rng: np.random.Generator | None = None):
        self._capacity: int = capacity
        self._rng: np.random.Generator = rng or np.random.default_rng()
        self._examples: list[Example] = []
        self._next_index: int = 0  # slot of the oldest example once the buffer is full

    def __len__(self) -> int:
        return len(self._examples)

    def add(self, examples: list[Example]) -> None:
        for example in examples:
            if len(self._examples) < self._capacity:
                self._examples.append(example)
            else:
                self._examples[self._next_index] = example
                self._next_index = (self._next_index + 1) % self._capacity

    def get_state(self) -> tuple[list[Example], int]:
        return list(self._examples), self._next_index

    def load_state(self, examples: list[Example], next_index: int) -> None:
        self._examples = examples
        self._next_index = next_index

    def sample(self, batch_size: int) -> list[Example]:
        if batch_size > len(self._examples):
            raise ValueError("batch size is larger than the buffer")

        indices: npt.NDArray[np.intp] = self._rng.choice(
            len(self._examples), batch_size, replace=False
        )
        return [self._examples[indices.item(k)] for k in range(batch_size)]
