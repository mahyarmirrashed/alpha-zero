import numpy as np
import numpy.typing as npt

from alphazero.games.base import State


def uniform_evaluator(state: State) -> tuple[npt.NDArray[np.float32], float]:
    action_count = len(state.legal_action_mask())
    return np.ones(action_count, dtype=np.float32), 0.0
