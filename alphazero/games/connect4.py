"""Connect 4 on a 6x7 board. Row 0 is the top row."""

from typing import final, override

import numpy as np
import numpy.typing as npt

from alphazero.config import Config
from alphazero.games.base import Game, State

Board = npt.NDArray[np.int8]

ROWS = 6
COLS = 7
DIRECTIONS = [(0, 1), (1, 0), (1, 1), (1, -1)]


def _is_winning_move(board: Board, row: int, col: int) -> bool:
    """Whether the piece just placed at (row, col) makes four in a row."""
    player = board.item(row, col)
    for dr, dc in DIRECTIONS:
        count = 1
        for sign in (1, -1):
            r, c = row + sign * dr, col + sign * dc
            while 0 <= r < ROWS and 0 <= c < COLS and board[r, c] == player:
                count += 1
                r, c = r + sign * dr, c + sign * dc
        if count >= 4:
            return True
    return False


@final
class Connect4State(State):
    """The board is canonical: 1 is the player to move, -1 is the opponent."""

    def __init__(self, board: Board, lost: bool = False):
        board.flags.writeable = False
        self._board = board
        self._lost = lost  # the opponent just completed four in a row

    @override
    def is_terminal(self) -> bool:
        return self._lost or bool(self._board[0, :].all())

    @override
    def key(self) -> bytes:
        return self._board.tobytes()

    @override
    def legal_action_mask(self) -> npt.NDArray[np.bool_]:
        if self.is_terminal():
            return np.zeros(COLS, dtype=bool)
        return ~self._board[0, :].astype(np.bool_)  # top cell empty: column has room

    @override
    def observation(self) -> np.ndarray:
        return np.stack([self._board == 1, self._board == -1]).astype(np.float32)

    @override
    def outcome(self) -> float:
        if not self.is_terminal():
            raise ValueError("state is not terminal")
        return -1.0 if self._lost else 0.0

    @override
    def play(self, action: int) -> "Connect4State":
        if not self.legal_action_mask()[action]:
            raise ValueError(f"illegal action {action}")
        row = max(r for r in range(ROWS) if self._board[r, action] == 0)
        board = self._board.copy()
        board[row, action] = 1
        opponent_won = _is_winning_move(board, row, action)
        # Our win is the next player's loss.
        return Connect4State(-board, lost=opponent_won)

    @override
    def render(self) -> str:
        symbols = {0: ".", 1: "x", -1: "o"}

        lines = [
            " ".join(symbols[self._board.item(row, col)] for col in range(COLS))
            for row in range(ROWS)
        ]
        lines.append(" ".join(str(col) for col in range(COLS)))

        return "\n".join(lines)

    @override
    def symmetries(self, policy: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        mirrored_observation = self.observation()[:, :, ::-1].copy()
        mirrored_policy = policy[::-1].copy()
        return [
            (self.observation(), policy),
            (mirrored_observation, mirrored_policy),
        ]


@final
class Connect4(Game):
    num_actions = COLS
    observation_shape = (2, ROWS, COLS)

    @staticmethod
    @override
    def default_config() -> Config:
        return Config(game="connect4")

    @override
    def initial_state(self) -> Connect4State:
        return Connect4State(np.zeros((ROWS, COLS), dtype=np.int8))
