import json
import multiprocessing
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import typer
from bitbully import bitbully_core  # pyright: ignore[reportMissingTypeStubs]

from alphazero import evaluate, players
from alphazero.games.base import State
from alphazero.games.connect4 import Connect4
from alphazero.mcts import model_evaluator
from alphazero.model import Model

# Positions start with this many moves, chosen at random up to MAX_MOVES.
MIN_MOVES = 8
MAX_MOVES = 30
SIMULATIONS = [50, 200]

_solver: bitbully_core.BitBullyCore | None = None


@dataclass
class _Position:
    moves: list[int]
    scores: list[int]  # solver score of each column, from the player to move


def main(checkpoints: list[Path], positions: int = 2000) -> None:
    """Scores the moves of each checkpoint against the BitBully solver.

    Strong accuracy counts only the best moves, which win fastest or lose
    slowest. Weak accuracy counts every move that keeps the game result.
    """
    labelled_positions = _labelled_positions(positions)

    for checkpoint in checkpoints:
        _, model = evaluate.load_checkpoint(checkpoint)
        rng = np.random.default_rng(0)

        candidates = {"network": _network_player(model)}
        for simulations in SIMULATIONS:
            candidates[f"{simulations} sims"] = players.model_player(
                model, simulations, rng
            )

        for name, player in candidates.items():
            strong, weak = _accuracy(player, labelled_positions)
            typer.echo(f"{checkpoint} {name:9s} strong {strong:.1%}  weak {weak:.1%}")


def _accuracy(
    player: players.Player, labelled_positions: list[_Position]
) -> tuple[float, float]:
    strong = 0
    weak = 0

    for position in labelled_positions:
        state = _state_after(position.moves)
        legal_action_mask = state.legal_action_mask()
        scores = [
            score if legal_action_mask.item(column) else -(1 << 30)
            for column, score in enumerate(position.scores)
        ]
        best_score = max(scores)
        score = scores[player(state)]

        strong += score == best_score
        weak += _sign(score) == _sign(best_score)

    return strong / len(labelled_positions), weak / len(labelled_positions)


def _board_after(moves: list[int]) -> bitbully_core.BoardCore:
    board = bitbully_core.BoardCore()
    assert board.setBoard(moves)
    return board


def _labelled_positions(count: int) -> list[_Position]:
    cache = Path("runs") / f"solver-labels-{count}.json"
    if cache.exists():
        return [_Position(**item) for item in json.loads(cache.read_text())]  # pyright: ignore[reportAny]

    moves_lists = _random_move_lists(count, np.random.default_rng(123))

    start_time = time.perf_counter()
    with multiprocessing.Pool() as pool:
        scores_lists = pool.map(_solve, moves_lists, chunksize=1)
    elapsed_seconds = time.perf_counter() - start_time
    typer.echo(f"solved {count} positions in {elapsed_seconds:.0f}s")

    labelled_positions = [
        _Position(moves, scores) for moves, scores in zip(moves_lists, scores_lists)
    ]
    _ = cache.write_text(json.dumps([asdict(p) for p in labelled_positions]))
    return labelled_positions


def _network_player(model: Model) -> players.Player:
    evaluator = model_evaluator(model)

    def play(state: State) -> int:
        probabilities, _ = evaluator(state)
        legal_action_mask = state.legal_action_mask()
        return int(np.argmax(np.where(legal_action_mask, probabilities, -1)))

    return play


def _random_move_lists(count: int, rng: np.random.Generator) -> list[list[int]]:
    game = Connect4()
    move_lists: list[list[int]] = []

    while len(move_lists) < count:
        length = int(rng.integers(MIN_MOVES, MAX_MOVES + 1))
        state = game.initial_state()
        moves: list[int] = []

        while len(moves) < length and not state.is_terminal():
            legal_actions = np.flatnonzero(state.legal_action_mask())
            move = legal_actions.item(int(rng.integers(len(legal_actions))))
            moves.append(move)
            state = state.play(move)

        # Skip positions where the player to move wins at once, which are too easy.
        if len(moves) == length and not _board_after(moves).canWin():
            move_lists.append(moves)

    return move_lists


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)


def _solve(moves: list[int]) -> list[int]:
    global _solver
    if _solver is None:
        _solver = bitbully_core.BitBullyCore()

    return list(_solver.scoreMoves(_board_after(moves)))


def _state_after(moves: list[int]) -> State:
    state = Connect4().initial_state()
    for move in moves:
        state = state.play(move)
    return state


if __name__ == "__main__":
    typer.run(main)
