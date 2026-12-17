# pyright: reportPrivateImportUsage=false
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from alphazero.config import Config
from alphazero.evaluate import load_checkpoint, play_human, play_match
from alphazero.games.base import State
from alphazero.games.connect4 import Connect4
from alphazero.model import Model
from alphazero.players import Player


def test_load_checkpoint(tmp_path: Path):
    config = Config(blocks=1, filters=8)
    _ = (tmp_path / "config.json").write_text(json.dumps(asdict(config)))
    model = Model(
        Connect4(),
        config.blocks,
        config.filters,
        config.policy_filters,
        config.value_filters,
    )
    torch.save(model.state_dict(), tmp_path / "checkpoint-1.pt")

    _, loaded = load_checkpoint(tmp_path / "checkpoint-1.pt")

    for expected, actual in zip(model.parameters(), loaded.parameters()):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("human_first", "expected"), [(True, "you won"), (False, "you lost")]
)
def test_play_human_reports_the_result_for_the_human(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    human_first: bool,
    expected: str,
):
    # The human skips an illegal answer, then stacks column 0 against column 1.
    answers = iter(["x", "9", "0", "0", "0", "0"])

    def read_answer(_prompt: str) -> str:
        return next(answers)

    monkeypatch.setattr("builtins.input", read_answer)

    play_human(Connect4(), _column_player(1), human_first=human_first)

    assert capsys.readouterr().out.splitlines()[-1] == expected


def test_play_match_counts_from_player_a_and_alternates_sides():
    # Whoever moves first wins by stacking a column. Player A moves first in games 0 and 2.
    wins, draws, losses = play_match(
        Connect4(),
        _column_player(0),
        _column_player(1),
        3,
        opening_moves=0,
        rng=np.random.default_rng(0),
    )
    assert (wins, draws, losses) == (2, 0, 1)


def _column_player(column: int) -> Player:
    def play(_state: State) -> int:
        return column

    return play
