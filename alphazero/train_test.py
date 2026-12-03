import json
from dataclasses import asdict
from pathlib import Path

import pytest

from alphazero.config import Config
from alphazero.train import run


def test_run_writes_config_and_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    config = Config(
        blocks=1,
        filters=8,
        games_per_iteration=2,
        simulations_per_move=4,
        iterations=2,
        steps_per_iteration=3,
        batch_size=16,
    )

    run_dir = run(config)

    assert run_dir.parent == Path("runs")
    saved: object = json.loads((run_dir / "config.json").read_text())  # pyright: ignore[reportAny]
    assert saved == asdict(config)
    assert (run_dir / "checkpoint-1.pt").exists()
    assert (run_dir / "checkpoint-2.pt").exists()
