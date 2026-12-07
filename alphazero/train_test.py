import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from alphazero.config import Config
from alphazero.train import run


def test_run_writes_config_and_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    config = _tiny_config(iterations=2)

    run_dir = run(config)

    assert run_dir.parent == Path("runs")
    saved: object = json.loads((run_dir / "config.json").read_text())  # pyright: ignore[reportAny]
    assert saved == asdict(config)
    assert (run_dir / "checkpoint-1.pt").exists()
    assert (run_dir / "checkpoint-2.pt").exists()
    metrics = (run_dir / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(line)["iteration"] for line in metrics] == [1, 2]


def test_run_with_workers_writes_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    config = replace(_tiny_config(iterations=2), workers=2)

    run_dir = run(config)

    assert (run_dir / "checkpoint-1.pt").exists()
    assert (run_dir / "checkpoint-2.pt").exists()


def test_resume_matches_an_uninterrupted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    straight_dir = tmp_path / "straight"
    straight_dir.mkdir()
    monkeypatch.chdir(straight_dir)
    straight_run = run(_tiny_config(iterations=4))

    split_dir = tmp_path / "split"
    split_dir.mkdir()
    monkeypatch.chdir(split_dir)
    first_half = run(_tiny_config(iterations=2))
    second_half = run(_tiny_config(iterations=4), first_half)

    assert second_half == first_half
    straight_weights: dict[str, torch.Tensor] = torch.load(  # pyright: ignore[reportAny]
        straight_dir / straight_run / "checkpoint-4.pt", weights_only=True
    )
    resumed_weights: dict[str, torch.Tensor] = torch.load(  # pyright: ignore[reportAny]
        split_dir / second_half / "checkpoint-4.pt", weights_only=True
    )
    for name, weights in straight_weights.items():
        assert weights.equal(resumed_weights[name])


def _tiny_config(iterations: int) -> Config:
    return Config(
        blocks=1,
        filters=8,
        games_per_iteration=2,
        simulations_per_move=4,
        iterations=iterations,
        steps_per_iteration=3,
        batch_size=16,
    )
