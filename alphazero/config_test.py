import json
from dataclasses import asdict
from pathlib import Path

from alphazero.config import Config


def test_load_reads_what_asdict_wrote(tmp_path: Path):
    config = Config(simulations_per_move=7, learning_rate=0.5)
    path = tmp_path / "config.json"
    _ = path.write_text(json.dumps(asdict(config)))

    assert Config.load(path) == config
