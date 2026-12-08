# AlphaZero

AlphaZero from scratch in Python and PyTorch, for two-player, zero-sum games
with perfect information.

## Usage

Using `nix develop`, run these from the repo root:

```
python -m alphazero train [--game NAME] [--config PATH | --resume RUN_DIR]
python -m alphazero eval CHECKPOINT [--opponent random|mcts|PATH]
python -m alphazero play CHECKPOINT
```

Each run writes its config, checkpoints and `metrics.jsonl` to `runs/`. Training
runs on a GPU with `device` set to `cuda` in the configuration. `eval` and
`play` run on the CPU.
