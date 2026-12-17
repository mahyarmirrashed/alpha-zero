# Plan

Build AlphaZero from scratch for Connect 4, behind a game interface for
two-player, zero-sum, perfect-information games. We dropped checkers and chess
(Stages 8 and 10), so Connect 4 is the only game. The project is wrapped up. See
`RESEARCH.md` for the sources behind these choices and our results.

## Decisions

- Keep everything as simple and minimal as possible. Add options and features
  only when we need them, but design the code so adding them needs little
  refactoring.
- Python 3.12 with PyTorch. Dependencies come from `flake.nix`. The `cuda` dev
  shell uses Flox's default `python3` (3.14 today), because Flox caches CUDA
  torch only for that Python.
- Flat layout: the `alphazero/` package sits at the repo root.
- Run with `python -m alphazero <command>`. Packaging comes later.
- Game states are immutable objects.
- Following the AlphaZero paper, there is no checkpoint gating. One network is
  trained continuously.
- Each run writes its config, checkpoints and `metrics.jsonl` (one line per
  iteration) to a gitignored `runs/` directory. We dropped MLflow, because its
  dashboard is too cluttered for three numbers.
- Local development runs on the Mac, on CPU. Long runs use one Google Cloud VM
  with 2 L4 GPUs (`g2-standard-24`), made with `gcloud`. The 8 L4 machine was
  never available. There is no Kubernetes.
- We have a Connect 4 solver (BitBully, packaged in `packages/bitbully.nix`) to
  score checkpoints. `scripts/score_checkpoints.py` uses it.

## CLI

```
python -m alphazero train [--game NAME] [--config PATH | --resume RUN_DIR]
python -m alphazero eval CHECKPOINT [--opponent random|mcts|PATH] [--games N] [--simulations N] [--opponent-simulations N]
python -m alphazero play CHECKPOINT [--simulations N] [--human-first/--no-human-first]
python -m scripts.score_checkpoints CHECKPOINT... [--positions N]
```

- `alphazero/__main__.py` calls the Typer app in `alphazero/cli.py`.
- One `Config` dataclass in `config.py` holds every setting with a default. Each
  game supplies its own default `Config`, and the training code reads only from
  `Config`.
- `train` is a thin wrapper that builds a `Config` and calls
  `train.run(config)`. Exposing a new setting means adding one typed parameter
  to the command and passing it into `Config`. `eval` and `play` have no
  `Config`: they build their players in the command and call
  `evaluate.play_match` or `evaluate.play_human`.
- Each run writes its `Config` to `config.json` in `runs/<game>-<timestamp>/`.
- Device is a `Config` field that defaults to CPU. `eval` and `play` stay on the
  CPU.

## Stages

Each stage ended with something we could run and check.

0. **Setup.** Nix flake, lefthook with ruff, `pyproject.toml`, `.gitignore`,
   research notes.
1. **Game interface and Connect 4.** `alphazero/games/base.py` has the `Game`
   and state interface. A state is immutable and provides `legal_action_mask()`,
   `play(a)`, `is_terminal()`, `outcome()` (from the viewpoint of the player to
   move), `observation()` (canonical form), `key()` (hashable) and optional
   `symmetries()`.
2. **Model.** A residual network with a policy head and a value head. Its input
   shape and action count come from the game. Size is set by the number of
   blocks, the filters and the head widths.
3. **MCTS.** PUCT selection, expansion with network priors, backup with sign
   flips, legal-move masking, Dirichlet noise at the root, and a visit-count
   policy with temperature.
4. **Self-play and replay buffer.** Games produce `(observation, pi, z)`
   examples. The first moves are sampled with temperature, then the most visited
   move is played. The buffer is fixed-size with uniform sampling, and optional
   symmetry augmentation.
5. **Training loop and `train` command.** A synchronous loop: self-play,
   training steps, a checkpoint and a metrics line per iteration. Loss is value
   MSE plus policy cross entropy, with weight decay.
6. **Evaluation, `eval` and `play`.** Opponents are random, plain MCTS with
   rollouts, and another checkpoint. `play` is human against agent.
7. **Tune on Connect 4.** `train --resume RUN_DIR` continues from `state.pt`. We
   ran experiments on simulations per move, training steps, `c_puct`, network
   size and head size, and scored them against the solver. The best run (8
   blocks, 128 filters, heads of 32 filters) plays about 95% of positions
   correctly with search, and a 300 iteration run takes about 2 hours on the 2
   L4 VM. We stopped short of near-perfect play. The results are in
   `RESEARCH.md`, under "Connect 4 results".
8. **Checkers.** Dropped. We decided to do only Connect 4.
9. **Scale.** Self-play was the bottleneck, so we made it fast, in two steps:
   - **9a, worker processes.** Workers share one copy of the weights. About 8.7
     times the single-process loop at 12 workers.
   - **9b, batched leaf evaluation.** `search` is a generator, and many games
     play in lockstep with one network call per round, on the GPU. About 43
     games/s in the training loop, against 0.47 for the single process loop. A
     profile showed the network call at about 92% of self-play time and the tree
     at about 6%, so a native extension was not needed.
10. **Chess.** Dropped.

## Open questions

- Why Connect 4 strength plateaus at about 95% weak accuracy, against 99.8% in
  the Oracle post (see `RESEARCH.md`). Ideas we did not try, such as a learning
  rate schedule, are in the "Not tried" list there.
