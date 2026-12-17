# AGENTS.md

AlphaZero from scratch in Python and PyTorch, for Connect 4. The game interface
stays general for two-player, zero-sum, perfect-information games, but we
dropped checkers and chess, so Connect 4 is the only game.

## Read first

1. `PLAN.md`: the decisions, the CLI design and what each stage produced.
2. `RESEARCH.md`: notes from the papers and reference code, and our measured
   results. Claims are tagged verified, snippet, inferred, measured or memory.
   Keep using these tags when you add to it, and do not state unverified numbers
   as facts.
3. `PROVISIONING.md`, before touching the cloud VM.
4. `TODO.md`, if it exists: a scratch list of ideas we have not tried. It is not
   committed.

These notes live on the `dev` branch. `main` has code only, so work on `dev`.

## Repo state

Connect 4 is the only game, and the project is wrapped up. The best run plays
about 95% of positions correctly with search (see `RESEARCH.md`).

- `alphazero/games/`: the `Game` and `State` interface, Connect 4, and a
  registry from game names to classes. `State.render()` draws a position.
- `alphazero/model.py`: `Model`, a residual network with a policy head and a
  value head. `Config.policy_filters` and `Config.value_filters` set the head
  widths.
- `alphazero/mcts.py`: `search` and `search_steps`, a generator that yields each
  state to evaluate. `model_evaluator` and `model_evaluator_batched` score one
  state or many. `run_steps` and `run_steps_batched` drive the generators.
- `alphazero/selfplay.py`: `generate_game_examples` plays one game, and
  `generate_game_examples_batched` plays many in lockstep with one network call
  per round.
- `alphazero/buffer.py`, `config.py` (`Config`), `train.py` (`run`) and
  `train_state.py` (`state.pt`, for `train --resume RUN_DIR`).
- `alphazero/workers.py`: `WorkerPool` runs worker processes that each hold a
  model on one GPU and read one shared copy of the weights. `Config.workers` is
  1 by default, which plays in the main process.
- `alphazero/players.py` and `evaluate.py`: the players (random, plain MCTS,
  model), `load_checkpoint`, `play_match` and `play_human`.
- `python -m alphazero train`, `eval` and `play` are the commands. Training runs
  on CUDA (`Config.device`) on a 2 L4 VM. `eval`, `play` and scoring stay on the
  CPU.
- `scripts/score_checkpoints.py` scores a checkpoint's moves against the
  BitBully solver. Run it from the repo root with
  `python -m scripts.score_checkpoints CHECKPOINT...`. The solver is packaged in
  `packages/bitbully.nix`, for the default shell only.
- `pyproject.toml` has no `[build-system]` and no `[project.scripts]` on
  purpose. We are not packaging yet.
- Layout is flat: `alphazero/` sits at the repo root.
- Tests sit next to the code they test, as `*_test.py` files (like Go). There is
  no `tests/` directory.

## Environment

- Run everything inside `nix develop`. The agent shell is already inside it, so
  call `pytest`, `ruff`, `basedpyright` and the rest directly. Do not wrap
  commands in `nix develop --command`. Dependencies come from `flake.nix`, not
  from `pyproject.toml`. Keep the two lists in sync when you add a dependency. A
  shell keeps the packages it was entered with, so re-enter it after the flake
  changes.
- `flake.nix` pins basedpyright to the version the editor uses (1.39.3), through
  the separate `nixpkgs-basedpyright` input. Ask before running `nix` commands
  that change the flake or the lockfile. The `# pyright: ignore` comments below
  are only valid for the pinned version.
- Ask before adding a dependency.
- Run the code with `python -m alphazero <command>` from the repo root.
- Torch runs on CPU by default.
- Long runs use one Google Cloud VM with GPUs, made with `gcloud`. The target
  was a `g2-standard-96` with 8 L4 GPUs, which was out of stock in every zone we
  tried. A 2 L4 `g2-standard-24` came up as a Flex-start VM. There is no
  Kubernetes. Ask before creating, starting, stopping or deleting an instance,
  because it is billed by the hour. Read-only `gcloud` commands are fine.
- `PROVISIONING.md` has the commands to get a new VM from the saved image. Do
  not follow it on your own. Tell the user what you plan to run, and wait for
  their confirmation before each billable step: creating the requests, keeping
  one VM, and deleting the others. Requests in every zone can start several VMs
  at once, and each one bills from the moment it starts.
- Profile and time on the VM, not on the Mac.
- `flake.nix` has a second dev shell, `cuda`, for `x86_64-linux` only. Its
  Python environment comes from the Flox nixpkgs input, so torch can be fetched
  from `cache.flox.dev`. Use it on the VM with `nix develop .#cuda`. Do not run
  `nix` commands on the Mac to test it. It runs Python 3.14 and torch 2.15,
  while the default shell runs Python 3.12, because Flox caches torch only for
  its default `python3`. The tests pass in both. The solver is not in the `cuda`
  shell.
- On the VM, torch finds the NVIDIA driver only if `/run/opengl-driver/lib`
  holds symlinks to the host's `libcuda.so*`. `/run` is cleared on reboot, so
  redo them after a restart. `PROVISIONING.md` section 4 has the command.
- Lefthook runs `ruff format --check`, `ruff check` and `basedpyright` on staged
  Python files before each commit. It checks the staged copy, so unstaged edits
  are not seen, but imports resolve from the working tree. When a rename is
  split from its users, commit the rename first. To check the working tree, run
  `basedpyright alphazero scripts` yourself. Pytest is not hooked in yet. Run it
  by hand: `pytest -q`.
- Prettier is available but not hooked in. `.prettierrc` wraps markdown prose,
  so run `prettier --write` on markdown files you edit.

## Working rules

- Keep everything as simple and minimal as possible. Add options and features
  only when they are needed, but design so adding them needs little refactoring.
  Say plainly when a change is not worth it.
- Do not commit, stage or push unless asked. Suggest commit messages with the
  `commit-message` skill, and keep to one logical change per commit, with no
  "and" in the subject. Suggest the order and the files for each. When asked to
  stage hunks, stage them and let the user commit.
- The user is not deeply familiar with machine learning. Keep answers short and
  simple, with the context needed and no more.
- Be honest about what you checked and what you did not. Run the check before
  saying a fix worked.
- Keep shell commands simple. Do not write to `/tmp`. Complicated one-liners and
  `/tmp` usage were rejected. Do not use a `pkill -f` pattern that appears in
  your own command line. Send each VM delete as its own command.
- Read files with the read tool, not `cat` or `sed`.
- Run `ruff`, `basedpyright` and `pytest` after every code edit, and fix what
  they report. Do not assume a fix worked.
- Do not guess hyperparameters. Look for a source and tag the claim.
- Keep docs and docstrings short. Do not describe code that lives in another
  package.
- Do not leave stray files at the repo root or on the VM. Name configs by what
  they hold, for example `connect4-600games-300iterations.json`, and write
  training logs to `log.log`.
- The user asks "should we..." as a question. Answer with an opinion and show
  the proposed code, then apply it once they say yes.

## Code style

- Names say what a thing holds or does: `legal_action_mask`, not
  `legal_actions`, because it returns a mask. Related names follow one pattern,
  so the batched versions end in `_batched`.
- Methods of `State` are in alphabetical order. A game's state class keeps the
  same order, with `__init__` first. Module functions are alphabetical too:
  public first, then private helpers. Private classes go at the top.
- Blank lines between the steps of a function, so each group reads as one step.
  Use one step per line with a named variable, and no expressions that the
  formatter wraps over several lines. A loop that appends to an annotated list
  reads better than a wrapped comprehension.
- Options that follow the main arguments are keyword-only.
- In `__init__`, assign the constructor arguments first, in signature order, and
  then the internal state.
- Config field names say what they count, and sit under short labels such as
  `# Self-play`, in data-flow order.
- Log lines and CLI output are lowercase fragments.
- Own-line comments are full sentences, capitalized, with a period. End-of-line
  comments are short lowercase fragments with no period.
- Docstrings only say what the signature cannot, such as a sign convention.
- `__init__.py` files are empty.
- Test helpers are private, with a leading underscore, and sit below the tests.
  `testing.py` holds the one shared helper, `uniform_evaluator`. A nested `def`
  inside a test is fine, and ruff rejects an assigned lambda.
- basedpyright is strict. Numpy indexing and `==` on arrays are typed `Any`.
  Annotate with `npt.NDArray[...]`, read single cells with `.item(...)`, build
  boolean arrays with `.astype(np.bool_)`, and assign unused call results to
  `_`. Expect the same kind of warnings from torch.
- Torch typing, which the strict checker needs:
  - `nn.Module` subclasses are `@final`, and each attribute is annotated, as in
    `self.conv1: nn.Conv2d = ...`.
  - `super().__init__()` needs `# pyright: ignore[reportUnknownMemberType]`.
  - Calling a submodule returns `Any`. Assign the result to an annotated
    variable and add `# pyright: ignore[reportAny]`.
  - Use `torch.nn.functional` (`F.relu`), not `torch.relu`.
  - `torch.tensor` and `torch.from_numpy` need
    `# pyright: ignore[reportPrivateImportUsage]`.
- No module docstrings, except one short line where the code cannot say it.
- Do not add comments or docstrings the user did not ask for. A class that
  follows a paper gets a docstring that links the paper, as in `Model`.

## Design decisions

- Game states are immutable objects with `legal_action_mask()`, `play(a)`,
  `is_terminal()`, `outcome()`, `observation()`, `key()` and optional
  `symmetries()`. See Stage 1 in `PLAN.md`.
- Everything game-specific lives in `alphazero/games/`. The model reads its
  input shape and action count from the game.
- One `Config` dataclass holds every setting, with a default for each. Each game
  supplies its own default `Config`. CLI commands are thin wrappers that build a
  `Config` and call a plain function.
- No checkpoint gating. One network is trained continuously, as in the AlphaZero
  paper.
- Each run writes `config.json`, checkpoints and `metrics.jsonl` to `runs/`
  (gitignored).
- Known limits, which Connect 4 does not hit: `search` can loop forever if a
  game can return to an earlier position, and the search and self-play assume
  the player to move flips on every action. Ties in `argmax` go to the lowest
  action, so `mcts_player` is deterministic, and `play_match` gets its variety
  from 4 random opening plies.
- Decided not to add: parameter validation on internal functions, an overload of
  `ReplayBuffer.add`, type aliases for numpy arrays, a second random generator,
  and a settings object for the self-play functions.
