# Research notes

Notes for building AlphaZero from scratch for multiple games. Each claim is
tagged:

- **[verified]**: read in the cited source during this research.
- **[snippet]**: seen only in a search-result excerpt, not the full source.
- **[inferred]**: my conclusion or a derived number, not stated by a source.
- **[memory]**: from memory, not checked.

## Sources read

- AlphaZero paper, Silver et al., arXiv 1712.01815 (chess, shogi, Go):
  https://arxiv.org/pdf/1712.01815
- AlphaGo Zero paper, Nature 550, 2017 (copy at
  https://ai6034.mit.edu/wiki/images/Nature24270_AlphaGoZero.pdf)
- OpenSpiel AlphaZero docs:
  https://github.com/google-deepmind/open_spiel/blob/master/docs/alpha_zero.md
- `suragnair/alpha-zero-general` README and `Game.py`:
  https://github.com/suragnair/alpha-zero-general
- `google-deepmind/mctx` README (first 5,000 characters only):
  https://github.com/google-deepmind/mctx
- AlphaZero.jl Connect Four tutorial and full training config:
  https://github.com/jonathan-laurent/AlphaZero.jl/blob/master/docs/src/tutorial/connect_four.md
- OpenSpiel `alpha_zero.py` example (flags and defaults, set for tic-tac-toe):
  https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/examples/alpha_zero.py
- Weiner et al., "Hyperparameter Choice as Search Bias in AlphaZero" (2021):
  https://cs.hmc.edu/~montanez/pdfs/weiner-2021-HCASB.pdf. Read from the PDF
  text extraction. I did not see the figures.

Not read in full: Table S3 of the AlphaZero paper (games, positions and thinking
time per game), Extended Data Table 3 of AlphaGo Zero (learning rate schedule),
and the rest of the AlphaGo Zero Methods and Extended Data.

## Which games does it work for?

- **[verified]** The AlphaGo Zero paper says its approach is "most directly
  applicable to zero sum games of perfect information" and follows the formalism
  of "alternating Markov games".
- **[verified]** The paper lists the domain knowledge a new game must supply:
  perfect game rules used inside MCTS (to simulate positions and score terminal
  states), the set of legal moves in each position, an input encoding matched to
  the network, and, optionally, symmetries.
- **[verified]** OpenSpiel's description: "an algorithm for training an agent to
  play perfect information games from pure self-play". Its model "can play any
  2-player game".
- **[snippet]** AlphaZero.jl says it supports "two-players, zero-sum games with
  finite action spaces and perfect information". `kevaday/alphazero-general`
  advertises N-player support, which is a modification beyond the core
  algorithm.
- **[inferred]** The hard requirements are two players, zero-sum, alternating
  turns, perfect information, known rules and a finite action space. Determinism
  is not stated as a requirement in the sources I read.
- **[inferred]** Chess, checkers, Connect 4, Othello and Go all satisfy these
  requirements.
- **[memory]** Stochastic games and learned-model variants are covered by
  Stochastic MuZero and MuZero. Not checked.

## The algorithm

### Network

- **[verified]** One network `f(s) = (p, v)` gives move probabilities `p` and a
  scalar value `v`. AlphaGo Zero's value is the probability of winning.
  AlphaZero's value is the expected outcome, `v ≈ E[z | s]`, so draws are
  handled.
- **[verified]** AlphaGo Zero's network is a residual tower of 19 or 39 residual
  blocks after one convolutional block, which the paper calls 20 or 40 blocks.
  Every convolution has 256 filters with 3×3 kernels, followed by batch norm and
  ReLU. Each residual block has two convolutions and a skip connection.
- **[verified]** Policy head: 1×1 convolution with 2 filters, batch norm, ReLU,
  then a fully connected layer to the action logits.
- **[verified]** Value head: 1×1 convolution with 1 filter, batch norm, ReLU, a
  fully connected layer to 256 units, ReLU, a fully connected layer to a scalar,
  then `tanh`.
- **[verified]** The paper compared a combined network against separate policy
  and value networks, and a residual network against a plain convolutional one.
  Residual was better by over 600 Elo, and combining policy and value was better
  by about another 600 Elo.
- **[verified]** OpenSpiel offers three architectures: `resnet` (the paper's
  design, at width 256 and depth 20), `conv2d` and `mlp`. Width is the number of
  filters, depth is the number of blocks, and the model is parameterized by the
  observation size and number of actions.

### Inputs and actions

- **[verified]** The board is shown from the current player's perspective, so
  the network never sees "which colour I am".
- **[verified]** Go input: 19×19×17. It has 8 steps of history for each player's
  stones, plus 1 colour plane.
- **[verified]** Chess input: 119 planes. For each of T = 8 history steps there
  are 6 piece planes per player and a repetition count. There are also colour,
  total move count, castling rights (2 per player) and no-progress count planes.
  Counts are single real-valued planes.
- **[verified]** Chess action space: 73 planes of 8×8. These are 56 queen-move
  planes, 8 knight-move planes and 9 underpromotion planes. **[inferred]** 73 ×
  64 = 4,672 actions, which matches the earlier session note.
- **[verified]** The paper also tried a flat move distribution for chess. The
  final result was almost identical, and training was slightly slower.
- **[verified]** Illegal moves are masked by setting their probabilities to zero
  and renormalizing.

### MCTS

- **[verified]** Each edge stores the visit count `N`, total value `W`, mean
  value `Q` and prior `P`.
- **[verified]** Selection takes `argmax(Q + U)`, where
  `U = c_puct · P(s,a) · sqrt(Σ_b N(s,b)) / (1 + N(s,a))`. Leaves are expanded
  and evaluated once by the network, and the value is backed up along the path.
  No rollouts are used.
- **[verified]** The final move comes from root visit counts, with
  `π(a) ∝ N(s,a)^(1/τ)`.
- **[verified]** The search tree is reused: the child for the played move
  becomes the new root.
- **[verified]** `c_puct` was tuned with Gaussian process optimization. **I did
  not find its numeric value in the sections I read.**
- **[verified]** AlphaGo Zero evaluated leaves with a random rotation or
  reflection of the position. AlphaZero does not, because chess and shogi have
  no such symmetry.

### Self-play

- **[verified]** AlphaGo Zero: 1,600 simulations per move. For the first 30
  moves, τ = 1, which samples moves proportionally to visit counts. After that τ
  → 0, which picks the most-visited move.
- **[verified]** AlphaZero: 800 simulations per move, and moves are selected in
  proportion to root visit counts.
- **[verified]** Root exploration noise is `P = (1 − ε)·p + ε·η` with
  `η ~ Dir(α)` and ε = 0.25 (AlphaGo Zero).
- **[verified]** AlphaGo Zero used α = 0.03. AlphaZero scaled α inversely with
  the typical number of legal moves: 0.3 for chess, 0.15 for shogi and 0.03 for
  Go.
- **[verified]** AlphaGo Zero resigned clearly lost games. The threshold was
  chosen to keep false positives under 5%, and resignation was disabled in 10%
  of games to measure that rate.
- **[verified]** Each training example is `(s_t, π_t, z_t)`, where `z_t` is the
  game outcome from the viewpoint of the player to move at step `t`.

### Training

- **[verified]** Loss: `l = (z − v)² − πᵀ log p + c‖θ‖²`, with MSE and cross
  entropy weighted equally and `c = 10⁻⁴`.
- **[verified]** AlphaGo Zero: SGD with momentum 0.9 and annealed learning rate.
  Mini-batches of 2,048 positions are sampled uniformly from the most recent
  500,000 games.
- **[verified]** AlphaZero: mini-batches of 4,096. The learning rate started at
  0.2 and dropped three times (to 0.02, 0.002 and 0.0002). Training ran 700,000
  steps.
- **[verified]** AlphaZero uses the same hyperparameters for every game. The
  only change is the Dirichlet α.
- **[verified]** AlphaGo Zero augments data with the 8 symmetries of the board.
  AlphaZero does not augment, because chess and shogi rules are asymmetric.

### Evaluation and gating

- **[verified]** AlphaGo Zero gated: a new checkpoint played 400 games at 1,600
  simulations with τ → 0 against the current best, and had to win by more than
  55% to generate self-play data.
- **[verified]** AlphaZero dropped gating. It "simply maintains a single neural
  network that is updated continually".
- **[verified]** OpenSpiel runs evaluators that play checkpoints against a
  standard MCTS opponent with a solver. The opponent's strength scales with its
  simulation count.

## Scale in the papers

- **[verified]** AlphaGo Zero: 4.9 million self-play games over about 3 days (20
  blocks). The 40-block run took about 40 days and 29 million games.
- **[verified]** AlphaZero: 700,000 steps with 5,000 first-generation TPUs
  generating self-play and 64 second-generation TPUs training.
- **[verified]** `alpha-zero-general` reports 6×6 Othello training of about 80
  iterations, 100 episodes per iteration and 25 simulations per move, taking
  about 3 days on a K80.
- **[inferred]** These budgets are far larger than ours (8×L4). Connect 4 and
  checkers should be feasible. Chess at paper scale is not, so we'll need small
  networks and fewer simulations.

## How existing code lays things out

### `suragnair/alpha-zero-general`

- **[verified]** Top-level `Game.py`, `NeuralNet.py`, `MCTS.py`, `Coach.py`
  (training loop), `Arena.py` (pitting players) and `main.py`. Each game has its
  own directory, such as `connect4/`, `othello/` and `tictactoe/`, with
  `*Game.py`, `*Logic.py`, `*Players.py` and a per-framework network.
- **[verified]** The `Game` interface, for two-player, adversarial, turn-based
  games, is: `getInitBoard`, `getBoardSize`, `getActionSize`,
  `getNextState(board, player, action)`, `getValidMoves(board, player)` (a
  binary vector over all actions), `getGameEnded(board, player)` (0 if ongoing,
  1 or -1 for a win or loss, and a small non-zero value for a draw),
  `getCanonicalForm(board, player)`, `getSymmetries(board, pi)` and
  `stringRepresentation(board)` (used to hash positions in MCTS).
- **[verified]** Its own README lists asynchronous self-play, training and
  evaluation, and asynchronous MCTS as missing contributions.

### OpenSpiel

- **[verified]** Components: actors (self-play with MCTS), a learner (FIFO
  replay buffer, update steps, checkpoints), and evaluators (play against
  standard MCTS). The Python version uses one process per actor and does
  inference and training on the CPU. The C++ version uses threads, a shared
  cache and batched inference, and can use GPUs.
- **[verified]** It writes `config.json` and `learner.jsonl` per experiment and
  a checkpoint after every update step, which makes runs reproducible and
  analyzable.
- **[verified]** OpenSpiel's docs say it is "not designed to scale to superhuman
  performance in Go or Chess", and it is not the code behind the papers.

### `mctx`

- **[verified]** A JAX library with batched, JIT-compiled search, covering
  AlphaZero, MuZero and Gumbel MuZero. **[memory]** It does not provide a
  training loop. Not checked.

## Search hyperparameters for Connect 4

The papers give no `c_puct` and no Connect 4 Dirichlet α, so these come from
other implementations.

- **[verified]** AlphaZero.jl's `connect-four` experiment uses `cpuct=2.0`,
  Dirichlet α = 1.0, ε = 0.25, 600 simulations per move, and temperature 1.0 for
  the first 20 moves, then 0.3. It also uses a `prior_temperature` of 1.0, which
  is a LeelaZero addition and not part of AlphaZero.
- **[verified]** The AlphaZero.jl author says most of its hyperparameters "are
  the result of a single guess". The MCTS parameters were grid-searched against
  a minmax baseline, and `prior_temperature` gave a significant improvement. It
  also says the agent "can certainly be improved significantly".
- **[verified]** OpenSpiel's example defaults are `uct_c` 1.41, `policy_alpha`
  1.0, `policy_epsilon` 0.25 and 40 simulations. They are set for tic-tac-toe,
  so they are not Connect 4 values. **[inferred]** `uct_c` there looks like the
  classic UCT constant, and OpenSpiel's MCTS may use it differently from PUCT. I
  did not check.
- **[verified]** Weiner et al. swept α over {0.01, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0,
  1.2, 10, 100} on Connect 4, with 40 simulations per move, ten networks per α
  and 200 training steps. Their text calls α = 1.0 a success and reports α = 0.7
  beating α = 100 in longer runs (45% wins, 12% losses, 43% draws). A
  near-uniform α = 100 did clearly worse. The best α was in a small window. I
  did not see the exact peak in Figure 5.
- **[verified]** The same paper says its results need more tests to be
  statistically significant.
- **[inferred]** α probably should shrink as the number of legal moves grows.
  The papers use 0.3 for chess (about 35 moves) and 0.03 for Go (about 250).
  Connect 4 has at most 7 moves, so a value near 1 fits.
- **[inferred]** Starting values for us: `c_puct` = 2.0 and α = 1.0, ε = 0.25.
  They are borrowed starting points, not tuned for this code. Tune them in
  Stage 7.
- Read in part: the Oracle "Lessons from AlphaZero" series. Part 2 is in the
  next section. Part 3, on parameter tweaking, is not read.

## Self-play choices for Connect 4

- **[inferred]** The training target `π` is always the τ = 1 visit policy, even
  for moves picked greedily. The papers' formula is `π ∝ N^(1/τ)`, and I did not
  read what AlphaGo Zero stores once τ → 0. A one-hot target would discard what
  the search learned.
- **[inferred]** `sampled_moves` is the number of opening moves sampled with τ
  = 1. Later moves are the most visited. It was called `temperature_moves`
  before. `sampled_moves` = 10 is a placeholder. AlphaGo Zero uses 30 moves and
  AlphaZero.jl uses 20, and no source gives a value for Connect 4, whose games
  last at most 42 moves. Tune it in Stage 7.

## Training choices for Connect 4

Defaults in `Config` (Stage 5). None are tuned. Tune them in Stage 7.

- **[inferred]** The optimizer is SGD with momentum 0.9, as in the papers. The
  weight decay is the optimizer's `weight_decay` set to `c = 10⁻⁴`. The paper's
  term `c‖θ‖²` has gradient `2cθ`, and the optimizer's has `cθ`, so ours is
  about half as strong.
- **[inferred]** The learning rate is constant at 0.02. AlphaZero started at 0.2
  with batches of 4,096 and dropped it three times. For a small network and
  batches of 128, 0.02 is a guess. There is no schedule yet.
- **[inferred]** `games_per_iteration` = 20, `simulations_per_move` = 50,
  `steps_per_iteration` = 50, `batch_size` = 128 and `buffer_size` = 20,000
  examples are placeholders sized for a quick CPU run. No source gives them for
  Connect 4.
- **[inferred]** `augment` is on for Connect 4, because AlphaGo Zero augments
  with board symmetries and Connect 4 has a left-right mirror.
- **[inferred]** The buffer counts examples, not games. The papers count games,
  and one game gives up to 42 examples, or 84 with the mirror.

## Self-play speed on the 2 L4 VM

Measured on 2026-12-07 on a `g2-standard-24` (12 physical cores, 24 vCPUs, 1 MiB
of L2 per core, 38.5 MiB of shared L3), with the default Connect 4 config (4
blocks, 64 filters, 50 simulations per move). One run per number, so expect
noise.

- **[measured]** One iteration (20 games and 50 training steps) in one process:
  self-play took 43 s on the CPU with 12 threads, 54 s with 1 thread and 58 s on
  CUDA. Training took 1.4 s on the CPU and 0.7 s on CUDA. Self-play is more than
  95% of an iteration.
- **[inferred]** CUDA is slower for self-play because each network call scores
  one position, so the launch cost is larger than the compute. I did not profile
  it.
- **[measured]** Worker processes with one thread each and one shared-memory
  copy of the weights played 48 games at 0.41 games/s with 1 worker, 2.24 with
  6, 4.11 with 12, 4.40 with 20 and 4.53 with 24. That is about 8.7 times the
  0.47 games/s of the single-process loop at 12 workers. Past the 12 physical
  cores, hyperthreads added about 10%. At high worker counts the finish time of
  48 games is set by the longest game, so those numbers are probably a little
  low.
- **[measured]** Copying new weights from a CUDA model into the shared tensors
  took about 1.7 ms.
- **[measured]** The model has 309,274 parameters, 1.24 MB in float32. That is
  slightly more than one core's L2. **[inferred]** Most reads of the weights
  come from L3. I did not measure cache misses, so I do not know whether one
  shared copy is faster than one copy per process.

## What limits Connect 4 strength

- **[verified]** Oracle, "Lessons from AlphaZero: Connect Four" (2018): with a
  solver they labelled positions from imperfect games. AlphaZero-trained
  networks with MCTS at 800 simulations found a correct move in 96.95% of
  positions when only the fastest win counted, and 99.76% when any winning move
  counted. Supervised training on the same labels reached 97.29% and 99.79%.
  These are move accuracies, not win rates. They compared against supervised
  training to tell whether the network or the self-play is the limit.
- **[verified]** Neumann and Gros (arXiv 2210.00849), abstract: player strength
  scales as a power law in network parameters when compute is not the limit.
  Larger models are more sample efficient. Published game models are smaller
  than the optimum for their compute. I read only the abstract.
- **[snippet]** KataGo's "playout cap randomization" does a full search on a
  small share of moves and a cheaper one on the rest. I did not read the paper.
- **[snippet]** The AlphaZero pseudocode (supplementary, as a public gist) has
  the schedule `{0: 2e-1, 100e3: 2e-2, 300e3: 2e-3, 500e3: 2e-4}` for chess and
  shogi, and Go starts at 2e-2. With 700,000 training steps, the drops come at
  about 14%, 43% and 71% of the run. I read only a search snippet of it, and a
  Medium summary agrees. The paper itself says only that the rate dropped three
  times (verified above).
- **[snippet]** Cosine annealing comes from SGDR (Loshchilov and Hutter, arXiv
  1608.03983). PyTorch has `CosineAnnealingLR` (no restarts),
  `CosineAnnealingWarmRestarts`, `MultiStepLR` and `OneCycleLR` (documentation
  pages found by search, not read in full). SGDR (2016) predates AlphaZero
  (2017), so cosine decay was available to DeepMind and they used step drops.
- **[verified]** Oracle, "Lessons from AlphaZero (part 6)" (2018), Connect Four:
  they tried cosine with restarts and other cyclical schedules, and found the
  1cycle schedule (Smith, arXiv 1803.09820) the best of those they tried, with a
  base rate of 0.02. They applied it over batches within one epoch. After that
  they lowered the base rate over the run less often than before. They give no
  numbers for the schedule alone.
- **[verified]** The same post: their combined tweaks cut training from about
  150 generations to about 40, and from 77 to 21 GPU hours. They say there was
  no single cause. The tweaks were 1cycle, `c_puct` of 3 to 4 (we use 2.0),
  Dirichlet alpha of 1 (same as ours), 32 filters in the policy and value heads
  instead of the paper's 2 and 1, 2 training epochs per generation, and a window
  of data that starts small and grows to 20 generations. They say older data
  seemed to hold learning back. They also tried removing duplicate positions,
  which are 30 to 50% of the window in Connect Four, and give no result.
- **[snippet]** The KataGo author says in an issue reply that a constant
  learning rate for a very long time already works very well. I read only the
  snippet, and I do not know the context.
- **[not found]** I found no source on Adam versus SGD for AlphaZero. The search
  only returned general blog posts, which say Adam is forgiving of the initial
  rate and SGD with momentum can generalize better with a schedule. I did not
  evaluate those claims, so we keep SGD, as in the papers.
- **[measured]** Move accuracy against the BitBully solver (MarkusThill, AGPL,
  C++ with Python bindings, version 0.1.1, built with Nix for the default
  shell). 2,000 random positions, 8 to 30 moves in, skipping positions where the
  player to move wins at once. "Strong" counts only the best-scoring move
  (fastest win or slowest loss). "Weak" counts any move that keeps the
  game-theoretic result. One position set, so about 1 point of noise. Baseline
  run (600 games, 50 simulations, 50 steps):

  | Checkpoint                  | Network alone, weak | 200 sims, weak | 200 sims, strong |
  | --------------------------- | ------------------- | -------------- | ---------------- |
  | 1                           | 67.8%               | 89.1%          | 72.0%            |
  | 10                          | 78.1%               | 92.1%          | 72.5%            |
  | 50                          | 79.1%               | 90.9%          | 68.8%            |
  | 100                         | 86.0%               | 94.0%          | 75.9%            |
  | 200                         | 86.8%               | 94.3%          | 77.3%            |
  | 300                         | 88.6%               | 94.0%          | 77.0%            |
  | 400 (resumed with 200 sims) | 90.2%               | 94.8%          | 77.2%            |

  Against Oracle's weak results (network 98.83%, MCTS at 800 simulations
  99.76%), we are about 8 points lower for the network alone and 5 lower with
  search. The test positions differ (theirs came from imperfect games), so this
  is a rough comparison. The network alone was still improving at iteration 400.
  Search accuracy flattened after iteration 100. I did not test 800 simulations.

- **[measured]** Our 400 iteration run did about 20,000 training steps at
  batch 128. AlphaZero ran 700,000 steps at batch 4,096 (see Training above).
- **[inferred]** Our likely limits: too few training steps, a small network (4
  blocks, 64 filters, about 309,000 parameters, and heads with 2 and 1 filters
  as in the paper), a `c_puct` that may be low, and a constant learning rate.
  None are tested. The learning rate is the weakest guess: policy loss flattened
  near 1.0 while value loss kept falling, which has other explanations, and the
  KataGo author reports that a constant rate works well.

## Connect 4 results

Measured in December 2026 on the 2 L4 VM and the Mac. One run per setting, with
one seed. Accuracy is against the BitBully solver on the same 1,000 random
positions (8 to 30 moves in, no immediate wins), with noise of about 1 point.
"Weak" counts every move that keeps the game result, and "strong" counts only
the best moves. All runs use the baseline unless the second column says
otherwise: 4 blocks, 64 filters, heads of 2 and 1 filters, 600 games, 50
simulations per move, 50 steps per iteration, `c_puct` 2.0, 300 iterations.

| Run (checkpoint) | Changed from the baseline                            | Network, weak | 50 sims, weak | 200 sims, weak | 200 sims, strong |
| ---------------- | ---------------------------------------------------- | ------------- | ------------- | -------------- | ---------------- |
| Baseline (300)   | none                                                 | 88.8%         | 93.4%         | 94.2%          | 77.1%            |
| `c_puct` (294)   | `c_puct` 3.5                                         | 89.1%         | 93.5%         | 94.2%          | 76.6%            |
| Steps (300)      | 500 steps per iteration                              | 89.6%         | 93.6%         | 94.0%          | 78.0%            |
| Resumed (400)    | 100 more iterations at 200 simulations and 300 games | 89.8%         | 93.9%         | 94.9%          | 77.5%            |
| Big (300)        | 8 blocks, 128 filters, heads of 32                   | 90.6%         | 94.9%         | 95.2%          | 77.5%            |

The big run at iterations 100 and 200 had 85.9% and 88.4% for the network alone,
against 86.4% for the baseline at 100. The resumed run with 800 simulations at
play time reached 95.8% weak and 79.6% strong.

Games against plain MCTS, with the model at 200 simulations (wins, draws,
losses). They were too noisy to rank runs, so the solver is the better measure.

| Run            | Against 500 simulations (100 games) | Against 2000 simulations (60 games) |
| -------------- | ----------------------------------- | ----------------------------------- |
| Baseline (300) | 88-0-12                             | 39-5-16                             |
| Resumed (400)  | 84-1-15                             | 48-1-11                             |
| Steps (300)    | 84-5-11                             | not run                             |
| `c_puct` (294) | 76-5-19                             | not run                             |

**What we learned**

- **[measured]** Self-play speed mattered most. One process on the CPU played
  0.47 games/s, 22 CPU worker processes played about 6, and 12 GPU workers that
  batch their games played about 43 in the training loop. That is about 90 times
  the single process. Skipping the `eval` and `train` mode switch on every call
  gave 20% on its own.
- **[measured]** Strength plateaus. Every variant sits at 94 to 95% weak
  accuracy with search and 89 to 91% for the network alone. The best change, a
  bigger network with bigger heads, added about 1 to 2 points, and it was still
  improving at iteration 300.
- **[measured]** More search at play time helps a little: 93.9%, 94.9% and 95.8%
  weak at 50, 200 and 800 simulations. So the network is the limit, not the
  search.
- **[measured]** More training steps, a larger `c_puct` and more simulations
  during training gave no clear gain on weak accuracy. 500 steps did improve the
  network alone on strong accuracy (70.4% against 66.1%).
- **[measured]** Games against plain MCTS cannot rank runs of this size. The
  solver can.
- **[measured]** The gap to Oracle's results (98.8% for the network alone and
  99.8% with 800 simulations, weak) is unexplained. Their test positions came
  from imperfect games, so the comparison is rough.
- **Not tried:** a learning rate schedule, a growing data window, favouring
  quicker wins, and the big heads on the small network. That last run was
  started on the VM but not scored, and its checkpoints are on a stopped VM's
  disk.

## Open questions

- Why Connect 4 strength plateaus at about 95% weak accuracy, against 99.8% for
  Oracle. Our test positions differ from theirs, so the gap may be partly the
  test.
- Ideas we did not try: a learning rate schedule (1cycle, step drops or cosine),
  a data window that starts small and grows, scaling the terminal value by game
  length to favour quicker wins, other buffer sizes, and the big heads on the
  small network. A run with the big heads on 4 blocks and 64 filters was started
  but never scored.
