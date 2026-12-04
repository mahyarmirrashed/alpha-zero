# Games

This package holds the game rules. The rest of the project depends only on the
`Game` and `State` interface, never on a specific game.

This document covers the interface and how it is called.

## Words used here

- **State**: a position in a game. It never changes: `play` returns a new one.
- **Key**: a fingerprint of a position.
- **Action**: a move, as an integer. Each game defines what the numbers mean.
- **Mask**: one True or False per action. True means the action is legal.
- **Terminal**: the game is over.
- **Outcome**: the result of a terminal state for the player to move: 1 win, 0
  draw, -1 loss.
- **Observation**: the position as numbers, for the network. It is always seen
  from the player to move.
- **Policy**: a probability for each action.
- **Value**: the network's guess of the outcome for the player to move.
- **Symmetry**: an equivalent view of a position, such as a mirror image.

## The interface

| Method                      | What it gives                            | Used by               |
| --------------------------- | ---------------------------------------- | --------------------- |
| `Game.initial_state()`      | the starting position                    | self-play, evaluation |
| `Game.num_actions`          | the number of actions                    | the model             |
| `Game.observation_shape`    | the shape of an observation              | the model             |
| `State.is_terminal()`       | whether the game is over                 | the search, self-play |
| `State.key()`               | a fingerprint of the position            | the search            |
| `State.legal_action_mask()` | which actions are legal                  | the search, players   |
| `State.observation()`       | the position as numbers                  | the model             |
| `State.outcome()`           | the result of a terminal state           | the search, self-play |
| `State.play(action)`        | the next state, the other player to move | the search, self-play |
| `State.render()`            | the position as text                     | the `play` command    |
| `State.symmetries(policy)`  | equivalent (observation, policy) pairs   | training data         |

## Flow: playing one game

```
state = game.initial_state()          # the starting position
while not state.is_terminal():
    mask = state.legal_action_mask()  # which actions are legal
    action = ...                      # pick any action where mask is True
    state = state.play(action)        # a new state, the other player to move
state.outcome()                       # 1, 0 or -1, for the player to move
```

`play(action)` refuses an illegal action. Otherwise it applies the action and
returns the next state, with the other player to move.

## Flow: choosing a move with the network

For each position the search reaches:

```
if state.is_terminal():
    state.outcome()                    # the exact result, no network needed
else:
    state.observation()                # network input: gives policy and value
    state.legal_action_mask()          # zero out the policy of illegal actions
    state.play(action)                 # the position after each action
    state.key()                        # recognise a position already reached
```
