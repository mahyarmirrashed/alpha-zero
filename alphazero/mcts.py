import math
from collections.abc import Callable, Generator
from typing import final

import numpy as np
import numpy.typing as npt
import torch
from torch.nn import functional as F

from alphazero.games.base import State
from alphazero.model import Model

# The action probabilities and the value of one state.
Evaluation = tuple[npt.NDArray[np.float32], float]
Evaluator = Callable[[State], Evaluation]
BatchedEvaluator = Callable[[list[State]], list[Evaluation]]
# Yields each state to evaluate and receives its evaluation.
type Steps[T] = Generator[State, Evaluation, T]


@final
class _Node:
    """Statistics are per action, from the viewpoint of the player to move."""

    def __init__(
        self,
        state: State,
        priors: npt.NDArray[np.float64],
        legal_action_mask: npt.NDArray[np.bool_],
    ):
        self.state = state
        self.priors = priors
        self.legal_action_mask = legal_action_mask
        self.visit_counts: npt.NDArray[np.float64] = np.zeros(len(priors))
        self.total_values: npt.NDArray[np.float64] = np.zeros(len(priors))


def model_evaluator(model: Model) -> Evaluator:
    evaluate_batch = model_evaluator_batched(model)

    def evaluate(state: State) -> Evaluation:
        return evaluate_batch([state])[0]

    return evaluate


def model_evaluator_batched(model: Model) -> BatchedEvaluator:
    def evaluate(states: list[State]) -> list[Evaluation]:
        device = next(model.parameters()).device
        observations = torch.tensor(  # pyright: ignore[reportPrivateImportUsage]
            np.stack([state.observation() for state in states]), device=device
        )

        was_training = model.training

        if was_training:
            _ = model.eval()
        with torch.no_grad():
            logits: torch.Tensor
            values: torch.Tensor
            logits, values = model(observations)  # pyright: ignore[reportAny]
        if was_training:
            _ = model.train()

        policies = F.softmax(logits, dim=1)
        probabilities: npt.NDArray[np.float32] = policies.cpu().numpy()
        expected_outcomes: npt.NDArray[np.float32] = values.cpu().numpy()

        evaluations: list[Evaluation] = []
        for row in range(len(states)):
            evaluations.append((probabilities[row], expected_outcomes.item(row)))

        return evaluations

    return evaluate


def run_steps[T](steps: Steps[T], evaluator: Evaluator) -> T:
    def evaluate_batch(states: list[State]) -> list[Evaluation]:
        return [evaluator(state) for state in states]

    return run_steps_batched([steps], evaluate_batch)[0]


def run_steps_batched[T](
    all_steps: list[Steps[T]], evaluator: BatchedEvaluator
) -> list[T]:
    """Advances all the steps together, with one evaluator call per round."""
    results: dict[int, T] = {}
    pending: dict[int, State] = {}

    for index, steps in enumerate(all_steps):
        try:
            pending[index] = next(steps)
        except StopIteration as stop:
            results[index] = stop.value  # pyright: ignore[reportAny]

    while pending:
        indices = list(pending)
        evaluations = evaluator([pending[index] for index in indices])

        for index, evaluation in zip(indices, evaluations):
            try:
                pending[index] = all_steps[index].send(evaluation)
            except StopIteration as stop:
                results[index] = stop.value  # pyright: ignore[reportAny]
                del pending[index]

    return [results[index] for index in range(len(all_steps))]


def search(
    root_state: State,
    evaluator: Evaluator,
    simulations: int,
    *,
    c_puct: float = 2.0,
    noise_epsilon: float = 0.25,
    noise_alpha: float = 1.0,
    rng: np.random.Generator | None = None,
) -> npt.NDArray[np.float64]:
    """Returns the root visit count of each action."""
    steps = search_steps(
        root_state,
        simulations,
        c_puct=c_puct,
        noise_epsilon=noise_epsilon,
        noise_alpha=noise_alpha,
        rng=rng,
    )
    return run_steps(steps, evaluator)


def search_steps(
    root_state: State,
    simulations: int,
    *,
    c_puct: float = 2.0,
    noise_epsilon: float = 0.25,
    noise_alpha: float = 1.0,
    rng: np.random.Generator | None = None,
) -> Steps[npt.NDArray[np.float64]]:
    if root_state.is_terminal():
        raise ValueError("root state is terminal")
    rng = rng or np.random.default_rng()

    root, _ = yield from _expand(root_state)
    legal_actions = np.flatnonzero(root.legal_action_mask)
    if noise_epsilon > 0:
        noise = rng.dirichlet([noise_alpha] * len(legal_actions))
        root.priors[legal_actions] *= 1 - noise_epsilon
        root.priors[legal_actions] += noise_epsilon * noise
    nodes = {root_state.key(): root}

    for _ in range(simulations):
        node = root
        path: list[tuple[_Node, int]] = []

        while True:
            action = _select_action(node, c_puct)
            path.append((node, action))

            state = node.state.play(action)
            if state.is_terminal():
                value = state.outcome()
                break

            child = nodes.get(state.key())
            if child is None:
                child, value = yield from _expand(state)
                nodes[state.key()] = child
                break

            node = child

        for parent, action in reversed(path):
            value = -value  # the other player moved at the child
            parent.visit_counts[action] += 1
            parent.total_values[action] += value

    return root.visit_counts


def visit_policy(
    visit_counts: npt.NDArray[np.float64], temperature: float
) -> npt.NDArray[np.float64]:
    """Temperature 0 puts all probability on the most visited action."""
    if temperature == 0:
        policy = np.zeros_like(visit_counts)
        policy[np.argmax(visit_counts)] = 1
        return policy
    # Dividing by the maximum first keeps small temperatures from overflowing.
    relative_counts: npt.NDArray[np.float64] = visit_counts / np.max(visit_counts)
    weights: npt.NDArray[np.float64] = relative_counts ** (1 / temperature)
    return weights / float(np.sum(weights))


def _expand(state: State) -> Steps[tuple[_Node, float]]:
    probabilities, value = yield state
    legal_action_mask = state.legal_action_mask()

    priors = probabilities.astype(np.float64)
    priors[~legal_action_mask] = 0.0
    total = float(np.sum(priors))

    if total > 0:
        priors /= total
    else:
        legal_count = float(np.sum(legal_action_mask))
        priors = legal_action_mask.astype(np.float64) / legal_count

    return _Node(state, priors, legal_action_mask), value


def _select_action(node: _Node, c_puct: float) -> int:
    counts = node.visit_counts
    visited = counts > 0

    mean_values = np.zeros_like(counts)
    _ = np.divide(node.total_values, counts, out=mean_values, where=visited)

    total_visits = float(np.sum(counts))
    exploration_scale = c_puct * math.sqrt(max(total_visits, 1))
    exploration = exploration_scale * node.priors / (1 + counts)

    scores = mean_values + exploration
    scores[~node.legal_action_mask] = -np.inf
    return int(np.argmax(scores))
