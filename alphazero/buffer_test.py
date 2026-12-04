import numpy as np
import pytest

from alphazero.buffer import Example, ReplayBuffer


def test_length_grows_up_to_capacity():
    buffer = ReplayBuffer(3)
    buffer.add([_make_example(0), _make_example(1)])
    assert len(buffer) == 2

    buffer.add([_make_example(2), _make_example(3)])
    assert len(buffer) == 3


def test_oldest_examples_are_overwritten():
    buffer = ReplayBuffer(3, np.random.default_rng(0))
    buffer.add([_make_example(float(i)) for i in range(5)])

    values = sorted(example.value for example in buffer.sample(3))
    assert values == [2.0, 3.0, 4.0]


def test_sample_returns_the_requested_number_of_examples():
    buffer = ReplayBuffer(10, np.random.default_rng(0))
    buffer.add([_make_example(float(i)) for i in range(6)])

    batch = buffer.sample(4)
    assert len(batch) == 4
    for example in batch:
        assert example.observation.shape == (2, 3, 4)
        assert example.policy.shape == (5,)


def test_sample_has_no_repeats():
    buffer = ReplayBuffer(10, np.random.default_rng(0))
    buffer.add([_make_example(float(i)) for i in range(6)])

    values = sorted(example.value for example in buffer.sample(6))
    assert values == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_sample_is_reproducible_with_a_seed():
    examples = [_make_example(float(i)) for i in range(8)]
    first = ReplayBuffer(10, np.random.default_rng(1))
    second = ReplayBuffer(10, np.random.default_rng(1))
    first.add(examples)
    second.add(examples)

    first_values = [example.value for example in first.sample(4)]
    second_values = [example.value for example in second.sample(4)]
    assert first_values == second_values


def test_sample_larger_than_buffer_raises():
    buffer = ReplayBuffer(10)
    buffer.add([_make_example(0)])
    with pytest.raises(ValueError):
        _ = buffer.sample(2)


def _make_example(value: float) -> Example:
    observation = np.full((2, 3, 4), value, dtype=np.float32)
    policy = np.full(5, 0.2)
    return Example(observation, policy, value)
