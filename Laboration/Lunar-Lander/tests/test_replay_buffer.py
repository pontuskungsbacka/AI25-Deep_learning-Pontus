import numpy as np
import pytest

from lunar_lander.replay_buffer import ReplayBuffer


def add_transition(buffer: ReplayBuffer, value: float, terminated: bool = False) -> None:
    state = np.full(2, value, dtype=np.float32)
    buffer.add(state, 1, value, state + 1, terminated)


def test_overwrites_oldest_when_full():
    buffer = ReplayBuffer(capacity=3, state_size=2, rng=np.random.default_rng(0))
    for value in range(5):
        add_transition(buffer, float(value))

    assert len(buffer) == 3
    assert sorted(buffer.sample(3).rewards.flatten().tolist()) == [2.0, 3.0, 4.0]


def test_sample_rejects_too_large_batch():
    buffer = ReplayBuffer(capacity=10, state_size=2, rng=np.random.default_rng(0))
    add_transition(buffer, 0.0)

    with pytest.raises(ValueError):
        buffer.sample(2)


def test_state_dict_roundtrip_keeps_content_and_write_position():
    original = ReplayBuffer(capacity=4, state_size=2, rng=np.random.default_rng(0))
    for value in range(6):
        add_transition(original, float(value), terminated=value == 5)

    restored = ReplayBuffer(capacity=4, state_size=2, rng=np.random.default_rng(0))
    restored.load_state_dict(original.state_dict())
    add_transition(restored, 99.0)

    assert len(restored) == 4
    rewards = sorted(restored.sample(4).rewards.flatten().tolist())
    assert rewards == [3.0, 4.0, 5.0, 99.0]


def test_everything_and_evenly_spaced_return_stored_transitions_without_using_the_rng():
    buffer = ReplayBuffer(capacity=10, state_size=2, rng=np.random.default_rng(0))
    for value in range(5):
        add_transition(buffer, float(value))
    generator_before = buffer._rng.bit_generator.state

    everything = buffer.everything().rewards.flatten().tolist()
    spaced = buffer.evenly_spaced(3).rewards.flatten().tolist()
    capped = buffer.evenly_spaced(99).rewards.flatten().tolist()

    assert everything == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert spaced == [0.0, 2.0, 4.0]
    assert capped == everything  # fler än lagrade ger alla lagrade
    assert buffer._rng.bit_generator.state == generator_before
