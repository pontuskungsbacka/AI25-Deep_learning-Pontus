from dataclasses import replace

import numpy as np
import pytest
import torch

from lunar_lander.agent import DQNAgent
from lunar_lander.checkpoint import Checkpoint, TrainingProgress
from lunar_lander.config import AgentConfig
from lunar_lander.replay_buffer import Batch

SMALL_CONFIG = AgentConfig(
    hidden_size=8, batch_size=4, warmup_steps=4, buffer_capacity=50, learn_every=1, double_dqn=False
)


def make_agent(config: AgentConfig = SMALL_CONFIG) -> DQNAgent:
    return DQNAgent(state_size=3, action_size=2, config=config, seed=0)


def constant_target_network(agent: DQNAgent, q_values: list[float]) -> None:
    """Gör målnätverket till en konstant funktion så att Bellmanmålet blir räknebart."""
    last_layer = agent.target_network[-1]
    with torch.no_grad():
        for parameter in agent.target_network.parameters():
            parameter.zero_()
        last_layer.bias.copy_(torch.tensor(q_values))


def single_transition_batch(reward: float, terminated: bool) -> Batch:
    return Batch(
        states=torch.zeros(1, 3),
        actions=torch.zeros(1, 1, dtype=torch.int64),
        rewards=torch.tensor([[reward]]),
        next_states=torch.zeros(1, 3),
        terminals=torch.tensor([[float(terminated)]]),
    )


def test_target_bootstraps_from_next_state_unless_terminated():
    agent = make_agent()
    constant_target_network(agent, [1.0, 5.0])

    continuing = agent.compute_targets(single_transition_batch(reward=2.0, terminated=False))
    terminal = agent.compute_targets(single_transition_batch(reward=2.0, terminated=True))

    assert continuing.item() == pytest.approx(2.0 + agent.config.gamma * 5.0)
    assert terminal.item() == pytest.approx(2.0)


def test_double_dqn_evaluates_online_choice_with_target_network():
    agent = make_agent(replace(SMALL_CONFIG, double_dqn=True))
    constant_target_network(agent, [1.0, 5.0])
    with torch.no_grad():  # det aktiva nätverket föredrar handling 0
        for parameter in agent.online_network.parameters():
            parameter.zero_()
        agent.online_network[-1].bias.copy_(torch.tensor([9.0, 0.0]))

    target = agent.compute_targets(single_transition_batch(reward=0.0, terminated=False))

    assert target.item() == pytest.approx(agent.config.gamma * 1.0)


def test_learns_only_after_warmup_and_returns_loss():
    agent = make_agent()
    state = np.zeros(3, dtype=np.float32)

    losses = [agent.observe(state, 0, 1.0, state, False) for _ in range(5)]

    assert losses[:3] == [None, None, None]
    assert all(isinstance(loss, float) for loss in losses[3:])


def test_act_without_exploration_is_greedy_and_full_exploration_is_random():
    agent = make_agent()
    state = np.zeros(3, dtype=np.float32)

    greedy = {agent.act(state, epsilon=0.0) for _ in range(20)}
    random_actions = {agent.act(state, epsilon=1.0) for _ in range(50)}

    assert len(greedy) == 1
    assert random_actions == {0, 1}


def test_checkpoint_roundtrip_restores_weights_and_progress(tmp_path):
    agent = make_agent()
    state = np.ones(3, dtype=np.float32)
    for _ in range(6):
        agent.observe(state, 1, 1.0, state, False)
    progress = TrainingProgress(episodes_done=7, epsilon=0.3)
    path = tmp_path / "last.pt"

    Checkpoint.from_agent(agent, progress, include_replay_buffer=True).save(path)
    checkpoint = Checkpoint.load(path)
    restored = checkpoint.restore_agent()

    assert checkpoint.progress == progress
    assert len(restored.replay_buffer) == len(agent.replay_buffer)
    assert restored.total_steps == agent.total_steps
    assert torch.equal(
        restored.online_network(torch.ones(1, 3)), agent.online_network(torch.ones(1, 3))
    )


def test_observe_stores_terminated_flag_not_truncation():
    agent = make_agent()
    state = np.zeros(3, dtype=np.float32)

    agent.observe(state, 1, 1.0, state, terminated=True)
    agent.observe(state, 0, 1.0, state, terminated=False)

    stored = agent.replay_buffer.state_dict()
    assert stored["terminals"].flatten().tolist() == [1.0, 0.0]
    assert stored["actions"].flatten().tolist() == [1, 0]


def test_soft_update_moves_target_by_tau_towards_online():
    agent = make_agent(replace(SMALL_CONFIG, tau=0.25))
    with torch.no_grad():
        for parameter in agent.online_network.parameters():
            parameter.fill_(1.0)
        for parameter in agent.target_network.parameters():
            parameter.fill_(0.0)

    agent._soft_update_target()

    for parameter in agent.target_network.parameters():
        assert torch.allclose(parameter, torch.full_like(parameter, 0.25))


def test_resumed_agent_restores_optimizer_and_keeps_learning(tmp_path):
    agent = make_agent()
    state = np.ones(3, dtype=np.float32)
    for _ in range(8):
        agent.observe(state, 1, 1.0, state, False)
    path = tmp_path / "last.pt"
    Checkpoint.from_agent(agent, TrainingProgress(), include_replay_buffer=True).save(path)

    restored = Checkpoint.load(path).restore_agent()

    assert (
        restored.optimizer.state_dict()["state"].keys()
        == agent.optimizer.state_dict()["state"].keys()
    )
    assert isinstance(restored.observe(state, 1, 1.0, state, False), float)


def test_measure_loss_is_the_huber_loss_and_changes_nothing():
    agent = make_agent()
    constant_target_network(agent, [1.0, 5.0])
    with torch.no_grad():
        for parameter in agent.online_network.parameters():
            parameter.zero_()  # det aktiva nätverket förutspår 0 för allt
    batch = single_transition_batch(reward=2.0, terminated=True)  # målet är 2, felet 2
    before = [p.clone() for p in agent.online_network.parameters()]

    loss = agent.measure_loss(batch)

    assert loss == pytest.approx(1.5)  # Huber: |fel| − 0,5 för fel över 1
    after = list(agent.online_network.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
    assert agent.measure_loss(batch) == loss  # inget lärdes mellan anropen
