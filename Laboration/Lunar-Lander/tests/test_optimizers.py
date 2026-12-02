import numpy as np
import pytest
import torch

from lunar_lander.agent import DQNAgent
from lunar_lander.checkpoint import Checkpoint, TrainingProgress
from lunar_lander.config import AgentConfig, OptimizerKind
from lunar_lander.optimizers import MOMENTUM, build_optimizer


def one_weight(value: float = 1.0) -> torch.nn.Parameter:
    return torch.nn.Parameter(torch.tensor([value]))


def step_on_square(optimizer: torch.optim.Optimizer, weight: torch.nn.Parameter) -> None:
    """Ett steg på f(w) = w², vars gradient är 2w."""
    optimizer.zero_grad()
    (weight**2).sum().backward()
    optimizer.step()


@pytest.mark.parametrize("kind", list(OptimizerKind))
def test_every_kind_builds_and_lowers_a_simple_loss(kind):
    weight = one_weight(2.0)
    optimizer = build_optimizer(kind, [weight], learning_rate=0.01)
    for _ in range(5):
        step_on_square(optimizer, weight)
    assert abs(weight.item()) < 2.0


def test_the_kinds_are_the_torch_optimizers_they_claim_to_be():
    weight = one_weight()
    sgd = build_optimizer(OptimizerKind.SGD, [weight], 0.1)
    momentum = build_optimizer(OptimizerKind.MOMENTUM, [weight], 0.1)
    nesterov = build_optimizer(OptimizerKind.NESTEROV, [weight], 0.1)
    assert isinstance(sgd, torch.optim.SGD) and sgd.defaults["momentum"] == 0
    assert momentum.defaults["momentum"] == MOMENTUM and not momentum.defaults["nesterov"]
    assert nesterov.defaults["momentum"] == MOMENTUM and nesterov.defaults["nesterov"]
    assert isinstance(build_optimizer(OptimizerKind.ADAM, [weight], 0.1), torch.optim.Adam)
    assert isinstance(build_optimizer(OptimizerKind.ADAGRAD, [weight], 0.1), torch.optim.Adagrad)
    assert isinstance(build_optimizer(OptimizerKind.RMSPROP, [weight], 0.1), torch.optim.RMSprop)


def test_sgd_and_momentum_follow_their_update_rules_by_hand():
    plain, heavy = one_weight(), one_weight()
    plain_optimizer = build_optimizer(OptimizerKind.SGD, [plain], 0.1)
    heavy_optimizer = build_optimizer(OptimizerKind.MOMENTUM, [heavy], 0.1)
    for _ in range(2):
        step_on_square(plain_optimizer, plain)
        step_on_square(heavy_optimizer, heavy)

    # SGD: w ← w − 0,1·2w, två gånger: 1 → 0,8 → 0,64.
    assert plain.item() == pytest.approx(0.64)
    # Momentum: v₁ = 2, w₁ = 0,8. v₂ = 0,9·2 + 1,6 = 3,4, w₂ = 0,8 − 0,34 = 0,46.
    assert heavy.item() == pytest.approx(0.46)


def test_agent_uses_the_configured_optimizer_and_checkpoint_keeps_it(tmp_path):
    config = AgentConfig(
        hidden_size=8,
        batch_size=4,
        warmup_steps=4,
        buffer_capacity=50,
        optimizer="nesterov",
        learning_rate=0.01,
    )
    agent = DQNAgent(state_size=3, action_size=2, config=config, seed=0)
    state = np.ones(3, dtype=np.float32)
    for _ in range(8):
        agent.observe(state, 1, 1.0, state, False)
    path = tmp_path / "last.pt"

    Checkpoint.from_agent(agent, TrainingProgress(), include_replay_buffer=False).save(path)
    restored = Checkpoint.load(path).restore_agent()  # weights_only=True får inte stoppa enum

    assert agent.config.optimizer is OptimizerKind.NESTEROV
    assert restored.config.optimizer is OptimizerKind.NESTEROV
    assert restored.optimizer.defaults["nesterov"]


def test_a_config_from_before_the_optimizer_existed_means_adam():
    old = AgentConfig().to_dict()
    del old["optimizer"]
    assert AgentConfig.from_dict(old).optimizer is OptimizerKind.ADAM


def test_an_unknown_optimizer_is_rejected():
    with pytest.raises(ValueError):
        AgentConfig(optimizer="lion")
