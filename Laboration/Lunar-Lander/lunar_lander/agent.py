"""DQN-agenten: väljer handlingar och lär sig från sparade erfarenheter."""

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import AgentConfig
from .network import build_q_network
from .optimizers import build_optimizer
from .replay_buffer import Batch, ReplayBuffer


class DQNAgent:
    """DQN med målnätverk och valfri Double DQN.

    Agenten håller varken epsilon eller räknar episoder. Träningsloopen äger epsilon och
    skickar in det till `act`, och anropar `observe` för varje steg. Allt körs på CPU:
    nätverket är så litet att en GPU inte skulle gå snabbare.
    """

    def __init__(
        self, state_size: int, action_size: int, config: AgentConfig, seed: int | None = None
    ) -> None:
        self.state_size = state_size
        self.action_size = action_size
        self.config = config
        self._rng = np.random.default_rng(seed)
        if seed is not None:
            torch.manual_seed(seed)  # gör nätverkens startvikter reproducerbara

        self.online_network = self._new_network()
        self.target_network = self._new_network()
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.requires_grad_(False)
        self.optimizer = build_optimizer(
            config.optimizer, self.online_network.parameters(), config.learning_rate
        )
        self.replay_buffer = ReplayBuffer(config.buffer_capacity, state_size, self._rng.spawn(1)[0])
        self.total_steps = 0

    def act(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        """Epsilon-greedy: slumpad handling med sannolikhet epsilon, annars bästa Q-värdet."""
        if self._rng.random() < epsilon:
            return int(self._rng.integers(self.action_size))
        return self.greedy_action(state)

    def greedy_action(self, state: np.ndarray) -> int:
        with torch.inference_mode():
            q_values = self.online_network(torch.as_tensor(state, dtype=torch.float32))
        return int(q_values.argmax())

    def observe(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
    ) -> float | None:
        """Sparar övergången och lär vid behov. Returnerar förlusten om ett lärsteg togs."""
        self.replay_buffer.add(state, action, reward, next_state, terminated)
        self.total_steps += 1
        if not self._should_learn():
            return None
        return self._learn(self.replay_buffer.sample(self.config.batch_size))

    def compute_targets(self, batch: Batch) -> torch.Tensor:
        """Bellmanmål: r + gamma * Q(nästa tillstånd). Efter ett riktigt sluttillstånd
        (`terminals` = 1) finns inget nästa värde, så målet blir bara belöningen."""
        with torch.no_grad():
            if self.config.double_dqn:
                best_actions = self.online_network(batch.next_states).argmax(dim=1, keepdim=True)
                next_values = self.target_network(batch.next_states).gather(1, best_actions)
            else:
                next_values = self.target_network(batch.next_states).max(dim=1, keepdim=True).values
        return batch.rewards + self.config.gamma * next_values * (1.0 - batch.terminals)

    def td_loss(self, batch: Batch) -> torch.Tensor:
        """Huberförlusten mellan nätverkets Q-värden och Bellmanmålen. Samma formel används för
        att lära (träningsförlust) och för att mäta på övergångar agenten inte lärt sig av."""
        targets = self.compute_targets(batch)
        predictions = self.online_network(batch.states).gather(1, batch.actions)
        return F.smooth_l1_loss(predictions, targets)

    def measure_loss(self, batch: Batch) -> float:
        """Förlusten på `batch` utan att lära något och utan att röra slumpgeneratorerna."""
        with torch.no_grad():
            return self.td_loss(batch).item()

    def state_dict(self, include_replay_buffer: bool = False) -> dict[str, Any]:
        """Agentens tillstånd. Erfarenhetsminnet är stort och behövs bara för att fortsätta
        träna, så det tas med först på begäran."""
        state = {
            "online_network": self.online_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "total_steps": self.total_steps,
        }
        if include_replay_buffer:
            state["replay_buffer"] = self.replay_buffer.state_dict()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.online_network.load_state_dict(state["online_network"])
        self.target_network.load_state_dict(state["target_network"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.total_steps = state["total_steps"]
        if "replay_buffer" in state:
            self.replay_buffer.load_state_dict(state["replay_buffer"])

    def _should_learn(self) -> bool:
        return (
            len(self.replay_buffer) >= self.config.warmup_steps
            and self.total_steps % self.config.learn_every == 0
        )

    def _learn(self, batch: Batch) -> float:
        loss = self.td_loss(batch)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), self.config.gradient_clip)
        self.optimizer.step()

        self._soft_update_target()
        return loss.item()

    def _soft_update_target(self) -> None:
        """Flyttar målnätverket en liten bit (tau) mot det aktiva nätverket."""
        with torch.no_grad():
            for target, online in zip(
                self.target_network.parameters(), self.online_network.parameters(), strict=True
            ):
                target.lerp_(online, self.config.tau)

    def _new_network(self) -> torch.nn.Module:
        return build_q_network(
            self.state_size,
            self.action_size,
            self.config.hidden_size,
            self.config.hidden_layers,
        )
