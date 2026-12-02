"""Sparar och läser in agenter så att träningen kan avbrytas och återupptas."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import torch

from .agent import DQNAgent
from .config import AgentConfig


@dataclass
class TrainingProgress:
    """Det träningsloopen behöver minnas mellan körningar."""

    episodes_done: int = 0
    epsilon: float = 1.0


@dataclass(frozen=True)
class Checkpoint:
    """En agents hela tillstånd. Slumpgeneratorernas lägen sparas inte, så en återupptagen
    körning är likvärdig men inte bit-för-bit identisk med en som aldrig avbröts."""

    agent_config: AgentConfig
    state_size: int
    action_size: int
    agent_state: dict[str, Any]
    progress: TrainingProgress

    @classmethod
    def from_agent(
        cls, agent: DQNAgent, progress: TrainingProgress, include_replay_buffer: bool
    ) -> Self:
        return cls(
            agent_config=agent.config,
            state_size=agent.state_size,
            action_size=agent.action_size,
            agent_state=agent.state_dict(include_replay_buffer),
            progress=progress,
        )

    def save(self, path: Path) -> None:
        """Skriver först till en temporär fil så att en avbruten sparning aldrig
        förstör en fungerande checkpoint. Allt är tensorer och enkla värden, så filen
        kan läsas med `weights_only=True`."""
        payload = {
            "agent_config": self.agent_config.to_dict(),
            "state_size": self.state_size,
            "action_size": self.action_size,
            "agent_state": self.agent_state,
            "progress": asdict(self.progress),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary_path)
        temporary_path.replace(path)

    @classmethod
    def load(cls, path: Path) -> Self:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        return cls(
            agent_config=AgentConfig.from_dict(payload["agent_config"]),
            state_size=payload["state_size"],
            action_size=payload["action_size"],
            agent_state=payload["agent_state"],
            progress=TrainingProgress(**payload["progress"]),
        )

    def restore_agent(self, seed: int | None = None) -> DQNAgent:
        agent = DQNAgent(self.state_size, self.action_size, self.agent_config, seed)
        agent.load_state_dict(self.agent_state)
        return agent
