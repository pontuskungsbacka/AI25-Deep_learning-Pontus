"""Erfarenhetsminne som lagrar övergångar i en cirkulär buffert."""

from typing import Any, NamedTuple

import numpy as np
import torch


class Batch(NamedTuple):
    """Ett urval övergångar som tensorer (slumpat vid inlärning, jämnt fördelat eller alla vid
    mätning av förlust), redo att skickas genom nätverket."""

    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    terminals: torch.Tensor


class ReplayBuffer:
    """Fast storlek. När bufferten är full skrivs de äldsta övergångarna över."""

    def __init__(self, capacity: int, state_size: int, rng: np.random.Generator) -> None:
        self.capacity = capacity
        self._states = np.zeros((capacity, state_size), dtype=np.float32)
        self._actions = np.zeros((capacity, 1), dtype=np.int64)
        self._rewards = np.zeros((capacity, 1), dtype=np.float32)
        self._next_states = np.zeros((capacity, state_size), dtype=np.float32)
        self._terminals = np.zeros((capacity, 1), dtype=np.float32)
        self._next_index = 0
        self._size = 0
        self._rng = rng

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
    ) -> None:
        """Sparar en övergång. `terminated` är sant bara vid ett riktigt sluttillstånd,
        inte när episoden klipps av av tidsgränsen."""
        index = self._next_index
        self._states[index] = state
        self._actions[index] = action
        self._rewards[index] = reward
        self._next_states[index] = next_state
        self._terminals[index] = float(terminated)
        self._next_index = (index + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Batch:
        if batch_size > self._size:
            raise ValueError(f"Bufferten har {self._size} övergångar, begärde {batch_size}")
        return self._batch_at(self._rng.choice(self._size, size=batch_size, replace=False))

    def everything(self) -> Batch:
        """Alla lagrade övergångar."""
        return self._batch_at(np.arange(self._size))

    def evenly_spaced(self, count: int) -> Batch:
        """`count` övergångar jämnt fördelade över minnet (färre om minnet är mindre). Använder
        ingen slumpgenerator, så ett anrop påverkar inte träningens slumpföljd."""
        count = min(count, self._size)
        return self._batch_at(np.linspace(0, self._size - 1, count).astype(np.int64))

    def _batch_at(self, indices: np.ndarray) -> Batch:
        return Batch(
            states=torch.from_numpy(self._states[indices]),
            actions=torch.from_numpy(self._actions[indices]),
            rewards=torch.from_numpy(self._rewards[indices]),
            next_states=torch.from_numpy(self._next_states[indices]),
            terminals=torch.from_numpy(self._terminals[indices]),
        )

    def state_dict(self) -> dict[str, Any]:
        """Innehållet som tensorer, så att en körning kan återupptas."""
        used = slice(0, self._size)
        return {
            "states": torch.from_numpy(self._states[used].copy()),
            "actions": torch.from_numpy(self._actions[used].copy()),
            "rewards": torch.from_numpy(self._rewards[used].copy()),
            "next_states": torch.from_numpy(self._next_states[used].copy()),
            "terminals": torch.from_numpy(self._terminals[used].copy()),
            "next_index": self._next_index,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        size = len(state["states"])
        if size > self.capacity:
            raise ValueError(f"Sparad buffert ({size}) är större än kapaciteten ({self.capacity})")
        self._states[:size] = state["states"].numpy()
        self._actions[:size] = state["actions"].numpy()
        self._rewards[:size] = state["rewards"].numpy()
        self._next_states[:size] = state["next_states"].numpy()
        self._terminals[:size] = state["terminals"].numpy()
        self._size = size
        self._next_index = state["next_index"] % self.capacity
