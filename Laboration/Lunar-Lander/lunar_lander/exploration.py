"""Utforskningsschemat: hur epsilon sjunker under träningen."""

from dataclasses import dataclass
from typing import Self

from .config import DecayUnit, TrainingConfig


@dataclass(frozen=True)
class EpsilonSchedule:
    """Sänker epsilon geometriskt (`epsilon * decay`) ned till `end`, antingen efter varje
    episod eller efter varje steg. Schemat saknar eget tillstånd: nuvarande epsilon ägs av
    `TrainingProgress` och skickas in, så det sparas i checkpointen utan dubbelhållning."""

    end: float
    decay: float
    per: DecayUnit

    @classmethod
    def from_config(cls, config: TrainingConfig) -> Self:
        return cls(config.epsilon_end, config.epsilon_decay, config.epsilon_decay_per)

    def after_step(self, epsilon: float) -> float:
        return self._decayed(epsilon) if self.per is DecayUnit.STEP else epsilon

    def after_episode(self, epsilon: float) -> float:
        return epsilon if self.per is DecayUnit.STEP else self._decayed(epsilon)

    def _decayed(self, epsilon: float) -> float:
        return max(self.end, epsilon * self.decay)
