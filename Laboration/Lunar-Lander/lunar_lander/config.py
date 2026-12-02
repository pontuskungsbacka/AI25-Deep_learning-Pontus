"""Alla inställningar som styr agent och träning samlas här."""

from dataclasses import asdict, dataclass, fields
from enum import StrEnum
from typing import Any, Self


class DecayUnit(StrEnum):
    """Hur ofta epsilon multipliceras med `epsilon_decay`: efter varje episod eller varje steg."""

    EPISODE = "episode"
    STEP = "step"


class OptimizerKind(StrEnum):
    """Optimeraren som uppdaterar Q-nätverkets vikter. Hur de skapas står i `optimizers.py`."""

    ADAM = "adam"
    SGD = "sgd"
    MOMENTUM = "momentum"
    NESTEROV = "nesterov"
    ADAGRAD = "adagrad"
    RMSPROP = "rmsprop"


@dataclass(frozen=True)
class AgentConfig:
    """Hyperparametrar för DQN-agenten och dess nätverk."""

    hidden_size: int = 64
    hidden_layers: int = 2
    optimizer: OptimizerKind = OptimizerKind.ADAM
    learning_rate: float = 5e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_capacity: int = 100_000
    warmup_steps: int = 1_000
    learn_every: int = 4
    tau: float = 1e-3
    double_dqn: bool = True
    gradient_clip: float = 10.0

    def __post_init__(self) -> None:
        # Tar emot en vanlig sträng ("sgd") och gör den till en OptimizerKind (ValueError annars).
        object.__setattr__(self, "optimizer", OptimizerKind(self.optimizer))
        _require(self.hidden_size > 0 and self.hidden_layers > 0, "nätverket måste ha lager")
        _require(
            self.learning_rate > 0 and self.gradient_clip > 0,
            "inlärningstakt och klippning måste vara positiva",
        )
        _require(self.batch_size > 0, "batch_size måste vara minst 1")
        _require(0.0 < self.gamma <= 1.0, "gamma måste ligga i (0, 1]")
        _require(0.0 < self.tau <= 1.0, "tau måste ligga i (0, 1]")
        _require(self.learn_every > 0, "learn_every måste vara minst 1")
        _require(
            self.warmup_steps >= self.batch_size,
            "warmup_steps måste vara minst lika stort som batch_size",
        )
        _require(
            self.buffer_capacity >= self.warmup_steps,
            "buffer_capacity måste rymma warmup_steps",
        )

    def to_dict(self) -> dict[str, Any]:
        """Bara vanliga värden (optimeraren som sträng), så att checkpointen kan läsas med
        `weights_only=True`."""
        return asdict(self) | {"optimizer": self.optimizer.value}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> Self:
        return cls(**values)


@dataclass(frozen=True)
class TrainingConfig:
    """Inställningar för träningsloopen, utforskning och utvärdering."""

    env_id: str = "LunarLander-v3"
    seed: int = 42
    episodes: int = 800
    max_env_steps: int = 0  # 0 = av. Annars stoppar träningen efter den episod som når budgeten.
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995
    epsilon_decay_per: DecayUnit = DecayUnit.EPISODE
    eval_every: int = 50
    eval_episodes: int = 10
    final_eval_episodes: int = 100
    stop_when_solved: bool = True
    log_every: int = 10
    output_dir: str = "runs"
    run_name: str = ""
    video_every: int = 100
    torch_threads: int = 1

    def __post_init__(self) -> None:
        _require(self.episodes > 0, "episodes måste vara minst 1")
        _require(self.max_env_steps >= 0, "max_env_steps måste vara 0 (av) eller större")
        _require(
            0.0 <= self.epsilon_end <= self.epsilon_start <= 1.0,
            "epsilon måste uppfylla 0 <= end <= start <= 1",
        )
        _require(0.0 < self.epsilon_decay <= 1.0, "epsilon_decay måste ligga i (0, 1]")
        # Tar emot en vanlig sträng ("step") och gör den till en DecayUnit (ValueError om ogiltig).
        object.__setattr__(self, "epsilon_decay_per", DecayUnit(self.epsilon_decay_per))
        _require(
            min(self.eval_every, self.eval_episodes, self.final_eval_episodes) > 0,
            "utvärdering kräver positiva tal",
        )
        _require(self.log_every > 0, "log_every måste vara minst 1")
        _require(self.video_every >= 0, "video_every måste vara 0 (av) eller större")
        _require(self.torch_threads > 0, "torch_threads måste vara minst 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PpoConfig:
    """Inställningar för PPO-jämförelsen. Standardvärdena är RL Baselines3 Zoos för
    `LunarLander-v3` (`hyperparams/ppo.yml`), så att jämförelsen med DQN inte bygger på egna
    gissningar."""

    env_id: str = "LunarLander-v3"
    seed: int = 1
    total_steps: int = 1_000_000
    n_envs: int = 16
    n_steps: int = 1024
    batch_size: int = 64
    n_epochs: int = 4
    gamma: float = 0.999
    gae_lambda: float = 0.98
    ent_coef: float = 0.01
    final_eval_episodes: int = 100
    eval_episodes: int = 10
    output_dir: str = "runs"
    run_name: str = ""
    torch_threads: int = 1

    def __post_init__(self) -> None:
        _require(self.total_steps > 0, "total_steps måste vara minst 1")
        _require(min(self.n_envs, self.n_steps, self.n_epochs) > 0, "PPO kräver positiva antal")
        _require(
            self.batch_size > 0 and (self.n_envs * self.n_steps) % self.batch_size == 0,
            "n_envs * n_steps måste vara en multipel av batch_size",
        )
        _require(0.0 < self.gamma <= 1.0, "gamma måste ligga i (0, 1]")
        _require(0.0 <= self.gae_lambda <= 1.0, "gae_lambda måste ligga i [0, 1]")
        _require(self.ent_coef >= 0.0, "ent_coef får inte vara negativ")
        _require(
            min(self.eval_episodes, self.final_eval_episodes) > 0, "utvärdering kräver positiva tal"
        )
        _require(self.torch_threads > 0, "torch_threads måste vara minst 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def field_names(config_class: type) -> list[str]:
    """Namnen på en konfigurationsklasss fält, i deklarerad ordning."""
    return [field.name for field in fields(config_class)]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)
