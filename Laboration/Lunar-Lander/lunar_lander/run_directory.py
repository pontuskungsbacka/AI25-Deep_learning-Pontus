"""Mappen för en körning: vet vilka filer som finns där och hur de skrivs."""

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Self

from .config import AgentConfig, TrainingConfig

EPISODE_COLUMNS = ["episode", "reward", "steps", "epsilon", "mean_loss", "mean_reward_100"]
EVALUATION_COLUMNS = [
    "episode", "mean", "std", "min", "max", "success_rate", "val_loss", "replay_loss",
]  # fmt: skip
ROLLING_WINDOW = 100  # antalet episoder bakom kolumnen `mean_reward_100`


class CsvLog:
    """Skriver en rad i taget och stänger filen direkt, så att inget går förlorat om
    träningen avbryts. Filen skapas först vid första raden."""

    def __init__(self, path: Path, columns: list[str]) -> None:
        self.path = path
        self._columns = columns

    def append(self, **values: float | int) -> None:
        is_new_file = not self.path.exists()
        with self.path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if is_new_file:
                writer.writerow(self._columns)
            writer.writerow([values[column] for column in self._columns])


class RunDirectory:
    """Samlar allt en körning producerar på ett ställe."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._episode_log = CsvLog(self.episodes_csv, EPISODE_COLUMNS)
        self._evaluation_log = CsvLog(self.evaluations_csv, EVALUATION_COLUMNS)

    @classmethod
    def create(cls, agent_config: AgentConfig, training_config: TrainingConfig) -> Self:
        """Skapar en ny mapp (aldrig en befintlig) och sparar körningens inställningar."""
        configuration = {"agent": agent_config.to_dict(), "training": training_config.to_dict()}
        return cls.create_at(training_config.output_dir, training_config.run_name, configuration)

    @classmethod
    def create_at(cls, output_dir: str, run_name: str, configuration: dict[str, Any]) -> Self:
        """Skapar `output_dir/run_name` (namnet blir en tidsstämpel om det är tomt) och sparar
        inställningarna i `config.json`."""
        name = run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
        path = Path(output_dir) / name
        path.mkdir(parents=True, exist_ok=False)
        (path / "config.json").write_text(json.dumps(configuration, indent=2), encoding="utf-8")
        return cls(path)

    @classmethod
    def open_existing(cls, path: Path) -> Self:
        if not (path / "config.json").exists():
            raise FileNotFoundError(f"{path} är ingen körningsmapp (config.json saknas)")
        return cls(path)

    @property
    def episodes_csv(self) -> Path:
        return self.path / "episodes.csv"

    @property
    def evaluations_csv(self) -> Path:
        return self.path / "evaluations.csv"

    @property
    def best_checkpoint(self) -> Path:
        return self.path / "best.pt"

    @property
    def last_checkpoint(self) -> Path:
        return self.path / "last.pt"

    @property
    def video(self) -> Path:
        return self.path / "training.mp4"

    @property
    def learning_curve(self) -> Path:
        return self.path / "learning_curve.png"

    def log_episode(self, **values: float | int) -> None:
        self._episode_log.append(**values)

    def log_evaluation(self, **values: float | int) -> None:
        self._evaluation_log.append(**values)

    def write_summary(self, summary: dict[str, Any]) -> None:
        (self.path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
