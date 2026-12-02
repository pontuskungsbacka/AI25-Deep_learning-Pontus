"""Jämför grupper av körningar mot en referens.

Körningar som hör ihop (samma inställning, olika frö) samlas i en `Group`. Grupperna ordnas i
`Category`-er. Varje kategori besvarar en fråga och jämförs mot sin egen referensgrupp, så att
en bekräftelse på nya frö kan jämföras mot en referens på just de fröna.
"""

import itertools
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd

from .run_data import RunData, RunLoader

TABLE_COLUMNS = [
    "category", "group", "n", "seeds", "mean", "sd", "min", "max", "success_rate",
    "delta_vs_reference", "p_vs_reference", "env_steps", "seconds", "first_solved_steps",
]  # fmt: skip


@dataclass(frozen=True)
class Group:
    """Körningar med samma inställning och olika frö."""

    key: str
    label: str
    run_names: tuple[str, ...]
    continues: str | None = None  # nyckeln till gruppen vars körningar den här fortsätter


@dataclass(frozen=True)
class Category:
    """En fråga och de grupper som besvarar den. Referensen ritas alltid med som jämförelse."""

    title: str
    question: str
    group_keys: tuple[str, ...]
    reference_key: str  # gruppen som resten av kategorin jämförs mot


@dataclass
class GroupResult:
    group: Group
    runs: list[RunData] = field(default_factory=list)

    @property
    def finals(self) -> list[float]:
        return [run.final_mean for run in self.runs]

    @property
    def seeds(self) -> list[int]:
        return [run.seed for run in self.runs]

    @property
    def mean(self) -> float:
        return statistics.fmean(self.finals)

    @property
    def sd(self) -> float:
        return statistics.stdev(self.finals) if len(self.runs) > 1 else float("nan")

    @property
    def success_rate(self) -> float:
        return statistics.fmean(run.success_rate for run in self.runs)

    @property
    def env_steps(self) -> float:
        return statistics.fmean(run.env_steps for run in self.runs)

    @property
    def seconds(self) -> float:
        return statistics.fmean(run.seconds for run in self.runs)

    @property
    def first_solved_steps(self) -> float | None:
        """Medianen över de körningar som nådde 200 på den löpande utvärderingen."""
        steps = [r.first_solved_step for r in self.runs if r.first_solved_step is not None]
        return statistics.median(steps) if steps else None

    @property
    def optimizer(self) -> str:
        return self.runs[0].optimizer

    @property
    def learning_rate(self) -> float:
        return self.runs[0].learning_rate

    def curve_median(self, grid: np.ndarray) -> np.ndarray:
        """Medianen av körningarnas kurvor på `grid`. Punkter där färre än hälften av körningarna
        har data lämnas tomma (NaN), så att en kort körning inte styr slutet av kurvan."""
        return self._median_on(grid, lambda run: run.curve_means)

    def loss_median(self, name: str, grid: np.ndarray) -> np.ndarray:
        """Som `curve_median`, men för ett av måtten i `LossCurves` (t.ex. `val_loss`). Körningar
        som inte loggat förluster hoppas över."""
        return self._median_on(
            grid, lambda run: getattr(run.losses, name) if run.losses is not None else None
        )

    def _median_on(
        self, grid: np.ndarray, series_of: Callable[[RunData], np.ndarray | None]
    ) -> np.ndarray:
        curves = [
            np.interp(grid, run.curve_steps, series, left=np.nan, right=np.nan)
            for run in self.runs
            if (series := series_of(run)) is not None
        ]
        median = np.full(len(grid), np.nan)
        if not curves:
            return median
        stacked = np.array(curves)
        enough = np.sum(~np.isnan(stacked), axis=0) * 2 >= len(self.runs)
        median[enough] = np.nanmedian(stacked[:, enough], axis=0)
        return median


def exact_permutation_p(first: list[float], second: list[float]) -> float:
    """Tvåsidigt exakt permutationstest på skillnaden i medelvärde (alla fördelningar av
    värdena på två grupper). Ingen fördelning antas."""
    pooled = first + second
    observed = abs(statistics.fmean(first) - statistics.fmean(second))
    total = hits = 0
    for chosen in itertools.combinations(range(len(pooled)), len(first)):
        picked = set(chosen)
        a = [pooled[i] for i in chosen]
        b = [pooled[i] for i in range(len(pooled)) if i not in picked]
        total += 1
        hits += abs(statistics.fmean(a) - statistics.fmean(b)) >= observed - 1e-9
    return hits / total


@dataclass(frozen=True)
class Overview:
    """Alla grupper med färdiga körningar och en jämförelse av varje kategori mot sin referens."""

    categories: tuple[Category, ...]
    results: dict[str, GroupResult]
    skipped: tuple[str, ...] = ()  # körningar utan summary.json (pågår eller avbröts)

    @classmethod
    def from_runs(
        cls, runs_dir: Path, groups: dict[str, Group], categories: tuple[Category, ...]
    ) -> Self:
        loader = RunLoader(runs_dir)
        results: dict[str, GroupResult] = {}
        skipped: list[str] = []
        for key, group in groups.items():
            parents = cls._parent_runs(group, groups, loader)
            runs = []
            for name in group.run_names:
                if not loader.is_finished(name):
                    skipped.append(name)
                    continue
                runs.append(loader.load(name, parents.get(_seed_in_name(name))))
            if runs:
                results[key] = GroupResult(group, runs)
        overview = cls(categories, results, tuple(skipped))
        if not overview.comparable_categories():
            raise FileNotFoundError(f"ingen kategoris referens har färdiga körningar i {runs_dir}")
        return overview

    @staticmethod
    def _parent_runs(
        group: Group, groups: dict[str, Group], loader: RunLoader
    ) -> dict[int, RunData]:
        """Körningarna som en fortsatt grupp återupptog, per frö."""
        if group.continues is None:
            return {}
        return {
            _seed_in_name(name): loader.load(name)
            for name in groups[group.continues].run_names
            if loader.is_finished(name)
        }

    def comparable_categories(self) -> list[Category]:
        """Kategorier vars referens har färdiga körningar. Övriga kan inte jämföras än."""
        return [c for c in self.categories if c.reference_key in self.results]

    def reference_of(self, category: Category) -> GroupResult:
        return self.results[category.reference_key]

    @staticmethod
    def delta(result: GroupResult, reference: GroupResult) -> float:
        return result.mean - reference.mean

    @staticmethod
    def p_value(result: GroupResult, reference: GroupResult) -> float | None:
        if result.group.key == reference.group.key:
            return None
        return exact_permutation_p(result.finals, reference.finals)

    def table(self) -> pd.DataFrame:
        """En rad per grupp och kategori. Varje referens står med en gång, i den första kategori
        som använder den, och övriga grupper jämförs mot sin kategoris referens."""
        rows, shown_references = [], set()
        for category in self.comparable_categories():
            reference = self.reference_of(category)
            if reference.group.key not in shown_references:
                shown_references.add(reference.group.key)
                rows.append(self._row(category.title, reference, reference))
            for key in category.group_keys:
                if key in self.results and key != reference.group.key:
                    rows.append(self._row(category.title, self.results[key], reference))
        return pd.DataFrame(rows, columns=TABLE_COLUMNS)

    def markdown_table(self) -> str:
        """Samma rader som `table()` som en markdowntabell med svenska decimaltecken, färdig att
        klistras in i `docs/detaljer/JAMFORELSE.md` (avsnitt 5)."""
        lines = [
            "| Kategori | Grupp | n | Medel | Spridning | Lägsta–högsta | Lyckade | Skillnad | p "
            "| Miljösteg | Första ≥ 200 | Tid (s) |",
            "|" + "---|" * 12,
        ]
        for row in self.table().itertuples():
            has_comparison = not pd.isna(
                row.p_vs_reference
            )  # referensen jämförs inte med sig själv
            cells = [
                row.category,
                row.group,
                str(row.n),
                _decimal(row.mean),
                _decimal(row.sd),
                f"{_decimal(row.min)}–{_decimal(row.max)}",
                f"{_decimal(row.success_rate * 100, 0)} %",
                _signed(row.delta_vs_reference) if has_comparison else "–",
                _decimal(row.p_vs_reference, 3),
                _thousands(row.env_steps),
                _thousands(row.first_solved_steps),
                _thousands(row.seconds),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def _row(self, category: str, result: GroupResult, reference: GroupResult) -> dict:
        return {
            "category": category,
            "group": result.group.label,
            "n": len(result.runs),
            "seeds": " ".join(str(seed) for seed in sorted(result.seeds)),
            "mean": result.mean,
            "sd": result.sd,
            "min": min(result.finals),
            "max": max(result.finals),
            "success_rate": result.success_rate,
            "delta_vs_reference": self.delta(result, reference),
            "p_vs_reference": self.p_value(result, reference),
            "env_steps": result.env_steps,
            "seconds": result.seconds,
            "first_solved_steps": result.first_solved_steps,
        }


def _decimal(value: float, digits: int = 1) -> str:
    return "–" if pd.isna(value) else f"{value:.{digits}f}".replace(".", ",")


def _thousands(value: float) -> str:
    return "–" if pd.isna(value) else f"{round(value):,}".replace(",", " ")


def _signed(value: float) -> str:
    """Med plus- eller minustecken (riktigt minustecken) och en decimal."""
    if pd.isna(value):
        return "–"
    return ("+" if value > 0 else "") + _decimal(value).replace("-", "−")


def _seed_in_name(name: str) -> int:
    """Körningsmappar slutar på `-s<frö>`."""
    return int(name.rsplit("-s", 1)[1])
