"""Två diagram som visar alla körningar med samma betydelse och samma färger.

* `plot_final_scores`: en prick per körning (frö), ett streck per grupp (medel). Visar *hur bra*.
* `plot_curves`: en kurva per grupp (median över frö) mot miljösteg. Visar *hur snabbt*.

Varje kategori jämförs mot sin egen referens, som är grå (prickar) eller svart streckad (kurva).
Övriga grupper får samma färg i båda diagrammen, räknat per kategori.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ritar till fil, behöver inget fönster
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

from .comparison import Category, GroupResult, Overview  # noqa: E402
from .evaluation import SUCCESS_SCORE  # noqa: E402

REFERENCE_COLOR = "#555555"
STEP_GRID = np.arange(0, 1_000_001, 10_000)
CURVE_LIMITS = (-300, 330)
PANEL_COLUMNS = 3


def _group_color(index: int):
    return plt.get_cmap("tab10")(index)


@dataclass(frozen=True)
class ScoreBlock:
    """En kategori i slutpoängsdiagrammet: en rubrikrad, sedan referensen och kategorins grupper
    (varje grupp med sin färg)."""

    category: Category
    reference: GroupResult
    members: tuple[tuple[GroupResult, object], ...]  # referensen först

    @property
    def height(self) -> int:
        return 1 + len(self.members)


def plot_final_scores(overview: Overview, path: Path) -> None:
    """Slutpoängen (100 landningar, bästa modellen) för varje grupp, kategori för kategori."""
    blocks = _score_blocks(overview)
    total_rows = sum(block.height for block in blocks)
    figure, axis = plt.subplots(figsize=(12, 0.3 * total_rows + 1.8))
    axis.axvline(SUCCESS_SCORE, color="gray", ls=":", lw=1.5)

    labels: list[str] = []
    for block in blocks:
        heading = len(labels)
        labels.append("")
        axis.text(
            -0.01, heading, block.category.title, transform=axis.get_yaxis_transform(),
            ha="right", va="center", fontweight="bold",
        )  # fmt: skip
        _draw_reference_band(axis, block, heading)
        for offset, (result, color) in enumerate(block.members, start=1):
            labels.append(result.group.label)
            _draw_score_row(axis, heading + offset, result, block.reference, color)

    axis.set_yticks(range(len(labels)))
    axis.set_yticklabels(labels)
    axis.invert_yaxis()
    axis.set_xlabel("Slutpoäng: medel på 100 nya landningar med bästa modellen")
    axis.set_title(
        "Slutpoäng per inställning. Prick = ett frö, svart streck = medel.\n"
        "Grått fält och streckad linje = kategorins referens (spann och medel), "
        "prickad linje = löst (200).\n"
        "Siffrorna: antal frö, medel, skillnad mot kategorins referens"
    )
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def _score_blocks(overview: Overview) -> list[ScoreBlock]:
    blocks = []
    for category in overview.comparable_categories():
        reference = overview.reference_of(category)
        members = [(reference, REFERENCE_COLOR)]
        for index, key in enumerate(category.group_keys):
            if key in overview.results and key != reference.group.key:
                members.append((overview.results[key], _group_color(index)))
        blocks.append(ScoreBlock(category, reference, tuple(members)))
    return blocks


def _draw_reference_band(axis: Axes, block: ScoreBlock, heading: int) -> None:
    """Ett grått fält (spann) och en streckad linje (medel) bakom kategorins rader."""
    low, high = heading + 0.5, heading + block.height - 0.5
    finals = block.reference.finals
    axis.fill_betweenx([low, high], min(finals), max(finals), color=REFERENCE_COLOR, alpha=0.09)
    axis.plot([block.reference.mean] * 2, [low, high], color=REFERENCE_COLOR, ls="--", lw=1)


def _draw_score_row(
    axis: Axes, position: int, result: GroupResult, reference: GroupResult, color
) -> None:
    jitter = np.linspace(-0.18, 0.18, len(result.runs))
    axis.scatter(result.finals, position + jitter, s=26, color=color, zorder=3)
    axis.plot([result.mean] * 2, [position - 0.3, position + 0.3], color="black", lw=2, zorder=4)
    delta = "" if result is reference else f"  {Overview.delta(result, reference):+.1f}"
    axis.text(
        1.005, position, f"n={len(result.runs)}  {result.mean:.1f}{delta}",
        transform=axis.get_yaxis_transform(), va="center", fontsize=9,
    )  # fmt: skip


def plot_curves(overview: Overview, path: Path) -> None:
    """Den löpande utvärderingen mot miljösteg, en ruta per kategori. Y-axeln är gemensam, och
    x-axeln anpassas till rutans längsta kurva."""
    categories = overview.comparable_categories()
    panel_rows = -(-len(categories) // PANEL_COLUMNS)
    figure, axes = plt.subplots(
        panel_rows, PANEL_COLUMNS, figsize=(16, 4.6 * panel_rows), sharey=True, squeeze=False
    )
    flat_axes = list(axes.flat)
    for axis, category in zip(flat_axes, categories, strict=False):
        _draw_category(axis, overview, category)
    for axis in flat_axes[len(categories) :]:
        axis.set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("Miljösteg")
    for axis in axes[:, 0]:
        axis.set_ylabel("Löpande utvärdering (10 landningar)")
    figure.suptitle(
        "Inlärningskurvor: median över frö. Svart streckad = kategorins referens, "
        "grå lodrät linje = var referensens träning slutade"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def _draw_category(axis: Axes, overview: Overview, category: Category) -> None:
    reference = overview.reference_of(category)
    reference_curve = reference.curve_median(STEP_GRID)
    axis.plot(
        STEP_GRID, reference_curve, color="black", ls="--", lw=2,
        label=f"{reference.group.label} (n={len(reference.runs)})",
    )  # fmt: skip
    axis.axvline(reference.env_steps, color="gray", lw=0.8, alpha=0.6)
    axis.axhline(SUCCESS_SCORE, color="gray", ls=":", lw=1)
    longest = _last_step(reference_curve)
    for index, key in enumerate(category.group_keys):
        if key not in overview.results or key == reference.group.key:
            continue
        result = overview.results[key]
        curve = result.curve_median(STEP_GRID)
        longest = max(longest, _last_step(curve))
        axis.plot(
            STEP_GRID, curve, color=_group_color(index), lw=1.8,
            label=f"{result.group.label} (n={len(result.runs)})",
        )  # fmt: skip
    axis.set_xlim(0, max(longest, STEP_GRID[1]) * 1.05)
    axis.set_title(f"{category.title}\n{category.question}", fontsize=10)
    axis.set_ylim(*CURVE_LIMITS)
    axis.legend(loc="lower right", fontsize=7)
    axis.grid(alpha=0.3)


def _last_step(curve: np.ndarray) -> int:
    known = np.flatnonzero(~np.isnan(curve))
    return int(STEP_GRID[known[-1]]) if len(known) else 0
