"""Optimerarna på små testlandskap i två dimensioner, så att man ser hur de rör sig.

Varje optimerare får sin bästa inlärningstakt *för det landskapet*: den i ett fast rutnät vars
förlustkurva ligger lägst i genomsnitt (på log-skala, golv 1e-12), alltså snabbast ner och kvar.
Bilden visar vad uppdateringsregeln gör när den är rätt inställd. Det är en demonstration av
mekanismen, inte ett test av vilken optimerare som är bäst i DQN: ranken här överförs inte dit
(se `docs/detaljer/OPTIMERARE.md`).
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ritar till fil, behöver inget fönster
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from .config import OptimizerKind  # noqa: E402
from .optimizers import LABELS, build_optimizer  # noqa: E402

LEARNING_RATE_GRID = tuple(float(v) for v in np.logspace(-4, 0, 17))  # 1e-4 till 1, jämnt i log
DIVERGED = 1e6  # en bana vars förlust passerar detta räknas som spräckt
LOSS_FLOOR = 1e-12  # förluster under detta är "noll" (skalan är logaritmisk)


@dataclass(frozen=True)
class Landscape:
    """En funktion f(x, y) att minimera, en startpunkt och ett rutnät att rita den på."""

    title: str
    note: str
    function: Callable[[torch.Tensor], torch.Tensor]  # tar en tensor [x, y]
    start: tuple[float, float]
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    steps: int


def default_landscapes() -> tuple[Landscape, ...]:
    return (
        Landscape(
            "Smal dal",
            "brant i y, flack i x: SGD tvingas välja ett litet steg och blir långsam i x",
            lambda p: 0.05 * p[0] ** 2 + p[1] ** 2,
            start=(-6.0, 2.0),
            x_range=(-7.0, 3.0),
            y_range=(-2.5, 2.5),
            steps=120,
        ),
        Landscape(
            "Banan (Rosenbrock)",
            "böjd dal med platt botten: svår för alla, ofta med spikar och svängar",
            lambda p: (1 - p[0]) ** 2 + 10 * (p[1] - p[0] ** 2) ** 2,
            start=(-1.2, 1.0),
            x_range=(-1.6, 1.6),
            y_range=(-0.5, 2.0),
            steps=400,
        ),
        Landscape(
            "Sadelpunkt",
            "start nära sadeln (y = 0 är en topp i y), minima på y = ±1: alla väljer y = +1",
            lambda p: 0.5 * p[0] ** 2 + 0.25 * (p[1] ** 2 - 1) ** 2,
            start=(1.5, 0.02),
            x_range=(-2.0, 2.0),
            y_range=(-1.6, 1.6),
            steps=150,
        ),
    )


def trace(
    landscape: Landscape, kind: OptimizerKind, learning_rate: float
) -> tuple[np.ndarray, np.ndarray]:
    """Banan (steg × 2) och förlusten vid varje steg, inklusive startpunkten."""
    point = torch.nn.Parameter(torch.tensor(landscape.start, dtype=torch.float32))
    optimizer = build_optimizer(kind, [point], learning_rate)
    path, losses = [point.detach().numpy().copy()], []
    for _ in range(landscape.steps):
        optimizer.zero_grad()
        loss = landscape.function(point)
        loss.backward()
        losses.append(loss.item())
        optimizer.step()
        path.append(point.detach().numpy().copy())
        if not np.isfinite(path[-1]).all() or loss.item() > DIVERGED:
            break
    losses.append(landscape.function(point).item())
    return np.array(path), np.array(losses)


def best_trace(landscape: Landscape, kind: OptimizerKind) -> tuple[float, np.ndarray, np.ndarray]:
    """Inlärningstakten ur rutnätet vars förlustkurva har lägst medelvärde på log-skala (spräckta
    banor räknas bort). Medlet belönar att komma ner fort och stanna där."""
    best: tuple[float, float, np.ndarray, np.ndarray] | None = None
    for learning_rate in LEARNING_RATE_GRID:
        path, losses = trace(landscape, kind, learning_rate)
        if not np.isfinite(losses[-1]) or losses[-1] >= DIVERGED:
            continue
        score = float(np.mean(np.log10(np.maximum(losses, LOSS_FLOOR))))
        if best is None or score < best[0]:
            best = (score, learning_rate, path, losses)
    if best is None:
        raise ValueError(f"{kind} klarar inget värde i rutnätet på {landscape.title}")
    return best[1], best[2], best[3]


def plot_demo(path: Path, landscapes: tuple[Landscape, ...] | None = None) -> None:
    """En rad per landskap: nivåkurvor med varje optimerares bana, och förlust mot steg."""
    landscapes = landscapes or default_landscapes()
    figure, axes = plt.subplots(
        len(landscapes), 2, figsize=(14, 4.6 * len(landscapes)), squeeze=False
    )
    for row, landscape in enumerate(landscapes):
        _draw_landscape(axes[row, 0], axes[row, 1], landscape)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, fontsize=10)
    figure.suptitle(
        "Optimerarna på tre testlandskap. Varje optimerare har sin bästa inlärningstakt (lr) "
        "för just landskapet.\nEn mekanismdemo, inte ett ranking som gäller för DQN.",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.95))
    figure.savefig(path, dpi=110)
    plt.close(figure)


def _draw_landscape(path_axis, loss_axis, landscape: Landscape) -> None:
    xs = np.linspace(*landscape.x_range, 200)
    ys = np.linspace(*landscape.y_range, 200)
    mesh = torch.stack(torch.meshgrid(torch.tensor(xs), torch.tensor(ys), indexing="xy"))
    grid = landscape.function(mesh).numpy()  # funktionerna fungerar på hela rutnät på en gång
    path_axis.contour(xs, ys, grid, levels=np.geomspace(0.01, grid.max(), 18), colors="0.75")
    path_axis.plot(*landscape.start, "k*", markersize=12, label="start")
    for index, kind in enumerate(OptimizerKind):
        learning_rate, points, losses = best_trace(landscape, kind)
        color = plt.get_cmap("tab10")(index)
        label = f"{LABELS[kind]} (lr {learning_rate:.3g})"
        path_axis.plot(points[:, 0], points[:, 1], "-", color=color, lw=1.6, label=label)
        path_axis.plot(*points[-1], "o", color=color, markersize=5)
        loss_axis.plot(np.maximum(losses, LOSS_FLOOR), color=color, lw=1.8)
    path_axis.set_xlim(*landscape.x_range)
    path_axis.set_ylim(*landscape.y_range)
    path_axis.set_title(f"{landscape.title}: {landscape.note}", fontsize=10)
    path_axis.set_xlabel("x")
    path_axis.set_ylabel("y")
    loss_axis.set_yscale("log")
    loss_axis.set_xlabel("Steg")
    loss_axis.set_ylabel("Förlust f(x, y)")
    loss_axis.grid(alpha=0.3)
    loss_axis.set_title("Hur snabbt förlusten sjunker", fontsize=10)
