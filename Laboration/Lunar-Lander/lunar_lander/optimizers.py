"""Optimerarna som kan uppdatera Q-nätverket. Alla kommer från `torch.optim`, så skillnaden mellan
dem är exakt den som finns i uppdateringsregeln och inget annat.

| Optimerare | Uppdateringsregel (förenklat)                                          |
|------------|------------------------------------------------------------------------|
| adam       | momentum på gradienten *och* på dess kvadrat, per vikt                 |
| sgd        | w ← w − lr · g                                                         |
| momentum   | v ← 0,9·v + g, w ← w − lr · v                                          |
| nesterov   | som momentum, men gradienten tas där hastigheten är på väg             |
| adagrad    | steget delas med roten ur summan av alla tidigare g², per vikt         |
| rmsprop    | steget delas med roten ur ett glidande medel av g², per vikt           |
"""

from collections.abc import Callable, Iterable

import torch

from .config import OptimizerKind

MOMENTUM = 0.9  # standardvärdet för momentum och Nesterov

# Namnen som visas i diagram och tabeller.
LABELS: dict[OptimizerKind, str] = {
    OptimizerKind.ADAM: "Adam",
    OptimizerKind.SGD: "SGD",
    OptimizerKind.MOMENTUM: "Momentum",
    OptimizerKind.NESTEROV: "Nesterov",
    OptimizerKind.ADAGRAD: "AdaGrad",
    OptimizerKind.RMSPROP: "RMSProp",
}


def _adam(parameters: list[torch.nn.Parameter], learning_rate: float) -> torch.optim.Optimizer:
    return torch.optim.Adam(parameters, lr=learning_rate, fused=True)


def _sgd(parameters: list[torch.nn.Parameter], learning_rate: float) -> torch.optim.Optimizer:
    return torch.optim.SGD(parameters, lr=learning_rate)


def _momentum(parameters: list[torch.nn.Parameter], learning_rate: float) -> torch.optim.Optimizer:
    return torch.optim.SGD(parameters, lr=learning_rate, momentum=MOMENTUM)


def _nesterov(parameters: list[torch.nn.Parameter], learning_rate: float) -> torch.optim.Optimizer:
    return torch.optim.SGD(parameters, lr=learning_rate, momentum=MOMENTUM, nesterov=True)


def _adagrad(parameters: list[torch.nn.Parameter], learning_rate: float) -> torch.optim.Optimizer:
    return torch.optim.Adagrad(parameters, lr=learning_rate)


def _rmsprop(parameters: list[torch.nn.Parameter], learning_rate: float) -> torch.optim.Optimizer:
    return torch.optim.RMSprop(parameters, lr=learning_rate)


_FACTORIES: dict[
    OptimizerKind, Callable[[list[torch.nn.Parameter], float], torch.optim.Optimizer]
] = {
    OptimizerKind.ADAM: _adam,
    OptimizerKind.SGD: _sgd,
    OptimizerKind.MOMENTUM: _momentum,
    OptimizerKind.NESTEROV: _nesterov,
    OptimizerKind.ADAGRAD: _adagrad,
    OptimizerKind.RMSPROP: _rmsprop,
}


def build_optimizer(
    kind: OptimizerKind, parameters: Iterable[torch.nn.Parameter], learning_rate: float
) -> torch.optim.Optimizer:
    """Skapar optimeraren `kind`. Övriga inställningar är torch standardvärden (momentum och
    Nesterov har `MOMENTUM`), så `learning_rate` är det enda som varierar mellan körningar."""
    return _FACTORIES[kind](list(parameters), learning_rate)
