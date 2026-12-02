"""Q-nätverket: tillstånd in, ett Q-värde per handling ut."""

from torch import nn


def build_q_network(
    state_size: int, action_size: int, hidden_size: int, hidden_layers: int
) -> nn.Sequential:
    """Bygger ett fullt kopplat nätverk, t.ex. 8-64-64-4 för LunarLander."""
    layers: list[nn.Module] = []
    input_size = state_size
    for _ in range(hidden_layers):
        layers += [nn.Linear(input_size, hidden_size), nn.ReLU()]
        input_size = hidden_size
    layers.append(nn.Linear(input_size, action_size))
    return nn.Sequential(*layers)
