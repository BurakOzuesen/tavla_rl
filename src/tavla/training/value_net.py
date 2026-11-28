"""Small value network: V(s) for side-to-move in [-1, 1]."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..encoding import FEATURE_DIM


class ValueNet(nn.Module):
    def __init__(self, hidden: tuple[int, ...] = (64, 32)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = FEATURE_DIM
        for h in hidden:
            layers.extend([nn.Linear(width, h), nn.ReLU()])
            width = h
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # tanh keeps outputs in (-1, 1); terminals use exact +/-1 targets.
        return torch.tanh(self.net(x)).squeeze(-1)


def save_checkpoint(
    path: Path | str,
    model: ValueNet,
    *,
    meta: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "hidden": [layer.out_features for layer in model.net if isinstance(layer, nn.Linear)][:-1],
        "feature_dim": FEATURE_DIM,
        "meta": meta or {},
    }
    torch.save(payload, path)


def load_checkpoint(path: Path | str, device: str | torch.device = "cpu") -> tuple[ValueNet, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    hidden = tuple(payload.get("hidden") or (64, 32))
    model = ValueNet(hidden=hidden)
    model.load_state_dict(payload["model"])
    model.to(device)
    model.eval()
    return model, dict(payload.get("meta") or {})
