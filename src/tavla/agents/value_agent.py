"""Greedy policy using a side-to-move value network."""
from __future__ import annotations

from pathlib import Path
from random import Random

import torch

from ..engine import Move, State, legal_successors
from ..training.td import score_successor
from ..training.value_net import ValueNet, load_checkpoint


class ValueAgent:
    name = "value"

    def __init__(
        self,
        model: ValueNet,
        *,
        device: str | torch.device = "cpu",
        rng: Random | None = None,
        epsilon: float = 0.0,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        self._rng = rng
        self.epsilon = epsilon

    @classmethod
    def from_checkpoint(
        cls,
        path: Path | str,
        *,
        device: str | torch.device = "cpu",
        rng: Random | None = None,
        epsilon: float = 0.0,
    ) -> "ValueAgent":
        model, _ = load_checkpoint(path, device=device)
        return cls(model, device=device, rng=rng, epsilon=epsilon)

    def select(self, state: State, dice: tuple[int, int]) -> tuple[Move, ...]:
        successors = legal_successors(state, dice)
        if not successors:
            raise ValueError("no legal successors")
        if self._rng is not None and self.epsilon > 0 and self._rng.random() < self.epsilon:
            _, moves = self._rng.choice(successors)
            return moves
        mover = state.player
        best_score: float | None = None
        best: list[tuple[State, tuple[Move, ...]]] = []
        for nxt, moves in successors:
            score = score_successor(self.model, mover, nxt, self.device)
            if best_score is None or score > best_score:
                best_score = score
                best = [(nxt, moves)]
            elif score == best_score:
                best.append((nxt, moves))
        best.sort(key=lambda item: (item[0].points, item[0].bar, item[0].off, item[0].player))
        if self._rng is not None and len(best) > 1:
            _, moves = self._rng.choice(best)
            return moves
        return best[0][1]
