"""Uniform random policy over unique successors."""
from __future__ import annotations

from random import Random

from ..engine import Move, State, legal_successors


class RandomAgent:
    name = "random"

    def __init__(self, rng: Random | None = None) -> None:
        self._rng = rng if rng is not None else Random()

    def select(self, state: State, dice: tuple[int, int]) -> tuple[Move, ...]:
        successors = legal_successors(state, dice)
        if not successors:
            raise ValueError("no legal successors")
        _, moves = self._rng.choice(successors)
        return moves
