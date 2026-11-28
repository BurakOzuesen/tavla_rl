"""Agent protocol — policies live outside the engine."""
from __future__ import annotations

from typing import Protocol

from ..engine import Move, State


class Agent(Protocol):
    name: str

    def select(self, state: State, dice: tuple[int, int]) -> tuple[Move, ...]:
        """Choose a legal move sequence for ``state`` and ``dice``."""
