"""Shared test helpers for valid backgammon positions."""
from __future__ import annotations

from tavla.engine import State, validate_state


def position(
    entries: dict[int, int],
    bar: tuple[int, int] = (0, 0),
    off: tuple[int, int] = (0, 0),
    player: int = 1,
    *,
    auto_fill: bool = True,
) -> State:
    """Build a state; by default park missing checkers on empty points."""
    points = [0] * 24
    for index, value in entries.items():
        points[index] = value
    if auto_fill:
        for player_index, sign in enumerate((1, -1)):
            have = (
                sum(max(0, sign * value) for value in points)
                + bar[player_index]
                + off[player_index]
            )
            need = 15 - have
            if need < 0:
                raise AssertionError(f"player {sign} over-allocated ({have})")
            if need:
                park = next((i for i in range(24) if points[i] == 0), None)
                if park is None:
                    park = next((i for i, value in enumerate(points) if value * sign > 0), None)
                if park is None:
                    raise AssertionError("cannot auto-fill checkers")
                points[park] += sign * need
    state = State(tuple(points), bar, off, player)
    validate_state(state)
    return state
