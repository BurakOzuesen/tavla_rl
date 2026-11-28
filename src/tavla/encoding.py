"""Player-relative state encoding (no learning / no PyTorch).

See ``docs/ENCODING.md`` for value-perspective rules before TD targets.
"""
from __future__ import annotations

from typing import Sequence

from .engine import State

FEATURE_DIM = 54


def relative_index(absolute_index: int, perspective: int) -> int:
    """Map absolute point index to perspective-relative index (0 = bear-off end)."""
    if perspective not in (1, -1):
        raise ValueError("perspective must be 1 or -1")
    if not 0 <= absolute_index < 24:
        raise ValueError("absolute_index must be in 0..23")
    return absolute_index if perspective == 1 else 23 - absolute_index


def encode_state(state: State, perspective: int | None = None) -> tuple[float, ...]:
    """Encode ``state`` relative to ``perspective`` (default: side to move)."""
    if perspective is None:
        perspective = state.player
    if perspective not in (1, -1):
        raise ValueError("perspective must be 1 or -1")

    mine = [0.0] * 24
    opp = [0.0] * 24
    for absolute, value in enumerate(state.points):
        rel = relative_index(absolute, perspective)
        if value * perspective > 0:
            mine[rel] = float(abs(value))
        elif value * perspective < 0:
            opp[rel] = float(abs(value))

    my_index = 0 if perspective == 1 else 1
    opp_index = 1 - my_index
    features = (
        *mine,
        *opp,
        float(state.bar[my_index]),
        float(state.bar[opp_index]),
        float(state.off[my_index]),
        float(state.off[opp_index]),
        1.0 if state.player == perspective else -1.0,
        float(perspective),
    )
    assert len(features) == FEATURE_DIM
    return features


def pip_count(state: State, perspective: int) -> int:
    """Pips remaining for ``perspective`` (bar counts as 25 relative pips each)."""
    if perspective not in (1, -1):
        raise ValueError("perspective must be 1 or -1")
    total = 0
    my_index = 0 if perspective == 1 else 1
    total += 25 * state.bar[my_index]
    for absolute, value in enumerate(state.points):
        if value * perspective > 0:
            # Distance to off: relative_index+1
            total += abs(value) * (relative_index(absolute, perspective) + 1)
    return total


def blot_count(state: State, perspective: int) -> int:
    """Number of singleton points owned by ``perspective``."""
    return sum(1 for value in state.points if value * perspective == 1)


def encode_batch(states: Sequence[State], perspective: int | None = None) -> tuple[tuple[float, ...], ...]:
    return tuple(encode_state(state, perspective) for state in states)
