"""Hand-crafted heuristic policy (no neural net).

Scores after-states from the mover's perspective using pip race, contact risk,
and borne-off progress. Ties broken by state key for determinism; optional RNG
can break residual ties.
"""
from __future__ import annotations

from random import Random

from ..encoding import blot_count, pip_count
from ..engine import Move, State, legal_successors


def heuristic_score(state: State, perspective: int) -> float:
    """Higher is better for ``perspective``."""
    if perspective not in (1, -1):
        raise ValueError("perspective must be 1 or -1")
    if state.winner == perspective:
        return 1_000_000.0
    if state.winner is not None:
        return -1_000_000.0

    my_i = 0 if perspective == 1 else 1
    opp_i = 1 - my_i
    my_off = state.off[my_i]
    opp_off = state.off[opp_i]
    my_bar = state.bar[my_i]
    opp_bar = state.bar[opp_i]
    my_pips = pip_count(state, perspective)
    opp_pips = pip_count(state, -perspective)
    my_blots = blot_count(state, perspective)
    opp_blots = blot_count(state, -perspective)

    # Prefer bearing off, pip race, hits (opp on bar), punish own bar/blots.
    return (
        40.0 * (my_off - opp_off)
        + 1.0 * (opp_pips - my_pips)
        + 25.0 * opp_bar
        - 30.0 * my_bar
        - 8.0 * my_blots
        + 3.0 * opp_blots
    )


class HeuristicAgent:
    name = "heuristic"

    def __init__(self, rng: Random | None = None) -> None:
        self._rng = rng

    def select(self, state: State, dice: tuple[int, int]) -> tuple[Move, ...]:
        successors = legal_successors(state, dice)
        if not successors:
            raise ValueError("no legal successors")
        mover = state.player
        best_score = None
        best: list[tuple[State, tuple[Move, ...]]] = []
        for nxt, moves in successors:
            score = heuristic_score(nxt, mover)
            if best_score is None or score > best_score:
                best_score = score
                best = [(nxt, moves)]
            elif score == best_score:
                best.append((nxt, moves))
        # Deterministic primary tie-break: state key; optional RNG among remaining.
        best.sort(key=lambda item: (item[0].points, item[0].bar, item[0].off, item[0].player))
        if self._rng is not None and len(best) > 1:
            _, moves = self._rng.choice(best)
            return moves
        return best[0][1]
