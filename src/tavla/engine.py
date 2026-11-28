"""Immutable backgammon engine (standard checker play, no cube).

Board encoding
--------------
- Points are zero-based indices ``0..23``. Point 1 is index 0; point 24 is index 23.
- The positive player (``player == 1``) moves from point 24 toward point 1
  (indices 23 -> 0). The negative player moves in the opposite direction.
- ``bar[0]`` / ``off[0]`` belong to the positive player; ``bar[1]`` / ``off[1]``
  to the negative player. ``BAR = -1``, ``OFF = -2``.
- ``legal_turns`` returns complete dice turns. A fully blocked roll is
  ``((),)``. A finished position returns ``()``.
- ``legal_successors`` returns unique post-turn states with one representative
  move sequence each (deterministic order).
"""
from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Iterator, Sequence

BAR, OFF = -1, -2

StateKey = tuple[tuple[int, ...], tuple[int, int], tuple[int, int], int]


class InvalidStateError(ValueError):
    """Raised when a ``State`` violates structural checker-play invariants."""


@dataclass(frozen=True)
class Move:
    source: int  # zero-based point, or BAR
    target: int  # zero-based point, or OFF
    die: int


@dataclass(frozen=True)
class State:
    points: tuple[int, ...]
    bar: tuple[int, int] = (0, 0)
    off: tuple[int, int] = (0, 0)
    player: int = 1

    @property
    def winner(self) -> int | None:
        return 1 if self.off[0] == 15 else -1 if self.off[1] == 15 else None


def validate_state(state: State) -> None:
    """Validate structural invariants. Not called inside move-generation recursion."""
    if not isinstance(state, State):
        raise InvalidStateError("state must be a State instance")
    if len(state.points) != 24:
        raise InvalidStateError(f"expected 24 points, got {len(state.points)}")
    if state.player not in (1, -1):
        raise InvalidStateError(f"player must be 1 or -1, got {state.player!r}")
    if any(type(value) is not int for value in state.points):
        raise InvalidStateError("point counts must be ints")
    if any(type(value) is not int for value in state.bar + state.off):
        raise InvalidStateError("bar/off counts must be ints")
    if any(value < 0 for value in state.bar + state.off):
        raise InvalidStateError("bar/off counts must be nonnegative")
    for index, sign in enumerate((1, -1)):
        on_board = sum(max(0, sign * value) for value in state.points)
        total = on_board + state.bar[index] + state.off[index]
        if total != 15:
            raise InvalidStateError(f"player {sign} has {total} checkers, expected 15")
    if state.off[0] == 15 and state.off[1] == 15:
        raise InvalidStateError("both players cannot have 15 checkers off")
    for value in state.points:
        if value > 15 or value < -15:
            raise InvalidStateError(f"point count out of range: {value}")


def initial(player: int = 1) -> State:
    points = [0] * 24
    for index, count in ((23, 2), (12, 5), (7, 3), (5, 5)):
        points[index] = count
        points[23 - index] = -count
    return State(tuple(points), player=player)


def roll(rng: Random) -> tuple[int, int]:
    return rng.randint(1, 6), rng.randint(1, 6)


def _single(state: State, die: int) -> Iterator[Move]:
    player = state.player
    bar_index = 0 if player == 1 else 1
    points = state.points
    if state.bar[bar_index]:
        sources = (BAR,)
        bearing = False
    else:
        sources = tuple(i for i, value in enumerate(points) if player * value > 0)
        home = range(6) if player == 1 else range(18, 24)
        bearing = all(index in home for index in sources)

    for source in sources:
        if source == BAR:
            target = 24 - die if player == 1 else die - 1
        else:
            target = source - player * die
        if 0 <= target < 24:
            if points[target] * player >= -1:
                yield Move(source, target, die)
        elif source != BAR and bearing:
            distance = source + 1 if player == 1 else 24 - source
            if die == distance:
                yield Move(source, OFF, die)
            elif die > distance:
                farther = False
                for index, value in enumerate(points):
                    if value * player > 0 and (index - source) * player > 0:
                        farther = True
                        break
                if not farther:
                    yield Move(source, OFF, die)


def _apply(state: State, move: Move) -> State:
    player = state.player
    bar_index = 0 if player == 1 else 1
    points = list(state.points)
    bar = list(state.bar)
    off = list(state.off)
    if move.source == BAR:
        bar[bar_index] -= 1
    else:
        points[move.source] -= player
    if move.target == OFF:
        off[bar_index] += 1
    else:
        if points[move.target] == -player:
            bar[1 - bar_index] += 1
            points[move.target] = 0
        points[move.target] += player
    return State(tuple(points), (bar[0], bar[1]), (off[0], off[1]), player)


def _end_turn(state: State) -> State:
    return State(
        state.points,
        state.bar,
        state.off,
        -state.player if state.winner is None else state.player,
    )


def _state_key(state: State) -> StateKey:
    return (state.points, state.bar, state.off, state.player)


def _validate_dice(dice: Sequence[int]) -> tuple[int, int]:
    if len(dice) != 2 or any(type(die) is not int or not 1 <= die <= 6 for die in dice):
        raise ValueError("Expected two dice in 1..6")
    return int(dice[0]), int(dice[1])


def _enumerate_scored_turns(
    state: State, dice: tuple[int, int]
) -> list[tuple[tuple[Move, ...], int, State]]:
    """Return ``(path, usage_score, state_after_moves)`` before player swap."""
    remaining = (dice[0], dice[0], dice[0], dice[0]) if dice[0] == dice[1] else (dice[0], dice[1])
    out: list[tuple[tuple[Move, ...], int, State]] = []

    def visit(current: State, left: tuple[int, ...], path: tuple[Move, ...]) -> None:
        if current.winner is not None:
            out.append((path, len(path) + len(left), current))
            return
        extended = False
        for die in sorted(set(left)):
            rest_list = list(left)
            rest_list.remove(die)
            rest = tuple(rest_list)
            for move in _single(current, die):
                extended = True
                visit(_apply(current, move), rest, path + (move,))
        if not extended:
            out.append((path, len(path), current))

    visit(state, remaining, ())
    return out


def _select_legal(
    scored: list[tuple[tuple[Move, ...], int, State]], dice: tuple[int, int]
) -> list[tuple[tuple[Move, ...], State]]:
    if not scored:
        return []
    best = max(score for _, score, _ in scored)
    chosen = [(path, mid) for path, score, mid in scored if score == best]
    if chosen and max(len(path) for path, _ in chosen) == 1 and dice[0] != dice[1]:
        high = max(path[0].die for path, _ in chosen)
        chosen = [(path, mid) for path, mid in chosen if path[0].die == high]
    uniq: dict[tuple[Move, ...], State] = {}
    for path, mid in chosen:
        if path not in uniq:
            uniq[path] = mid
    return [(path, mid) for path, mid in uniq.items()]


def _legal_paths(
    state: State, dice: tuple[int, int]
) -> list[tuple[tuple[Move, ...], State]]:
    # Explore non-doubles in ascending die order for deterministic path sequences.
    search = dice if dice[0] == dice[1] else (min(dice), max(dice))
    return _select_legal(_enumerate_scored_turns(state, search), dice)


def legal_turns(state: State, dice: Sequence[int]) -> tuple[tuple[Move, ...], ...]:
    """Enumerate complete legal turns, enforcing maximum dice and higher-die rule."""
    dice_t = _validate_dice(dice)
    if state.winner is not None:
        return ()
    return tuple(path for path, _ in _legal_paths(state, dice_t))


def legal_successors(
    state: State, dice: Sequence[int]
) -> tuple[tuple[State, tuple[Move, ...]], ...]:
    """Return unique successor states with one representative legal move sequence.

    Dedupes by final ``(points, bar, off, player)`` after the turn (including the
    player swap, or unchanged player on a terminal win). Ordering is deterministic
    by state key. Does not call ``play_turn`` (avoids re-validating move lists).
    """
    dice_t = _validate_dice(dice)
    if state.winner is not None:
        return ()
    by_key: dict[StateKey, tuple[State, tuple[Move, ...]]] = {}
    for path, mid in _legal_paths(state, dice_t):
        final = _end_turn(mid)
        key = _state_key(final)
        if key not in by_key:
            by_key[key] = (final, path)
    return tuple(by_key[key] for key in sorted(by_key))


def play_turn(state: State, dice: Sequence[int], moves: Sequence[Move]) -> State:
    moves_t = tuple(moves)
    if moves_t not in legal_turns(state, dice):
        raise ValueError("Illegal turn")
    for move in moves_t:
        state = _apply(state, move)
    return _end_turn(state)


def result(state: State) -> tuple[int, int]:
    """Return ``(winner, multiplier)`` with multiplier 1/2/3 for single/gammon/backgammon."""
    winner = state.winner
    if winner is None:
        raise ValueError("Game not finished")
    loser = 1 if winner == 1 else 0
    if state.off[loser]:
        return winner, 1
    home = range(6) if winner == 1 else range(18, 24)
    backgammon = state.bar[loser] or any(state.points[index] * winner < 0 for index in home)
    return winner, 3 if backgammon else 2
