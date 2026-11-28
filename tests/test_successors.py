"""Property and regression tests for unique successor generation."""
from __future__ import annotations

from random import Random

import pytest

from tavla.engine import (
    BAR,
    Move,
    State,
    initial,
    legal_successors,
    legal_turns,
    play_turn,
    roll,
    validate_state,
)

from helpers import position


def _key(state: State) -> tuple:
    return (state.points, state.bar, state.off, state.player)


def _successors_via_turns(state: State, dice: tuple[int, int]) -> set[tuple]:
    # Apply without re-running legal_turns inside play_turn (O(n²) → O(n)).
    from tavla.engine import _apply, _end_turn

    keys: set[tuple] = set()
    for moves in legal_turns(state, dice):
        mid = state
        for move in moves:
            mid = _apply(mid, move)
        keys.add(_key(_end_turn(mid)))
    return keys


def test_successor_uniqueness() -> None:
    state = initial()
    succs = legal_successors(state, (3, 5))
    keys = [_key(s) for s, _ in succs]
    assert len(keys) == len(set(keys))


def test_successor_completeness_matches_play_turn() -> None:
    state = initial()
    dice = (4, 2)
    via_succ = {_key(s) for s, _ in legal_successors(state, dice)}
    via_turns = _successors_via_turns(state, dice)
    assert via_succ == via_turns


def test_representative_moves_are_legal() -> None:
    state = initial()
    dice = (6, 1)
    for nxt, moves in legal_successors(state, dice):
        assert play_turn(state, dice, moves) == nxt


def test_dice_order_invariance() -> None:
    samples = []
    rng = Random(7)
    state = initial(1)
    dice = (3, 5)
    for _ in range(30):
        samples.append(state)
        turns = legal_turns(state, dice)
        state = play_turn(state, dice, rng.choice(turns))
        if state.winner is not None:
            break
        dice = roll(rng)
    for pos in samples:
        if pos.winner is not None:
            continue
        for a, b in ((2, 5), (6, 1), (3, 3), (4, 6)):
            d1, d2 = (a, b), (b, a)
            k1 = {_key(s) for s, _ in legal_successors(pos, d1)}
            k2 = {_key(s) for s, _ in legal_successors(pos, d2)}
            assert k1 == k2
            assert k1 == _successors_via_turns(pos, d1)


def test_deterministic_successor_ordering() -> None:
    state = initial()
    a = legal_successors(state, (5, 3))
    b = legal_successors(state, (5, 3))
    assert a == b
    keys = [_key(s) for s, _ in a]
    assert keys == sorted(keys)


def test_blocked_turn_successor() -> None:
    state = position({23: -2, 22: -2}, bar=(1, 0), off=(14, 11))
    succs = legal_successors(state, (1, 2))
    assert len(succs) == 1
    nxt, moves = succs[0]
    assert moves == ()
    assert nxt.player == -1
    assert nxt.bar == state.bar


def test_terminal_no_successors() -> None:
    state = State(tuple([-15] + [0] * 23), (0, 0), (15, 0), 1)
    validate_state(state)
    assert legal_successors(state, (1, 2)) == ()


def test_mid_turn_win_successor() -> None:
    state = position({0: 1}, off=(14, 0))
    succs = legal_successors(state, (1, 1))
    assert len(succs) == 1
    nxt, moves = succs[0]
    assert nxt.winner == 1
    assert moves == (Move(0, -2, 1),)


def test_bar_entry_successors() -> None:
    state = position({10: 1}, bar=(1, 0), off=(13, 0))
    succs = legal_successors(state, (1, 2))
    assert succs
    assert all(moves[0].source == BAR for _, moves in succs)


def test_both_player_directions_reachable() -> None:
    rng = Random(99)
    seen = {1: 0, -1: 0}
    for starter in (1, -1):
        state = initial(starter)
        for _ in range(5):
            dice = roll(rng)
            succs = legal_successors(state, dice)
            assert {_key(s) for s, _ in succs} == _successors_via_turns(state, dice)
            _, moves = rng.choice(succs)
            state = play_turn(state, dice, moves)
            seen[state.player if state.winner is None else state.winner] += 1
            if state.winner is not None:
                break
    assert seen[1] and seen[-1]


def test_board_reflection_symmetry() -> None:
    def reflect(state: State) -> State:
        points = tuple(-state.points[23 - i] for i in range(24))
        return State(points, (state.bar[1], state.bar[0]), (state.off[1], state.off[0]), -state.player)

    rng = Random(123)
    state = initial(1)
    for _ in range(25):
        dice = roll(rng)
        local = {_key(s) for s, _ in legal_successors(state, dice)}
        mirrored_state = reflect(state)
        mirrored = {_key(reflect(s)) for s, _ in legal_successors(mirrored_state, dice)}
        assert local == mirrored
        _, moves = rng.choice(legal_successors(state, dice))
        state = play_turn(state, dice, moves)
        if state.winner is not None:
            break


def test_seeded_games_successor_equivalence() -> None:
    rng = Random(42)
    pairs = 0
    for _ in range(8):
        while True:
            dice = roll(rng)
            if dice[0] != dice[1]:
                break
        state = initial(1 if dice[0] > dice[1] else -1)
        for _ in range(3000):
            via_succ = {_key(s) for s, _ in legal_successors(state, dice)}
            via_turns = _successors_via_turns(state, dice)
            assert via_succ == via_turns
            pairs += 1
            turns = legal_turns(state, dice)
            state = play_turn(state, dice, rng.choice(turns))
            if state.winner is not None:
                break
            dice = roll(rng)
    assert pairs > 400


def test_checker_conservation_on_successors() -> None:
    state = initial()
    for nxt, _ in legal_successors(state, (2, 2)):
        validate_state(nxt)
