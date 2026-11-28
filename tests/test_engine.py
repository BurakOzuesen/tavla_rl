"""Regression tests for standard backgammon checker-play rules."""
from __future__ import annotations

from random import Random

import pytest

from tavla.engine import (
    BAR,
    OFF,
    Move,
    State,
    initial,
    legal_turns,
    play_turn,
    result,
    roll,
    validate_state,
)

from helpers import position


def checker_counts_ok(state: State) -> bool:
    try:
        validate_state(state)
    except Exception:
        return False
    return True


# --- existing smoke coverage ---

def test_initial() -> None:
    state = initial()
    validate_state(state)
    assert sum(max(0, value) for value in state.points) == 15
    assert sum(max(0, -value) for value in state.points) == 15
    assert all(len(turn) == 2 for turn in legal_turns(state, (3, 5)))


def test_bar_hit() -> None:
    state = position({23: -1, 22: -2}, bar=(1, 0), off=(14, 12))
    turns = legal_turns(state, (1, 2))
    assert all(turn[0] == Move(BAR, 23, 1) for turn in turns)
    nxt = play_turn(state, (1, 2), turns[0])
    assert nxt.bar == (0, 1)
    validate_state(nxt)


def test_blocked_pass() -> None:
    state = position({23: -2, 22: -2}, bar=(1, 0), off=(14, 11))
    assert legal_turns(state, (1, 2)) == ((),)
    assert play_turn(state, (1, 2), ()).player == -1


def test_high_die() -> None:
    state = position({0: 1, 23: -15}, off=(14, 0))
    assert legal_turns(state, (1, 6)) == ((Move(0, OFF, 6),),)


def test_doubles() -> None:
    assert all(len(turn) == 4 for turn in legal_turns(initial(), (2, 2)))


def test_overshoot() -> None:
    state = position({0: 1, 3: 1, 23: -15}, off=(13, 0))
    assert all(turn[0].source == 3 for turn in legal_turns(state, (5, 6)))


def test_illegal() -> None:
    with pytest.raises(ValueError):
        play_turn(initial(), (1, 2), ())


def test_random_games() -> None:
    rng = Random(42)
    for _ in range(10):
        state = initial()
        for _ in range(2000):
            dice = roll(rng)
            state = play_turn(state, dice, rng.choice(legal_turns(state, dice)))
            assert checker_counts_ok(state)
            if state.winner is not None:
                break
        assert state.winner is not None


# --- both player directions ---

def test_initial_symmetric() -> None:
    state = initial()
    for index in range(24):
        assert state.points[index] == -state.points[23 - index]


def test_negative_player_moves_toward_higher_indices() -> None:
    state = position({0: -1}, off=(0, 14), player=-1)
    turns = legal_turns(state, (2, 3))
    assert turns
    assert all(move.target == move.source + move.die for turn in turns for move in turn)


def test_positive_player_moves_toward_lower_indices() -> None:
    state = position({23: 1}, off=(14, 0), player=1)
    turns = legal_turns(state, (2, 3))
    assert turns
    assert all(move.target == move.source - move.die for turn in turns for move in turn)


# --- bar entry ---

def test_bar_entry_mandatory_before_other_moves() -> None:
    state = position({10: 1}, bar=(1, 0), off=(13, 0))
    turns = legal_turns(state, (1, 2))
    assert turns
    assert all(turn[0].source == BAR for turn in turns)


def test_negative_bar_entry_and_hit() -> None:
    state = position({0: 1, 1: 2}, bar=(0, 1), off=(12, 14), player=-1)
    turns = legal_turns(state, (1, 2))
    assert turns
    assert all(turn[0] == Move(BAR, 0, 1) for turn in turns)
    nxt = play_turn(state, (1, 2), turns[0])
    assert nxt.bar == (1, 0)
    assert nxt.points[0] == 0
    assert nxt.points[2] == -1


def test_negative_bar_blocked_pass() -> None:
    state = position({0: 2, 1: 2}, bar=(0, 1), off=(11, 14), player=-1)
    assert legal_turns(state, (1, 2)) == ((),)


def test_two_checkers_on_bar_use_both_dice() -> None:
    state = position({12: -2}, bar=(2, 0), off=(13, 13))
    turns = legal_turns(state, (1, 2))
    assert len(turns) == 2
    assert all(len(turn) == 2 and all(move.source == BAR for move in turn) for turn in turns)


def test_bar_entry_higher_die_when_only_one_enter_playable() -> None:
    state = position(
        {22: -2, 21: -2, 20: -2, 19: -2, 17: -2, 16: -2},
        bar=(1, 0),
        off=(14, 3),
    )
    assert legal_turns(state, (1, 6)) == ((Move(BAR, 18, 6),),)


# --- hitting ---

def test_hit_sends_blot_to_bar() -> None:
    state = position({5: 1, 3: -1}, off=(14, 14))
    turns = legal_turns(state, (2, 1))
    hit_turns = [turn for turn in turns if any(move.target == 3 for move in turn)]
    assert hit_turns
    nxt = play_turn(state, (2, 1), hit_turns[0])
    assert nxt.bar[1] == 1
    assert sum(1 for value in nxt.points if value > 0) >= 1


def test_cannot_land_on_made_point() -> None:
    state = position({5: 1, 3: -2}, off=(14, 13))
    turns = legal_turns(state, (2, 4))
    assert all(move.target != 3 for turn in turns for move in turn)


# --- doubles ---

def test_doubles_play_four_moves_when_possible() -> None:
    state = position({23: 4, 11: -15}, off=(11, 0))
    turns = legal_turns(state, (1, 1))
    assert turns
    assert all(len(turn) == 4 for turn in turns)


def test_doubles_play_as_many_as_possible() -> None:
    state = position(
        {22: -2, 21: -2, 20: -2, 19: -2},
        bar=(2, 0),
        off=(13, 7),
    )
    turns = legal_turns(state, (1, 1))
    assert turns
    assert all(len(turn) == 2 for turn in turns)
    assert all(move.source == BAR and move.die == 1 for turn in turns for move in turn)


# --- mandatory dice usage ---

def test_must_use_both_dice_when_possible() -> None:
    state = position({11: 1, 23: -2}, off=(14, 13))
    turns = legal_turns(state, (6, 1))
    assert turns
    assert all(len(turn) == 2 for turn in turns)


def test_blocked_turn_is_empty_tuple() -> None:
    state = position({23: -2, 22: -2, 21: -2, 20: -2, 19: -2, 18: -2}, bar=(1, 0), off=(14, 3))
    assert legal_turns(state, (3, 5)) == ((),)


# --- higher-die priority ---

def test_higher_die_when_either_but_not_both() -> None:
    state = position(
        {7: 1, 0: 7, 3: 6, 23: 1, 22: -2, 21: -2, 20: -2, 19: -2, 18: -2, 17: -2},
        off=(0, 3),
    )
    turns = legal_turns(state, (6, 4))
    assert turns
    assert all(len(turn) == 1 and turn[0].die == 6 for turn in turns)


def test_negative_higher_die_bearing_off() -> None:
    state = position({23: -1}, off=(0, 14), player=-1)
    assert legal_turns(state, (1, 6)) == ((Move(23, OFF, 6),),)


# --- bearing off ---

def test_cannot_bear_off_until_all_in_home() -> None:
    state = position({5: 1, 7: 1}, off=(13, 0))
    turns = legal_turns(state, (6, 1))
    assert all(move.target != OFF for turn in turns for move in turn)


def test_cannot_bear_off_while_on_bar() -> None:
    state = position({0: 14}, bar=(1, 0), off=(0, 0))
    turns = legal_turns(state, (1, 2))
    assert turns
    assert all(turn[0].source == BAR for turn in turns)
    assert all(move.target != OFF for turn in turns for move in turn)


def test_bear_off_exact() -> None:
    state = position({5: 1, 3: 1}, off=(13, 0))
    turns = legal_turns(state, (6, 4))
    assert any(Move(5, OFF, 6) in turn and Move(3, OFF, 4) in turn for turn in turns)


def test_winning_bear_off_may_leave_unused_die() -> None:
    state = position({3: 1}, off=(14, 0))
    turns = legal_turns(state, (4, 2))
    assert (Move(3, OFF, 4),) in turns
    assert (Move(3, 1, 2), Move(1, OFF, 4)) in turns


def test_bear_off_overshoot_only_from_highest() -> None:
    state = position({3: 1, 0: 1}, off=(13, 0))
    turns = legal_turns(state, (6, 5))
    first_sources = {turn[0].source for turn in turns}
    assert first_sources == {3}


def test_negative_bear_off_overshoot() -> None:
    state = position({20: -1, 23: -1}, off=(0, 13), player=-1)
    turns = legal_turns(state, (5, 6))
    assert turns
    assert all(len(turn) == 2 for turn in turns)
    assert all(turn[0].source == 20 for turn in turns)


def test_may_move_inside_home_instead_of_bearing_off() -> None:
    state = position({5: 1, 1: 1}, off=(13, 0))
    turns = legal_turns(state, (2, 1))
    assert any(all(move.target != OFF for move in turn) for turn in turns)
    assert any(any(move.target == OFF for move in turn) for turn in turns)


# --- terminal states ---

def test_winner_single_gammon_backgammon() -> None:
    single = State(tuple([-1] + [0] * 23), (0, 0), (15, 14), 1)
    validate_state(single)
    assert result(single) == (1, 1)

    gammon = State(tuple([0] * 12 + [-15] + [0] * 11), (0, 0), (15, 0), 1)
    validate_state(gammon)
    assert result(gammon) == (1, 2)

    backgammon_home = State(tuple([-15] + [0] * 23), (0, 0), (15, 0), 1)
    validate_state(backgammon_home)
    assert result(backgammon_home) == (1, 3)

    points = [0] * 24
    points[12] = -14
    backgammon_bar = State(tuple(points), (0, 1), (15, 0), 1)
    validate_state(backgammon_bar)
    assert result(backgammon_bar) == (1, 3)


def test_negative_player_win_and_result() -> None:
    state = position({23: -1}, off=(0, 14), player=-1)
    turns = legal_turns(state, (1, 2))
    nxt = play_turn(state, (1, 2), turns[0])
    assert nxt.winner == -1
    assert nxt.player == -1
    assert result(nxt)[0] == -1


def test_win_mid_turn_leaves_unused_dice() -> None:
    state = position({0: 1}, off=(14, 0))
    turns = legal_turns(state, (1, 1))
    assert turns == ((Move(0, OFF, 1),),)
    nxt = play_turn(state, (1, 1), turns[0])
    assert nxt.winner == 1
    assert nxt.off == (15, 0)


def test_finished_game_has_no_legal_turns() -> None:
    state = State(tuple([-15] + [0] * 23), (0, 0), (15, 0), 1)
    validate_state(state)
    assert state.winner == 1
    assert legal_turns(state, (1, 2)) == ()


def test_result_rejects_unfinished() -> None:
    with pytest.raises(ValueError):
        result(initial())


def test_state_is_immutable() -> None:
    state = initial()
    points = state.points
    turns = legal_turns(state, (3, 5))
    nxt = play_turn(state, (3, 5), turns[0])
    assert state.points is points
    assert state.player == 1
    assert nxt is not state
    with pytest.raises(Exception):
        state.player = -1  # type: ignore[misc]


def test_invalid_dice_rejected() -> None:
    with pytest.raises(ValueError):
        legal_turns(initial(), (0, 5))
    with pytest.raises(ValueError):
        legal_turns(initial(), (1, 7))
    with pytest.raises(ValueError):
        legal_turns(initial(), (1,))  # type: ignore[arg-type]


def test_random_games_both_starters() -> None:
    rng = Random(0)
    for starter in (1, -1):
        for _ in range(20):
            state = initial(starter)
            for _ in range(3000):
                dice = roll(rng)
                state = play_turn(state, dice, rng.choice(legal_turns(state, dice)))
                assert checker_counts_ok(state)
                if state.winner is not None:
                    break
            assert state.winner is not None
            winner, multiplier = result(state)
            assert winner == state.winner
            assert multiplier in (1, 2, 3)
