"""Tests for standalone state validation."""
from __future__ import annotations

import pytest

from tavla.engine import InvalidStateError, State, initial, validate_state

from helpers import position


def test_initial_state_valid() -> None:
    validate_state(initial())


def test_valid_custom_position() -> None:
    validate_state(position({0: 2, 23: -2}, off=(13, 13)))


def test_rejects_wrong_point_count() -> None:
    with pytest.raises(InvalidStateError, match="24 points"):
        validate_state(State((0,) * 23, player=1))


def test_rejects_invalid_player() -> None:
    with pytest.raises(InvalidStateError, match="player"):
        validate_state(State((0,) * 24, player=0))


def test_rejects_negative_bar() -> None:
    with pytest.raises(InvalidStateError, match="nonnegative"):
        validate_state(State((0,) * 24, bar=(-1, 0), off=(15, 15), player=1))


def test_rejects_checker_count() -> None:
    with pytest.raises(InvalidStateError, match="checkers"):
        validate_state(State((1,) + (0,) * 23, player=1))


def test_rejects_simultaneous_winners() -> None:
    with pytest.raises(InvalidStateError, match="both players"):
        validate_state(State((0,) * 24, off=(15, 15), player=1))


def test_rejects_non_int_point() -> None:
    with pytest.raises(InvalidStateError, match="ints"):
        validate_state(State((1.0,) + (0,) * 23, off=(14, 15), player=1))  # type: ignore[arg-type]
