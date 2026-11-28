"""Tests for optional gnubg-nn reference adapter (skipped if unavailable)."""
from __future__ import annotations

import pytest

from tavla.engine import initial
from tavla.reference_gnubg import (
    compare_successors,
    reference_available,
    reference_status,
    to_gnubg_board,
)

pytestmark = pytest.mark.skipif(
    not reference_available(), reason="gnubg-nn not installed"
)


def test_reference_status_reports_moves() -> None:
    status = reference_status()
    assert status["available"]
    assert status["has_moves"]


def test_opening_board_matches_gnubg_id() -> None:
    import gnubg_nn as g  # type: ignore

    board = to_gnubg_board(initial(1))
    ref = g.board_from_position_id("4HPwATDgc/ABMA")
    assert list(board[0]) == list(ref[0])
    assert list(board[1]) == list(ref[1])


@pytest.mark.parametrize("dice", [(3, 1), (6, 5), (2, 2), (4, 1)])
def test_opening_successors_match_reference(dice: tuple[int, int]) -> None:
    for player in (1, -1):
        assert compare_successors(initial(player), dice) is None
