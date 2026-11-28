"""Tests for player-relative encoding."""
from __future__ import annotations

from tavla.encoding import FEATURE_DIM, encode_state, pip_count, relative_index
from tavla.engine import initial

from helpers import position


def test_feature_dim() -> None:
    feats = encode_state(initial(1))
    assert len(feats) == FEATURE_DIM


def test_relative_index_mirror() -> None:
    assert relative_index(0, 1) == 0
    assert relative_index(23, 1) == 23
    assert relative_index(0, -1) == 23
    assert relative_index(23, -1) == 0


def test_initial_encoding_symmetric() -> None:
    a = encode_state(initial(1), perspective=1)
    b = encode_state(initial(-1), perspective=-1)
    # Same relative checker layout at start (side-to-move / perspective flags differ).
    assert a[:52] == b[:52]
    assert a[52] == 1.0 and b[52] == 1.0
    assert a[53] == 1.0 and b[53] == -1.0


def test_encode_side_to_move_flag() -> None:
    state = initial(1)
    assert encode_state(state, perspective=1)[52] == 1.0
    assert encode_state(state, perspective=-1)[52] == -1.0


def test_pip_count_initial() -> None:
    # Standard starting pip count is 167 per side.
    assert pip_count(initial(1), 1) == 167
    assert pip_count(initial(1), -1) == 167


def test_bearing_off_reduces_pips() -> None:
    state = position({0: 1}, off=(14, 0))
    assert pip_count(state, 1) == 1
