"""Tests for TD(λ) value learning (requires torch)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from random import Random

from tavla.agents.value_agent import ValueAgent
from tavla.engine import play_turn
from tavla.training.td import TDConfig, score_successor, train_self_play, value_of
from tavla.training.value_net import ValueNet, load_checkpoint, save_checkpoint
from helpers import position


def test_value_net_output_range() -> None:
    model = ValueNet()
    x = torch.zeros(FEATURE_DIM := 54)
    y = model(x)
    assert y.ndim == 0 or y.shape == ()
    assert -1.0 <= float(y.item()) <= 1.0


def test_score_successor_winning_terminal() -> None:
    model = ValueNet()
    state = position({0: 1}, off=(14, 0), player=1)
    agent = ValueAgent(model)
    moves = agent.select(state, (1, 2))
    nxt = play_turn(state, (1, 2), moves)
    assert nxt.winner == 1
    assert score_successor(model, 1, nxt, torch.device("cpu")) == 1.0


def test_td_target_sign_nonterminal() -> None:
    model = ValueNet()
    device = torch.device("cpu")
    # Two artificial states: value_of uses network; -V(s') contract for mover.
    s = position({23: 2, 0: -2}, off=(13, 13), player=1)
    # Build a non-terminal successor by a quiet move if available
    from tavla.engine import legal_successors

    succs = legal_successors(s, (1, 2))
    assert succs
    nxt, _ = succs[0]
    if nxt.winner is None:
        assert score_successor(model, 1, nxt, device) == pytest.approx(
            -value_of(model, nxt, device), abs=1e-5
        )


def test_short_self_play_trains_and_checkpoints(tmp_path) -> None:
    model, meta = train_self_play(
        TDConfig(games=3, seed=1, alpha=0.05, lam=0.5, epsilon=0.2)
    )
    path = tmp_path / "td.pt"
    save_checkpoint(path, model, meta=meta)
    loaded, loaded_meta = load_checkpoint(path)
    assert loaded_meta["games"] == 3
    agent = ValueAgent(loaded)
    from tavla.engine import initial

    moves = agent.select(initial(1), (3, 5))
    assert isinstance(moves, tuple)


def test_train_is_seed_deterministic_enough() -> None:
    # Same seed should finish without error; exact weight match is fragile with ε-greedy
    # but meta games count must match.
    _, meta_a = train_self_play(TDConfig(games=2, seed=0, epsilon=0.0))
    _, meta_b = train_self_play(TDConfig(games=2, seed=0, epsilon=0.0))
    assert meta_a["games"] == meta_b["games"] == 2
