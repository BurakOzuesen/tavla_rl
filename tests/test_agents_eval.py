"""Tests for agents and paired evaluation."""
from __future__ import annotations

from random import Random

from tavla.agents import HeuristicAgent, RandomAgent
from tavla.agents.heuristic import heuristic_score
from tavla.engine import initial, legal_successors, play_turn, roll
from tavla.eval import play_game, run_paired_eval


def test_random_selects_legal_moves() -> None:
    rng = Random(0)
    agent = RandomAgent(rng)
    state = initial(1)
    dice = (3, 5)
    moves = agent.select(state, dice)
    assert moves in {m for _, m in legal_successors(state, dice)}
    play_turn(state, dice, moves)


def test_heuristic_prefers_bearing_off_win() -> None:
    from helpers import position

    state = position({0: 1}, off=(14, 0), player=1)
    agent = HeuristicAgent()
    moves = agent.select(state, (1, 2))
    nxt = play_turn(state, (1, 2), moves)
    assert nxt.winner == 1


def test_heuristic_score_terminal() -> None:
    from helpers import position

    win = position({0: 1}, off=(14, 0))
    win = play_turn(win, (1, 1), HeuristicAgent().select(win, (1, 1)))
    assert heuristic_score(win, 1) > 0
    assert heuristic_score(win, -1) < 0


def test_paired_eval_completes_and_balances_games() -> None:
    summary, records = run_paired_eval(
        HeuristicAgent(Random(1)),
        RandomAgent(Random(2)),
        seed=7,
        pairs=5,
    )
    assert summary.games == 10
    assert summary.a_wins + summary.b_wins == 10
    assert len(records) == 10
    assert summary.avg_turns > 0


def test_eval_deterministic_for_seed() -> None:
    a = run_paired_eval(HeuristicAgent(), RandomAgent(Random(0)), seed=99, pairs=3)[0]
    b = run_paired_eval(HeuristicAgent(), RandomAgent(Random(0)), seed=99, pairs=3)[0]
    assert a == b


def test_play_game_smoke() -> None:
    record = play_game(RandomAgent(Random(3)), RandomAgent(Random(4)), Random(5))
    assert record.winner in (1, -1)
    assert record.multiplier in (1, 2, 3)
