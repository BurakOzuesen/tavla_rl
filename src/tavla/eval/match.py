"""Seeded evaluation with paired side swaps (no training)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from random import Random
from typing import Any, Callable

from ..agents.base import Agent
from ..engine import State, initial, play_turn, result, roll

SelectFn = Callable[[State, tuple[int, int]], tuple]


@dataclass(frozen=True)
class GameRecord:
    winner: int
    multiplier: int
    turns: int
    first_player: int
    agent_plus: str
    agent_minus: str


@dataclass(frozen=True)
class EvalSummary:
    seed: int
    pairs: int
    games: int
    agent_a: str
    agent_b: str
    a_wins: int
    b_wins: int
    a_points: int
    b_points: int
    a_win_rate: float
    b_win_rate: float
    avg_turns: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def play_game(
    agent_plus: Agent,
    agent_minus: Agent,
    rng: Random,
    *,
    max_turns: int = 5000,
) -> GameRecord:
    """Play one game; ``agent_plus`` controls player +1, ``agent_minus`` controls -1."""
    while True:
        dice = roll(rng)
        if dice[0] != dice[1]:
            break
    first = 1 if dice[0] > dice[1] else -1
    state = initial(first)
    for turns in range(1, max_turns + 1):
        agent = agent_plus if state.player == 1 else agent_minus
        moves = agent.select(state, dice)
        state = play_turn(state, dice, moves)
        if state.winner is not None:
            winner, multiplier = result(state)
            return GameRecord(
                winner=winner,
                multiplier=multiplier,
                turns=turns,
                first_player=first,
                agent_plus=agent_plus.name,
                agent_minus=agent_minus.name,
            )
        dice = roll(rng)
    raise RuntimeError("turn limit exceeded")


def run_paired_eval(
    agent_a: Agent,
    agent_b: Agent,
    *,
    seed: int = 42,
    pairs: int = 50,
    max_turns: int = 5000,
) -> tuple[EvalSummary, tuple[GameRecord, ...]]:
    """Play ``pairs`` pairings; each pairing is two games with sides swapped.

    Both games in a pair share the same dice stream start derived from
    ``seed`` and pair index so opening entropy is comparable across the swap
    (independent RNG forks per game).
    """
    records: list[GameRecord] = []
    a_wins = b_wins = a_points = b_points = 0
    total_turns = 0

    for pair_index in range(pairs):
        for swap in (False, True):
            # Deterministic per (seed, pair, side); avoid hash() — not stable across processes.
            game_rng = Random(seed + 1_000_003 * pair_index + (1_000_033 if swap else 0))
            if not swap:
                plus, minus = agent_a, agent_b
                a_is_plus = True
            else:
                plus, minus = agent_b, agent_a
                a_is_plus = False
            record = play_game(plus, minus, game_rng, max_turns=max_turns)
            records.append(record)
            total_turns += record.turns
            # Map winner to A/B
            if record.winner == 1:
                winner_is_a = a_is_plus
            else:
                winner_is_a = not a_is_plus
            if winner_is_a:
                a_wins += 1
                a_points += record.multiplier
            else:
                b_wins += 1
                b_points += record.multiplier

    games = len(records)
    summary = EvalSummary(
        seed=seed,
        pairs=pairs,
        games=games,
        agent_a=agent_a.name,
        agent_b=agent_b.name,
        a_wins=a_wins,
        b_wins=b_wins,
        a_points=a_points,
        b_points=b_points,
        a_win_rate=a_wins / games if games else 0.0,
        b_win_rate=b_wins / games if games else 0.0,
        avg_turns=total_turns / games if games else 0.0,
    )
    return summary, tuple(records)
