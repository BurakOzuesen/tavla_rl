"""Reproducible backgammon engine benchmark (fixed seeds, warm-up, perf_counter)."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tavla.engine import Move, State, initial, legal_turns, play_turn, roll  # noqa: E402

try:
    from tavla.engine import legal_successors  # noqa: E402
except ImportError:  # baseline before successors API exists
    legal_successors = None  # type: ignore[misc, assignment]

try:
    from tavla.engine import _apply as apply_move  # noqa: E402
except ImportError:
    apply_move = None  # type: ignore[misc, assignment]


@dataclass(frozen=True)
class BenchConfig:
    label: str
    seed: int = 42
    warmup_games: int = 3
    measure_games: int = 30
    position_sample_games: int = 15
    max_turns: int = 3000


def _unique_key(state: State) -> tuple[Any, ...]:
    return (state.points, state.bar, state.off, state.player)


def _apply_turn_no_validate(state: State, moves: Sequence[Move]) -> State:
    """Apply a known-legal turn without re-enumerating legal_turns (timing hygiene)."""
    if apply_move is not None:
        nxt = state
        for move in moves:
            nxt = apply_move(nxt, move)
        return State(
            nxt.points,
            nxt.bar,
            nxt.off,
            -nxt.player if nxt.winner is None else nxt.player,
        )
    return play_turn(state, (1, 2), moves)  # pragma: no cover - fallback unused in-repo


def collect_reachable_positions(seed: int, games: int, max_turns: int) -> list[tuple[State, tuple[int, int]]]:
    """Collect (state, dice) pairs from seeded random games (pre-move positions)."""
    rng = Random(seed)
    samples: list[tuple[State, tuple[int, int]]] = []
    for _ in range(games):
        while True:
            dice = roll(rng)
            if dice[0] != dice[1]:
                break
        state = initial(1 if dice[0] > dice[1] else -1)
        for _ in range(max_turns):
            samples.append((state, dice))
            turns = legal_turns(state, dice)
            if not turns:
                break
            state = play_turn(state, dice, rng.choice(turns))
            if state.winner is not None:
                break
            dice = roll(rng)
    return samples


def measure_generation(samples: Sequence[tuple[State, tuple[int, int]]]) -> dict[str, float]:
    for state, dice in samples[: min(32, len(samples))]:
        legal_turns(state, dice)

    total_sequences = 0
    t0 = time.perf_counter()
    cached_turns: list[tuple[tuple[Move, ...], ...]] = []
    for state, dice in samples:
        turns = legal_turns(state, dice)
        cached_turns.append(turns)
        total_sequences += len(turns)
    gen_elapsed = time.perf_counter() - t0

    total_unique = 0
    t1 = time.perf_counter()
    for (state, _dice), turns in zip(samples, cached_turns):
        keys = {_unique_key(_apply_turn_no_validate(state, moves)) for moves in turns}
        total_unique += len(keys)
    uniq_elapsed = time.perf_counter() - t1

    n = len(samples) or 1
    avg_seq = total_sequences / n
    avg_unique = total_unique / n
    dup_ratio = 0.0 if total_sequences == 0 else 1.0 - (total_unique / total_sequences)
    return {
        "positions": float(n),
        "legal_turn_generation_seconds": gen_elapsed,
        "unique_counting_seconds": uniq_elapsed,
        "avg_legal_move_sequences": avg_seq,
        "avg_unique_successor_positions": avg_unique,
        "duplicate_successor_ratio": dup_ratio,
        "turns_per_second": n / gen_elapsed if gen_elapsed > 0 else 0.0,
    }


def measure_generation_successors(samples: Sequence[tuple[State, tuple[int, int]]]) -> dict[str, float] | None:
    if legal_successors is None:
        return None
    for state, dice in samples[: min(32, len(samples))]:
        legal_successors(state, dice)
    total_unique = 0
    t0 = time.perf_counter()
    for state, dice in samples:
        succs = legal_successors(state, dice)
        total_unique += len(succs)
    elapsed = time.perf_counter() - t0
    n = len(samples) or 1
    return {
        "positions": float(n),
        "legal_successor_generation_seconds": elapsed,
        "avg_unique_successor_positions": total_unique / n,
        "successor_turns_per_second": n / elapsed if elapsed > 0 else 0.0,
    }


def play_games(seed: int, games: int, max_turns: int, chooser: Callable) -> dict[str, float]:
    rng = Random(seed)
    completed = 0
    total_turns = 0
    t0 = time.perf_counter()
    for _ in range(games):
        while True:
            dice = roll(rng)
            if dice[0] != dice[1]:
                break
        state = initial(1 if dice[0] > dice[1] else -1)
        turns_played = 0
        for _ in range(max_turns):
            options = chooser(state, dice, rng)
            if options is None:
                break
            state = play_turn(state, dice, options)
            turns_played += 1
            if state.winner is not None:
                completed += 1
                total_turns += turns_played
                break
            dice = roll(rng)
    elapsed = time.perf_counter() - t0
    return {
        "games": float(games),
        "completed_games": float(completed),
        "game_play_seconds": elapsed,
        "games_per_second": completed / elapsed if elapsed > 0 else 0.0,
        "avg_turns_per_completed_game": (total_turns / completed) if completed else 0.0,
    }


def choose_from_turns(state: State, dice: tuple[int, int], rng: Random):
    turns = legal_turns(state, dice)
    return rng.choice(turns) if turns else None


def choose_from_successors(state: State, dice: tuple[int, int], rng: Random):
    if legal_successors is None:
        return choose_from_turns(state, dice, rng)
    succs = legal_successors(state, dice)
    if not succs:
        return None
    _, moves = rng.choice(list(succs))
    return moves


def run_benchmark(config: BenchConfig) -> dict[str, Any]:
    wall0 = time.perf_counter()
    play_games(config.seed ^ 0xABCDEF, config.warmup_games, config.max_turns, choose_from_turns)

    samples = collect_reachable_positions(
        config.seed, config.position_sample_games, config.max_turns
    )
    gen = measure_generation(samples)
    gen_succ = measure_generation_successors(samples)
    play_turns = play_games(config.seed + 1, config.measure_games, config.max_turns, choose_from_turns)
    play_succ = (
        play_games(config.seed + 1, config.measure_games, config.max_turns, choose_from_successors)
        if legal_successors is not None
        else None
    )

    wall = time.perf_counter() - wall0
    return {
        "label": config.label,
        "config": asdict(config),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "machine": platform.machine(),
        },
        "generation_via_legal_turns": gen,
        "generation_via_legal_successors": gen_succ,
        "play_via_legal_turns": play_turns,
        "play_via_legal_successors": play_succ,
        "total_execution_seconds": wall,
        "sample_position_count": len(samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="benchmark")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-games", type=int, default=3)
    parser.add_argument("--measure-games", type=int, default=30)
    parser.add_argument("--position-sample-games", type=int, default=15)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "benchmark.json",
    )
    args = parser.parse_args()
    config = BenchConfig(
        label=args.label,
        seed=args.seed,
        warmup_games=args.warmup_games,
        measure_games=args.measure_games,
        position_sample_games=args.position_sample_games,
    )
    result = run_benchmark(config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
