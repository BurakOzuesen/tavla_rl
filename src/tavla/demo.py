"""Seeded random-play demo sampling uniformly among unique successors."""
from __future__ import annotations

from random import Random

from .engine import initial, legal_successors, play_turn, result, roll


def main() -> None:
    rng = Random(42)
    while True:
        dice = roll(rng)
        if dice[0] != dice[1]:
            break
    state = initial(1 if dice[0] > dice[1] else -1)
    for turn in range(1, 10001):
        successors = legal_successors(state, dice)
        if not successors:
            raise RuntimeError(f"No successors on turn {turn} with dice {dice}")
        _, moves = rng.choice(successors)
        state = play_turn(state, dice, moves)
        if state.winner is not None:
            print(f"Winner: {result(state)}, turns: {turn}")
            return
        dice = roll(rng)
    raise RuntimeError("Turn limit reached")


if __name__ == "__main__":
    main()
