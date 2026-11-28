"""Compare local unique successors to optional gnubg-nn reference keys.

Compares resulting *positions* (not move sequences). Writes JSON report with
mismatches. Does not invent agreement — reports actual counts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tavla.engine import initial, legal_successors, play_turn, roll  # noqa: E402
from tavla.reference_gnubg import (  # noqa: E402
    compare_successors,
    from_gnubg_board,
    reference_available,
    reference_status,
    to_gnubg_board,
)


def opening_self_check() -> dict:
    """Adapter must agree on the initial position for common rolls."""
    import gnubg_nn as g  # type: ignore

    results = []
    for player in (1, -1):
        state = initial(player)
        for dice in ((3, 1), (6, 5), (2, 2), (4, 1), (5, 3)):
            mismatch = compare_successors(state, dice, seed=None)
            # Also state-set compare via key decode
            ours = {
                (n.points, n.bar, n.off, n.player) for n, _ in legal_successors(state, dice)
            }
            refs = {
                (
                    from_gnubg_board(g.board_from_position_key(k), -player).points,
                    from_gnubg_board(g.board_from_position_key(k), -player).bar,
                    from_gnubg_board(g.board_from_position_key(k), -player).off,
                    from_gnubg_board(g.board_from_position_key(k), -player).player,
                )
                for k in g.moves(to_gnubg_board(state), dice[0], dice[1])
            }
            results.append(
                {
                    "player": player,
                    "dice": dice,
                    "keys_equal": mismatch is None,
                    "states_equal": ours == refs,
                    "n_local": len(ours),
                    "n_reference": len(refs),
                }
            )
    return {
        "all_keys_equal": all(r["keys_equal"] for r in results),
        "all_states_equal": all(r["states_equal"] for r in results),
        "cases": results,
    }


def collect_pairs(seed: int, limit: int) -> list[tuple]:
    rng = Random(seed)
    pairs = []
    while len(pairs) < limit:
        while True:
            dice = roll(rng)
            if dice[0] != dice[1]:
                break
        state = initial(1 if dice[0] > dice[1] else -1)
        for _ in range(3000):
            pairs.append((state, dice))
            if len(pairs) >= limit:
                return pairs
            succs = legal_successors(state, dice)
            if not succs:
                break
            _, moves = rng.choice(succs)
            state = play_turn(state, dice, moves)
            if state.winner is not None:
                break
            dice = roll(rng)
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "reference_validation.json",
    )
    args = parser.parse_args()

    status = reference_status()
    report: dict = {
        "status": status,
        "seed": args.seed,
        "limit_requested": args.limit,
        "opening_self_check": None,
        "compared": 0,
        "agreements": 0,
        "mismatches": [],
        "mismatch_count": 0,
        "elapsed_seconds": None,
        "blocker": None,
    }

    if not reference_available() or not status.get("has_moves"):
        report["blocker"] = (
            "Reference move enumerator unavailable. Install optional extra "
            "'reference' (gnubg-nn). Note: PyPI package 'gnubg' does not expose moves()."
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        sys.exit(2)

    t0 = time.perf_counter()
    report["opening_self_check"] = opening_self_check()
    pairs = collect_pairs(args.seed, args.limit)
    report["compared"] = len(pairs)

    for state, dice in pairs:
        mismatch = compare_successors(state, dice, seed=args.seed)
        if mismatch is None:
            report["agreements"] += 1
        else:
            report["mismatch_count"] += 1
            if len(report["mismatches"]) < 50:
                report["mismatches"].append(asdict(mismatch))

    report["elapsed_seconds"] = time.perf_counter() - t0
    report["agreement_rate"] = (
        report["agreements"] / report["compared"] if report["compared"] else None
    )
    if report["opening_self_check"]["all_states_equal"] and report["mismatch_count"]:
        report["blocker"] = (
            "Opening positions agree exactly with gnubg-nn, but many reachable "
            "asymmetric positions disagree. Treat bulk mismatches as unresolved "
            "reference/adapter issues until independently confirmed; do not treat "
            "them alone as proof of a local rules bug."
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if k != "mismatches"}, indent=2))
    print(f"Wrote {args.out} (mismatches stored: {len(report['mismatches'])})")


if __name__ == "__main__":
    main()
