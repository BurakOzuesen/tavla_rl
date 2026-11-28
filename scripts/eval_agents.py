"""Run paired agent evaluation and write JSON results."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tavla.agents import HeuristicAgent, RandomAgent  # noqa: E402
from tavla.eval import run_paired_eval  # noqa: E402


def build_agent(name: str, seed: int):
    rng = Random(seed)
    if name == "random":
        return RandomAgent(rng)
    if name == "heuristic":
        return HeuristicAgent(rng)
    raise SystemExit(f"unknown agent: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-a", default="heuristic")
    parser.add_argument("--agent-b", default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "eval_heuristic_vs_random.json",
    )
    args = parser.parse_args()

    agent_a = build_agent(args.agent_a, args.seed + 1)
    agent_b = build_agent(args.agent_b, args.seed + 2)
    summary, records = run_paired_eval(
        agent_a, agent_b, seed=args.seed, pairs=args.pairs
    )
    payload = {
        "summary": summary.to_dict(),
        "games": [record.__dict__ for record in records],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary.to_dict(), indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
