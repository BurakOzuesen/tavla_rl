"""Train a TD(λ) self-play value network and optionally evaluate it."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tavla.agents import HeuristicAgent, RandomAgent  # noqa: E402
from tavla.agents.value_agent import ValueAgent  # noqa: E402
from tavla.eval import run_paired_eval  # noqa: E402
from tavla.training import TDConfig, save_checkpoint, train_self_play  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--lam", type=float, default=0.7)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "checkpoints" / "td_selfplay.pt",
    )
    parser.add_argument("--eval-pairs", type=int, default=20)
    parser.add_argument(
        "--eval-out",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "eval_td_vs_random.json",
    )
    args = parser.parse_args()

    config = TDConfig(
        games=args.games,
        seed=args.seed,
        alpha=args.alpha,
        lam=args.lam,
        epsilon=args.epsilon,
        device=args.device,
    )
    model, meta = train_self_play(config)
    save_checkpoint(args.out, model, meta=meta)
    print(json.dumps({"checkpoint": str(args.out), **{k: meta[k] for k in meta if k != "history_tail"}}, indent=2))

    if args.eval_pairs > 0:
        agent = ValueAgent(model, device=args.device)
        summary, _ = run_paired_eval(
            agent,
            RandomAgent(Random(args.seed + 99)),
            seed=args.seed + 1000,
            pairs=args.eval_pairs,
        )
        payload = {"summary": summary.to_dict(), "train_meta": meta}
        args.eval_out.parent.mkdir(parents=True, exist_ok=True)
        args.eval_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(summary.to_dict(), indent=2))
        print(f"Wrote {args.eval_out}")

        summary_h, _ = run_paired_eval(
            agent,
            HeuristicAgent(),
            seed=args.seed + 2000,
            pairs=min(args.eval_pairs, 10),
        )
        heur_path = args.eval_out.with_name("eval_td_vs_heuristic.json")
        heur_path.write_text(
            json.dumps({"summary": summary_h.to_dict()}, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary_h.to_dict(), indent=2))
        print(f"Wrote {heur_path}")


if __name__ == "__main__":
    main()
