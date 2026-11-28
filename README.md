# Tavla RL — v0.4

Windows PowerShell, Python 3.11/3.12 recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,train]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m tavla.demo
.\.venv\Scripts\python.exe scripts\eval_agents.py --agent-a heuristic --agent-b random --pairs 50
.\.venv\Scripts\python.exe scripts\train_td.py --games 200 --seed 0 --eval-pairs 20
```

CPU PyTorch is enough for the first TD runs. Optional GNU reference: `.[reference]` (not CI-gated).

## Architecture

| Layer | Location | Role |
|-------|----------|------|
| Engine | `src/tavla/engine.py` | Immutable checker-play rules only |
| Encoding | `src/tavla/encoding.py` | Player-relative features (`docs/ENCODING.md`) |
| Agents | `src/tavla/agents/` | Random, heuristic, value-net greedy |
| Training | `src/tavla/training/` | ValueNet + TD(λ) self-play |
| Eval | `src/tavla/eval/` | Seeded paired-side matches |
| Docs | `docs/` | Validation, benchmarks, encoding/TD contract |

## TD(λ) contract (short)

- `V(s)` ∈ [-1, 1] for **side to move**
- Non-terminal: target = `-V(s')`
- Terminal: `+1` / `-1` for the player who faced the last decision
- Details: `docs/ENCODING.md`

## Measured status

- **pytest:** 83 passed (torch CPU installed)
- **V0.3 paired eval** (seed 42, 50 pairs): heuristic vs random 100–0; random vs random 49–51
- **V0.4 short TD run** (`--games 50 --seed 0 --eval-pairs 10`):
  - value vs random: **16–4** (win rate 0.8), avg turns 110.5
  - value vs heuristic: **0–20** (still much weaker than heuristic)
  - checkpoint: `checkpoints/td_selfplay.pt`

## Roadmap

1. Longer TD runs + checkpoints; track vs heuristic/random
2. Richer features (Tesauro-style) / gammon-aware targets
3. GPU batch inference when model eval dominates
4. Optional cube / match later
