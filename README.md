# Tavla RL — v0.3

Windows PowerShell, Python 3.11/3.12 recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m tavla.demo
.\.venv\Scripts\python.exe scripts\eval_agents.py --agent-a heuristic --agent-b random --pairs 50
.\.venv\Scripts\python.exe benchmarks\benchmark_engine.py --label local --out benchmarks\results\local.json
```

Optional GNU reference extra (bulk compare not CI-gated — see `docs/ENGINE_VALIDATION.md`):

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[reference]"
.\.venv\Scripts\python.exe scripts\validate_reference.py --limit 10000
```

## Architecture

| Layer | Location | Role |
|-------|----------|------|
| Engine | `src/tavla/engine.py` | Immutable rules only |
| Encoding | `src/tavla/encoding.py` | Player-relative features (`docs/ENCODING.md`) |
| Agents | `src/tavla/agents/` | Random + heuristic policies (no NN) |
| Eval | `src/tavla/eval/` | Seeded paired-side matches |
| Reference | `src/tavla/reference_gnubg.py` | Optional `gnubg-nn` adapter |
| Docs | `docs/` | Validation, benchmarks, encoding / value perspective |

Engine stays free of model inference. Value perspective for future TD is documented **before** TD targets exist.

## Engine (checker play)

- No doubling cube / match scoring
- `legal_turns` / `legal_successors` / `validate_state` / `play_turn` / `result`
- Positive player: 24→1; `BAR=-1`, `OFF=-2`

## V0.3 status (measured)

- **pytest:** 78 passed
- **Encoding:** 54-D player-relative vector; STM value in `[-1,1]` planned for TD (see `docs/ENCODING.md`)
- **Paired eval** (`seed=42`, `pairs=50` → 100 games):

| Matchup | A wins | B wins | A win rate | Avg turns |
|---------|-------:|-------:|-----------:|----------:|
| heuristic vs random | 100 | 0 | 1.00 | 82.4 |
| random vs random | 49 | 51 | 0.49 | 95.37 |

Results written under `benchmarks/results/eval_*.json`. Do not invent numbers — re-run the script to reproduce.

## Roadmap

1. Spot-check gnubg-nn mismatches only if needed; do not gate CI on them yet
2. TD(λ) self-play using documented encoding / `-V(s')` STM contract
3. Stronger baseline / GNU strength comparison
4. GPU batch inference later — not for Python move generation
5. Match/cube / UI only if needed
