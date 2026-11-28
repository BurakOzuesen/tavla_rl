# Engine Validation (V0.2)

## Scope

Standard checker-play only (no cube, no match scoring). Validation covers:

- Structural `validate_state()` invariants
- Regression rules (bar, hit, doubles, max dice, higher die, bearing off, terminals)
- Unique successor completeness vs `legal_turns` + apply
- Optional external reference via `gnubg-nn`

## State validation

`tavla.engine.validate_state(state)` checks:

- Exactly 24 points
- `player in {1, -1}`
- Integer point/bar/off counts
- Nonnegative bar/off
- Exactly 15 checkers per player
- Not both players with 15 off

It is **not** invoked inside recursive move generation.

Test fixtures use `tests/helpers.position(..., auto_fill=True)` to park missing opponent checkers so scenarios stay rule-focused without invalid totals.

## Successor API

- `legal_turns(state, dice)` — all legal move sequences (unchanged contract)
- `legal_successors(state, dice)` — unique `(state, moves)` pairs after the turn, deterministic order by `(points, bar, off, player)`
- Blocked roll → one successor with empty moves and flipped player
- Finished position → empty tuple
- Mid-turn wins included; unused dice credited in max-usage scoring

Demo samples uniformly among unique successors.

## Local property tests

`pytest` covers validation, successor uniqueness/completeness, dice-order invariance, reflection symmetry, determinism, bar/pass, terminals, mid-turn wins, both directions, and seeded reachable games.

Latest run: **66 passed** (see project README / session log).

## GNU Backgammon reference

### Package reality check

| Package | Import | Legal enumerator | Notes |
|---------|--------|------------------|-------|
| `gnubg` (PyPI) | `gnubg` | **No `moves()`** | Full-app style commands; Windows cp312 wheel installs |
| `gnubg-nn` (PyPI) | `gnubg_nn` | **`moves(board, d1, d2)`** | Returns unique position keys; alpha (`1.1.0a11`) |

Install optional reference extra:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[reference]"
```

### Adapter

`tavla.reference_gnubg` maps tavla absolute boards ↔ gnubg 2×25 player-relative boards (`[side_to_move][0..23] + bar@24`). Comparison uses resulting **positions**, not move strings.

### Actual results (seed=42, limit=10000)

Command:

```powershell
.\.venv\Scripts\python.exe scripts\validate_reference.py --limit 10000
```

| Check | Result |
|-------|--------|
| Opening self-check (both players, several dice) | **Exact agreement** (keys and decoded states) |
| Reachable pairs compared | **10000** |
| Agreements | **102** |
| Mismatches | **9898** |
| Agreement rate | **0.0102** |
| Package version | `gnubg-nn 1.1.0a11` |
| Elapsed | ~39 s |

Mismatches are stored under `benchmarks/results/reference_validation.json` (first 50 detail records) with state, dice, local/reference keys, seed, and version.

### Interpretation / blocker

Opening agreement validates coordinate mapping for the initial position. Bulk disagreement on asymmetric reachable positions is an **unresolved reference/adapter issue**. Do **not** treat it alone as proof of a local rules defect without an independent cross-check (e.g. GNU GUI / alternate enumerator). PyPI `gnubg` cannot replace `gnubg-nn` for this task because it lacks a moves enumerator.

## Known limitations

- No cube / match equity
- `play_turn` still re-validates via `legal_turns` (correctness over speed)
- Reference bulk compare not yet trusted for CI gating
