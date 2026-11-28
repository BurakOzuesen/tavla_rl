# Engine Benchmarks (V0.2)

## Method

Script: `benchmarks/benchmark_engine.py`

- Fixed seeds, warm-up games, `time.perf_counter`
- Reachable `(state, dice)` pairs from seeded random games
- Metrics: legal-turn generation time, avg sequences/position, avg unique successors, duplicate ratio, turns/s, games/s, avg turns/game, wall time
- Unique counting for the `legal_turns` path applies known-legal moves without re-entering `play_turn` validation (avoids O(n²) artifact)

```powershell
.\.venv\Scripts\python.exe benchmarks\benchmark_engine.py --label baseline_v0.1 --out benchmarks\results\baseline_v0.1.json
.\.venv\Scripts\python.exe benchmarks\benchmark_engine.py --label optimized_v0.2 --out benchmarks\results\optimized_v0.2.json
```

## Hardware / environment (actual)

- Python: 3.12.7 (Anaconda, MSC v.1929, 64-bit)
- OS: Windows-11-10.0.26300-SP0
- CPU: Intel64 Family 6 Model 158 Stepping 10, GenuineIntel
- Machine: AMD64
- Config: seed=42, warmup_games=3, measure_games=30, position_sample_games=15 → **1706** positions

## Baseline (V0.1 engine, before successors API)

File: `benchmarks/results/baseline_v0.1.json`

| Metric | Value |
|--------|------:|
| Legal-turn generation (s) | 2.116 |
| Unique counting (s) | 2.031 |
| Avg legal move sequences / position | 94.841 |
| Avg unique successors / position | 19.783 |
| Duplicate successor ratio | **0.791** |
| Turns / s (`legal_turns`) | 806.16 |
| Games / s (turn sampling) | 6.255 |
| Avg turns / completed game | 85.267 |
| Total execution (s) | 12.037 |
| `legal_successors` | n/a |

## Optimized (V0.2)

File: `benchmarks/results/optimized_v0.2.json`

| Metric | Value |
|--------|------:|
| Legal-turn generation (s) | 2.743 |
| Turns / s (`legal_turns`) | 621.89 |
| `legal_successors` generation (s) | 2.453 |
| Successor turns / s | **695.57** |
| Avg unique successors / position | 19.783 (unchanged) |
| Duplicate ratio (sequences vs unique) | 0.791 (unchanged) |
| Games / s via `legal_turns` | 5.321 |
| Games / s via successor sampling + `play_turn` | 4.795 |
| Avg turns / game (turn sampling) | 85.267 |
| Avg turns / game (successor sampling) | 91.333 |
| Total execution (s) | 23.345 |

## Performance reading

- **Agent-relevant win:** ~79% of legal *sequences* are duplicate successors. `legal_successors` returns the unique set directly (~696 positions/s) instead of generating sequences then deduping (~806 turns/s + 2.0 s unique pass ≈ **411 unique/s**). Unique-successor throughput ≈ **1.7×** vs baseline enumerate+dedupe.
- Raw `legal_turns` alone was not faster after the V0.2 refactor (806 → 622 turns/s on this machine/run); variance and shared enumeration bookkeeping dominate. No Numba/C++/GPU used.
- Random games that call `play_turn` after `legal_successors` still pay a second `legal_turns` validation inside `play_turn` (intentional correctness).

## Profiling (actual)

`benchmarks/results/profile_v0.2.txt` — cumulative hotspots on a 10-game sample + successor pass:

1. `_legal_paths` / `visit` DFS
2. `_apply` / `_single`
3. `_select_legal` filtering
4. `play_turn` re-validation via `legal_turns`

Primary bottleneck: Python DFS over move sequences (allocations of `State`/`Move`), not GPU-amenable as-is.

## Assumptions / limitations

- Random play ≠ trained-agent move distribution
- Duplicate ratio is sequence→state; different seeds change slightly
- Do not compare absolute games/s across machines without re-running the script
