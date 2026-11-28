# Player-Relative Encoding and Value Perspective (V0.3)

This document must be read before implementing TD targets.

## Absolute engine state

The engine stores an absolute board (`State`):

- Indices `0..23` are fixed table points (point 1 … point 24)
- Positive counts = player `+1` checkers; negative = player `-1`
- `bar[0]` / `off[0]` → `+1`; `bar[1]` / `off[1]` → `-1`
- `player` = side to move

## Player-relative encoding

`tavla.encoding.encode_state(state, perspective=None)` maps the absolute board into
features for a chosen **perspective** player (default: side to move).

Relative point `0` is that player’s **1-point** (bear-off end); relative `23` is
their farthest point (opponent’s 1-point in absolute for `+1`).

For perspective `+1`, relative index `i` = absolute `i`.  
For perspective `-1`, relative index `i` = absolute `23 - i`.

Feature layout (`FEATURE_DIM = 54`):

| Slice | Size | Content |
|-------|------|---------|
| `[0:24]` | 24 | My checker counts on relative points (nonnegative) |
| `[24:48]` | 24 | Opponent checker counts on relative points |
| `[48]` | 1 | My bar |
| `[49]` | 1 | Opponent bar |
| `[50]` | 1 | My off |
| `[51]` | 1 | Opponent off |
| `[52]` | 1 | Side-to-move flag: `+1` if `state.player == perspective`, else `-1` |
| `[53]` | 1 | Perspective sign (`+1` or `-1`) |

Outputs a `tuple[float, ...]` (hashable, JSON-friendly). No PyTorch dependency.

## Value perspective (for future TD)

Until TD is implemented, agents may use heuristics; the **intended** value contract is:

- `V(s)` estimates the expected outcome for the **side to move**, in `[-1, 1]`
- `+1` = side to move wins; `-1` = side to move loses
- Money multipliers (gammon/backgammon) may later scale the terminal target; V0.3
  eval reports multipliers separately via `result()`
- After a non-terminal move, the successor has the opponent to move, so
  `V(s')` is from the opponent’s view. A side-to-move TD target typically uses
  `-V(s')` when values are in `[-1, 1]` (or `1 - V` for `[0, 1]`). **Do not
  implement TD until this sign convention is wired explicitly in training code.**

Terminal after-states: if the mover has just won, `state.winner == mover` and
`player` does not flip; encode/evaluate as a win for that player (`+1` from their
perspective).

## Agents vs engine

Encoding, heuristics, and policies live under `tavla.encoding`, `tavla.agents`,
`tavla.eval`. They call `legal_successors` / `play_turn`; they never modify rules.
