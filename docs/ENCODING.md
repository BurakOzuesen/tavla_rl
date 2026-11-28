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

## Value perspective (TD(λ) — V0.4)

Implemented in `tavla.training.td` with this contract:

- `V(s)` estimates the expected outcome for the **side to move**, in `[-1, 1]`
- `+1` = side to move wins; `-1` = side to move loses
- Decision state `s` (side to move) transitions to after-state `s'` via a chosen turn
- **Non-terminal:** opponent is to move at `s'` → TD target for `V(s)` is **`-V(s')`**
- **Terminal:** last decision player's target is **`+1` if they won, else `-1`**
- Money multipliers (gammon/backgammon) are **not** folded into `V` yet; eval still
  reports them via `result()`
- Greedy policy scores after-states from the **mover** view: `+1` / `-1` /
  `-V(s')` (`tavla.agents.value_agent`, `score_successor`)

Self-play uses ε-greedy over unique successors and applies the successor state
from `legal_successors` directly (no second `play_turn` validation in the train loop).

## Agents vs engine

Encoding, heuristics, value net, and TD updates live under `tavla.encoding`,
`tavla.agents`, `tavla.eval`, `tavla.training`. They call engine APIs; they never
modify rules.
