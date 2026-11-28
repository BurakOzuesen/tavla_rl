"""Optional GNU Backgammon reference adapter (PyPI ``gnubg-nn``).

The PyPI package ``gnubg`` (full app bindings) does **not** expose a legal-move
enumerator usable for position-set comparison. ``gnubg-nn`` provides
``moves(board, d1, d2)`` returning unique resulting position keys — ideal for
comparing successor *positions*, not raw move sequences.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .engine import State

_GNUBG_NN = None
_IMPORT_ERROR: str | None = None


def _load() -> Any:
    global _GNUBG_NN, _IMPORT_ERROR
    if _GNUBG_NN is not None:
        return _GNUBG_NN
    try:
        import gnubg_nn as module  # type: ignore
    except Exception as exc:  # pragma: no cover - environment-dependent
        _IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
        raise
    _GNUBG_NN = module
    return module


def reference_available() -> bool:
    try:
        _load()
        return True
    except Exception:
        return False


def reference_status() -> dict[str, Any]:
    info: dict[str, Any] = {
        "wanted_package": "gnubg-nn",
        "import_name": "gnubg_nn",
        "available": False,
        "version": None,
        "error": _IMPORT_ERROR,
        "notes": (
            "PyPI package 'gnubg' installs a different binding without moves(); "
            "use optional extra 'reference' -> gnubg-nn for successor key comparison."
        ),
    }
    try:
        module = _load()
        version = getattr(module, "__version__", None)
        if hasattr(version, "__version__"):
            version = getattr(version, "__version__", str(version))
        info["available"] = True
        info["version"] = str(version)
        info["error"] = None
        info["has_moves"] = callable(getattr(module, "moves", None))
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def to_gnubg_board(state: State) -> list[list[int]]:
    """Convert tavla ``State`` to gnubg 2x25 player-relative board (side to move first)."""
    me = [0] * 25
    opp = [0] * 25
    if state.player == 1:
        for index, value in enumerate(state.points):
            if value > 0:
                me[index] = value
            elif value < 0:
                opp[23 - index] = -value
        me[24] = state.bar[0]
        opp[24] = state.bar[1]
    else:
        for index, value in enumerate(state.points):
            if value < 0:
                me[23 - index] = -value
            elif value > 0:
                opp[index] = value
        me[24] = state.bar[1]
        opp[24] = state.bar[0]
    return [me, opp]


def from_gnubg_board(board: Sequence[Sequence[int]], player_on_roll: int) -> State:
    """Inverse of ``to_gnubg_board`` (off counts inferred from 15 − on-board − bar)."""
    me = list(board[0])
    opp = list(board[1])
    points = [0] * 24
    if player_on_roll == 1:
        for index in range(24):
            if me[index]:
                points[index] += me[index]
            if opp[index]:
                points[23 - index] -= opp[index]
        bar = (me[24], opp[24])
        off = (15 - sum(me), 15 - sum(opp))
    else:
        for index in range(24):
            if me[index]:
                points[23 - index] -= me[index]
            if opp[index]:
                points[index] += opp[index]
        bar = (opp[24], me[24])
        off = (15 - sum(opp), 15 - sum(me))
    return State(tuple(points), bar, off, player_on_roll)


def reference_successor_keys(state: State, dice: Sequence[int]) -> set[str]:
    """Return gnubg-nn position keys for unique legal resulting positions."""
    if len(dice) != 2:
        raise ValueError("Expected two dice")
    module = _load()
    board = to_gnubg_board(state)
    return set(module.moves(board, int(dice[0]), int(dice[1])))


def local_successor_keys(state: State, dice: Sequence[int]) -> set[str]:
    """Map local ``legal_successors`` through the same key encoding."""
    from .engine import legal_successors

    module = _load()
    keys: set[str] = set()
    for nxt, _ in legal_successors(state, dice):
        keys.add(module.key_of_board(to_gnubg_board(nxt)))
    return keys


@dataclass(frozen=True)
class ReferenceMismatch:
    points: tuple[int, ...]
    bar: tuple[int, int]
    off: tuple[int, int]
    player: int
    dice: tuple[int, int]
    local_keys: tuple[str, ...]
    reference_keys: tuple[str, ...]
    seed: int | None
    package_version: str | None


def compare_successors(
    state: State, dice: Sequence[int], *, seed: int | None = None
) -> ReferenceMismatch | None:
    status = reference_status()
    if not status["available"]:
        raise RuntimeError(f"reference unavailable: {status['error']}")
    local = local_successor_keys(state, dice)
    ref = reference_successor_keys(state, dice)
    if local == ref:
        return None
    return ReferenceMismatch(
        points=state.points,
        bar=state.bar,
        off=state.off,
        player=state.player,
        dice=(int(dice[0]), int(dice[1])),
        local_keys=tuple(sorted(local)),
        reference_keys=tuple(sorted(ref)),
        seed=seed,
        package_version=status.get("version"),
    )
