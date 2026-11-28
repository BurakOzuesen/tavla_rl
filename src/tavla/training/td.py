"""TD(λ) self-play with side-to-move values in [-1, 1].

Contract (see ``docs/ENCODING.md``):
- ``V(s)`` is for the side to move at ``s``.
- Non-terminal transition to ``s'`` (opponent to move): target = ``-V(s')``.
- After the final decision, target = ``+1`` if that decision's player won, else ``-1``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from random import Random
from typing import Any

import torch

from ..encoding import encode_state
from ..engine import State, initial, legal_successors, result, roll
from .value_net import ValueNet


@dataclass(frozen=True)
class TDConfig:
    games: int = 200
    seed: int = 0
    alpha: float = 0.01
    lam: float = 0.7
    epsilon: float = 0.1
    hidden: tuple[int, ...] = (64, 32)
    max_turns: int = 5000
    device: str = "cpu"


def _features(state: State, device: torch.device) -> torch.Tensor:
    return torch.tensor(encode_state(state), dtype=torch.float32, device=device)


@torch.no_grad()
def value_of(model: ValueNet, state: State, device: torch.device) -> float:
    if state.winner is not None:
        return 1.0 if state.winner == state.player else -1.0
    model.eval()
    return float(model(_features(state, device)).item())


def score_successor(model: ValueNet, mover: int, nxt: State, device: torch.device) -> float:
    """Score after-state from the mover's perspective."""
    if nxt.winner == mover:
        return 1.0
    if nxt.winner is not None:
        return -1.0
    return -value_of(model, nxt, device)


def select_successor(
    model: ValueNet,
    state: State,
    dice: tuple[int, int],
    rng: Random,
    *,
    epsilon: float,
    device: torch.device,
) -> State:
    successors = legal_successors(state, dice)
    if not successors:
        raise ValueError("no successors")
    if rng.random() < epsilon:
        nxt, _ = rng.choice(successors)
        return nxt
    mover = state.player
    best_score: float | None = None
    best: list[State] = []
    for nxt, _ in successors:
        score = score_successor(model, mover, nxt, device)
        if best_score is None or score > best_score:
            best_score = score
            best = [nxt]
        elif score == best_score:
            best.append(nxt)
    best.sort(key=lambda s: (s.points, s.bar, s.off, s.player))
    return best[0]


def play_training_game(
    model: ValueNet,
    rng: Random,
    *,
    epsilon: float,
    device: torch.device,
    max_turns: int,
) -> tuple[list[State], int, int]:
    while True:
        dice = roll(rng)
        if dice[0] != dice[1]:
            break
    state = initial(1 if dice[0] > dice[1] else -1)
    decisions: list[State] = []
    for _ in range(max_turns):
        decisions.append(state)
        nxt = select_successor(model, state, dice, rng, epsilon=epsilon, device=device)
        state = nxt
        if state.winner is not None:
            winner, multiplier = result(state)
            return decisions, winner, multiplier
        dice = roll(rng)
    raise RuntimeError("turn limit exceeded")


def td_lambda_update(
    model: ValueNet,
    decision_states: list[State],
    winner: int,
    *,
    alpha: float,
    lam: float,
    device: torch.device,
) -> float:
    """Online TD(λ) with accumulating eligibility traces; returns mean |δ|."""
    if not decision_states:
        return 0.0

    model.train()
    with torch.no_grad():
        bootstraps: list[float] = []
        for index, state in enumerate(decision_states):
            if index + 1 < len(decision_states):
                nxt = decision_states[index + 1]
                bootstraps.append(-float(model(_features(nxt, device)).item()))
            else:
                bootstraps.append(1.0 if winner == state.player else -1.0)

    traces = [torch.zeros_like(param) for param in model.parameters()]
    abs_delta = 0.0
    for index, state in enumerate(decision_states):
        model.zero_grad(set_to_none=True)
        value = model(_features(state, device))
        delta = bootstraps[index] - float(value.detach().item())
        abs_delta += abs(delta)
        value.backward()
        with torch.no_grad():
            for trace, param in zip(traces, model.parameters()):
                if param.grad is None:
                    continue
                trace.mul_(lam).add_(param.grad)
                param.add_(trace, alpha=alpha * delta)
    return abs_delta / len(decision_states)


def train_self_play(config: TDConfig) -> tuple[ValueNet, dict[str, Any]]:
    device = torch.device(config.device)
    rng = Random(config.seed)
    model = ValueNet(hidden=config.hidden).to(device)
    history: list[dict[str, float]] = []
    first_player_wins = 0

    for game_index in range(config.games):
        decisions, winner, multiplier = play_training_game(
            model,
            rng,
            epsilon=config.epsilon,
            device=device,
            max_turns=config.max_turns,
        )
        mean_abs = td_lambda_update(
            model,
            decisions,
            winner,
            alpha=config.alpha,
            lam=config.lam,
            device=device,
        )
        if decisions and winner == decisions[0].player:
            first_player_wins += 1
        history.append(
            {
                "game": float(game_index + 1),
                "mean_abs_delta": mean_abs,
                "multiplier": float(multiplier),
                "winner": float(winner),
            }
        )

    meta = {
        "config": asdict(config),
        "games": config.games,
        "first_player_win_rate": first_player_wins / config.games if config.games else 0.0,
        "history_tail": history[-min(20, len(history)) :],
    }
    return model, meta
