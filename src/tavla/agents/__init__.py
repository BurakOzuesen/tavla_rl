from .base import Agent
from .heuristic import HeuristicAgent
from .random_agent import RandomAgent

__all__ = ["Agent", "HeuristicAgent", "RandomAgent", "ValueAgent"]


def __getattr__(name: str):
    if name == "ValueAgent":
        from .value_agent import ValueAgent

        return ValueAgent
    raise AttributeError(name)
