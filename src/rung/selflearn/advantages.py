"""GRPO group-relative advantages. Pure Python, shared by every backend."""
from __future__ import annotations


def group_advantages(rewards: list[float], group: int, eps: float = 1e-4) -> list[float | None]:
    """Advantage per attempt, or None for attempts in a group with no spread (no learning signal)."""
    out: list[float | None] = []
    for g in range(0, len(rewards), group):
        rs = rewards[g:g + group]
        mean = sum(rs) / len(rs)
        std = (sum((r - mean) ** 2 for r in rs) / len(rs)) ** 0.5
        out += [None] * len(rs) if std < 1e-6 else [(r - mean) / (std + eps) for r in rs]
    return out
