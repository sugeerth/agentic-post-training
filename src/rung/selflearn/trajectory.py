"""One attempt at one task. Pure data, shared by every backend (imports no ML library)."""
from __future__ import annotations

from dataclasses import dataclass, field

from rung.selflearn.tasks import Task


@dataclass
class Trajectory:
    task: Task
    ids: list[int]           # what the policy saw and wrote (token ids for an LLM, decision codes for the toy policy)
    mask: list[int]          # 1 = written by the policy (trained on), 0 = prompt or tool output
    text: str = ""
    calls: int = 0
    reward: float = 0.0
    adv: float = 0.0
    done: bool = field(default=False, repr=False)
