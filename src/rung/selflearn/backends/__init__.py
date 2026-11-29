"""Policy backends. The loop needs four things from a policy, and nothing else:

  rollout(tasks, group, temp) -> list[Trajectory]    `group` attempts per task, contiguous, in task order
  step(trajs) -> (loss, grad_norm)                   one update on trajectories that carry an advantage
  save(out_dir)                                      write the trained weights
  describe() -> str                                  one line for the log

  mlx   a real LLM + LoRA on Apple silicon (pip install -e ".[mlx]")
  toy   a five-parameter policy in pure Python: same loop, same evals, runs anywhere in seconds
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

from rung.selflearn.trajectory import Trajectory

BACKENDS = ("mlx", "toy")


class Policy(Protocol):
    def rollout(self, tasks: list, group: int, temp: float) -> list[Trajectory]: ...
    def step(self, trajs: list[Trajectory]) -> tuple[float, float]: ...
    def save(self, out: Path) -> None: ...
    def describe(self) -> str: ...


def load_policy(backend: str, *, model: str = "", adapter: str | None = None, trainable: bool = True,
                seed: int = 0, **opts) -> Policy:
    """Build a policy. `adapter` loads trained weights; `trainable=False` is enough for evaluation."""
    if backend == "toy":
        from rung.selflearn.backends.toy import ToyPolicy
        return ToyPolicy.load(adapter, seed=seed)
    if backend == "mlx":
        try:
            from rung.selflearn.backends.mlx import MLXPolicy
        except ImportError as e:
            raise SystemExit(f"The mlx backend needs Apple silicon and `pip install -e \".[mlx]\"` ({e}).\n"
                             "On any other machine, run the same loop with `--backend toy` (or `rung demo`).") from e
        return MLXPolicy(model, adapter=adapter, trainable=trainable, seed=seed, **opts)
    raise SystemExit(f"unknown backend {backend!r}; choose one of {BACKENDS}")
