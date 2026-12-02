"""MLX backend: a (quantized) LLM with LoRA adapters, trained with GRPO on Apple silicon."""
from __future__ import annotations

from pathlib import Path

import mlx.core as mx
from mlx_lm import load

from rung.selflearn.grpo import GRPOLearner, attach_lora, save_adapter
from rung.selflearn.rollout import rollout
from rung.selflearn.tools import TOOLS, run_call
from rung.selflearn.trajectory import Trajectory

DEFAULT_MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


class MLXPolicy:
    def __init__(self, model: str = "", *, adapter: str | None = None, trainable: bool = True, seed: int = 0,
                 lr: float = 2e-5, rank: int = 16, scale: float = 2.0, max_turns: int = 4, max_new: int = 96):
        self.name = model or DEFAULT_MODEL
        self.rank, self.scale, self.max_turns, self.max_new = rank, scale, max_turns, max_new
        mx.random.seed(seed)
        self.model, self.tok = load(self.name, adapter_path=adapter)
        self.n_params, self.learner = 0, None
        if trainable:
            if adapter:
                raise SystemExit("resuming training from an adapter is not supported; evaluate it with `rung eval`")
            self.n_params = attach_lora(self.model, rank, scale)
            self.learner = GRPOLearner(self.model, lr, pad_id=self.tok.eos_token_id or 0)

    def rollout(self, tasks: list, group: int, temp: float) -> list[Trajectory]:
        return rollout(self.model, self.tok, tasks, group=group, temp=temp, tools=TOOLS, call_tool=run_call,
                       max_turns=self.max_turns, max_new=self.max_new)

    def step(self, trajs: list[Trajectory]) -> tuple[float, float]:
        return self.learner.step(trajs)

    def save(self, out: Path) -> None:
        save_adapter(self.model, out, self.name, self.rank, self.scale)

    def describe(self) -> str:
        lora = f", LoRA {self.n_params / 1e6:.1f}M params" if self.n_params else ""
        return f"model {self.name.split('/')[-1]}{lora}"
