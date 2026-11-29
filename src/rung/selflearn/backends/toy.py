"""Toy backend: a five-parameter policy that runs the whole loop in pure Python, in seconds, on any machine.

It is not a language model. It reads a problem one sentence at a time and, for each step, decides whether to carry
the step out with the calculator or to drop it: one logit per kind of step (add, sub, groups, mul, div). It starts
out dropping multiplications and divisions, the same failure the real 0.5B model shows before training (it answers
before every step is done). Everything around it is the real code path: the same tasks, tool registry, verifier,
curriculum, GRPO advantages, eval suites and before/after comparison. The update is the plain policy gradient:
advantage x d(log-probability of each decision), with the same advantages the LLM backend uses.

Use it to check the plumbing, in CI, and to see a full before -> train -> after run without a GPU or a download.
"""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

from rung.selflearn.tools import TOOLS, run_call
from rung.selflearn.trajectory import Trajectory

KINDS = ("add", "sub", "groups", "mul", "div")
INITIAL = {"add": 1.5, "sub": 1.5, "groups": 0.4, "mul": -0.4, "div": -0.8}
MULT = {"doubles": 2, "triples": 3, "quadruples": 4}
STEP_PATTERNS = (
    ("groups", re.compile(r"It receives (\d+) \w+ with (\d+) \w+ each"), lambda v, m: f"{v} + {m[1]} * {m[2]}"),
    ("add", re.compile(r"It gets (\d+) more"), lambda v, m: f"{v} + {m[1]}"),
    ("sub", re.compile(r"It gives away (\d+)"), lambda v, m: f"{v} - {m[1]}"),
    ("mul", re.compile(r"(doubles|triples|quadruples)"), lambda v, m: f"{v} * {MULT[m[1]]}"),
    ("div", re.compile(r"equally into (\d+)"), lambda v, m: f"{v} / {m[1]}"),
)


def parse(question: str) -> tuple[str, list[tuple[str, object, object]]]:
    """(starting value, [(kind, pattern match, expression builder)]) for a generated word problem."""
    first, *rest = [s for s in question.split(". ") if s]
    start = re.search(r"has (\d+)", first)[1]
    steps = []
    for sentence in rest:
        for kind, pattern, expr in STEP_PATTERNS:
            m = pattern.search(sentence)
            if m:
                steps.append((kind, m, expr))
                break
    return start, steps


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class ToyPolicy:
    name = "toy-policy"

    def __init__(self, theta: dict[str, float] | None = None, seed: int = 0, lr: float = 0.5, clip: float = 1.0):
        self.theta = dict(theta or INITIAL)
        self.rng, self.lr, self.clip = random.Random(seed), lr, clip

    @classmethod
    def load(cls, adapter: str | None, seed: int = 0) -> ToyPolicy:
        theta = json.loads((Path(adapter) / "toy_policy.json").read_text())["theta"] if adapter else None
        return cls(theta, seed)

    def _attempt(self, task, temp: float) -> Trajectory:
        value, steps = parse(task.question)
        tr = Trajectory(task, [], [])
        for kind, m, expr in steps:
            p = _sigmoid(self.theta[kind] / temp) if temp > 0 else float(self.theta[kind] > 0)
            do = self.rng.random() < p
            tr.ids.append(2 * KINDS.index(kind) + int(do))      # a decision is this policy's "token"
            tr.mask.append(1)
            if do:
                call = f"<calc>{expr(value, m)}</calc>"
                value = run_call(call, TOOLS)
                tr.text += f"{call}\n<result>{value}</result>\n"
                tr.calls += 1
        tr.text += f"<answer>{value}</answer>"
        tr.done = True
        return tr

    def rollout(self, tasks: list, group: int, temp: float) -> list[Trajectory]:
        return [self._attempt(t, temp) for t in tasks for _ in range(group)]

    def step(self, trajs: list[Trajectory]) -> tuple[float, float]:
        """Gradient ascent on sum(adv * log pi(decision)) / decisions, at temperature 1 (the training temperature)."""
        n = sum(len(t.ids) for t in trajs)
        if not n:
            return 0.0, 0.0
        grad, loss = dict.fromkeys(KINDS, 0.0), 0.0
        for t in trajs:
            for code in t.ids:
                kind, do = KINDS[code // 2], code % 2
                p = _sigmoid(self.theta[kind])
                loss -= t.adv * math.log(p if do else 1 - p) / n
                grad[kind] -= t.adv * (do - p) / n
        gnorm = math.sqrt(sum(g * g for g in grad.values()))
        shrink = min(1.0, self.clip / (gnorm + 1e-9))
        for kind in KINDS:
            self.theta[kind] -= self.lr * shrink * grad[kind]
        return loss, gnorm

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "toy_policy.json").write_text(json.dumps({"backend": "toy", "theta": self.theta}, indent=1))

    def describe(self) -> str:
        return "toy policy (5 parameters, pure Python; not a language model)"
