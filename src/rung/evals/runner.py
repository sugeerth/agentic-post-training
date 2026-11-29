"""Run one eval: greedy decoding over a named suite, exact scoring, one record per problem.

The result is the same shape whether it is the "before" or the "after", which is what makes them comparable:

  {"tag", "suite": {name, fingerprint, size}, "policy", "summary": {...}, "records": [{level, question, answer,
   text, reward, calls}]}
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from rung.evals.suites import Suite
from rung.selflearn.verifier import parse_answer


def run_eval(suite: Suite, rollout: Callable, reward_fn: Callable[[str, int], float], tag: str = "",
             policy: str = "") -> dict:
    """`rollout(tasks, group, temp)` is any policy backend's rollout; group=1 and temp=0 make it one greedy attempt."""
    trajs = rollout(list(suite.tasks), 1, 0.0)
    for t in trajs:
        t.reward = reward_fn(t.text, t.task.answer)
    n = len(trajs)
    levels = sorted({t.task.level for t in trajs})
    by = {lv: [t.reward for t in trajs if t.task.level == lv] for lv in levels}
    summary = {"accuracy": sum(t.reward for t in trajs) / n,
               "by_level": {lv: sum(v) / len(v) for lv, v in by.items()},
               "used_tool": sum(t.calls > 0 for t in trajs) / n,
               "answered": sum(parse_answer(t.text) is not None for t in trajs) / n,
               "mean_calls": sum(t.calls for t in trajs) / n}
    records = [{"level": t.task.level, "question": t.task.question, "answer": t.task.answer, "text": t.text,
                "reward": t.reward, "calls": t.calls} for t in trajs]
    return {"tag": tag, "suite": suite.meta(), "policy": policy, "summary": summary, "records": records}


def save_eval(result: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    return path
