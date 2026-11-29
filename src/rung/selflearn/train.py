"""Train: build a policy and the five agents, hand them to the Coordinator, save what happened.

  rung train --name my-run                  real training (mlx backend, Qwen2.5-0.5B, about 36 minutes on an M3 Pro)
  rung train --smoke                        about 1 minute: checks the plumbing
  rung train --backend toy --name toy-run   the same loop with the toy policy: seconds, any machine

Every run does the "before" eval, trains, then does the "after" eval on the same named suite, and writes to
runs/<name>/: config.json, messages.jsonl (every agent message), steps.jsonl, eval_before.json, eval_after.json,
examples.json, results.json, COMPARE.md (the before/after verdict) and adapter/ (the trained weights).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from rung.evals import compare, get_suite, to_markdown
from rung.selflearn.agents import (
    ActorAgent,
    AssessorAgent,
    CurriculumAgent,
    LearnerAgent,
    VerifierAgent,
)
from rung.selflearn.backends import BACKENDS, load_policy
from rung.selflearn.bus import Bus
from rung.selflearn.coordinator import Coordinator
from rung.selflearn.verifier import reward

DEFAULT_MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


@dataclass
class Config:
    backend: str = "mlx"     # mlx (real LLM, Apple silicon) or toy (pure Python, anywhere)
    model: str = DEFAULT_MODEL
    suite: str = "calc-v1"   # named eval suite used for both the before and the after eval
    steps: int = 60
    tasks: int = 16          # tasks per step: more groups -> more groups with mixed outcomes -> more learning signal
    group: int = 8           # attempts per task (GRPO group)
    lr: float = 2e-5         # mlx only; the toy policy has its own step size
    rank: int = 16
    scale: float = 2.0       # LoRA alpha/rank; mlx's default 20 broke the policy in one step in our smoke test
    temp: float = 1.0
    max_turns: int = 4
    max_new: int = 96        # new tokens per turn
    seed: int = 0
    name: str = ""           # run name: results go to runs/<name>


def run(cfg: Config, root: Path = Path("runs"), echo: bool = True) -> dict:
    label = "toy" if cfg.backend == "toy" else cfg.model.split("/")[-1]
    out = root / (cfg.name or f"{time.strftime('%Y%m%d-%H%M')}-{label}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    rng = random.Random(cfg.seed)

    policy = load_policy(cfg.backend, model=cfg.model, seed=cfg.seed, lr=cfg.lr, rank=cfg.rank, scale=cfg.scale,
                         max_turns=cfg.max_turns, max_new=cfg.max_new)
    suite = get_suite(cfg.suite)
    bus = Bus(out / "messages.jsonl", echo=echo)
    bus.send("Coordinator", "all", f"{policy.describe()}, {cfg.steps} steps, eval suite {suite.name}")

    actor = ActorAgent(policy.rollout, bus)
    verifier = VerifierAgent(reward, bus)
    curriculum = CurriculumAgent(cfg.group, rng, {t.question for t in suite.tasks}, bus)
    learner = LearnerAgent(policy, cfg.group, bus)
    assessor = AssessorAgent(actor, verifier, suite, bus)

    log = open(out / "steps.jsonl", "w")

    def on_step(step: int, rec: dict) -> None:
        rec["p"] = {str(k): round(v, 3) for k, v in curriculum.cur.p.items()}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 10 == 0 or step == cfg.steps:
            policy.save(out / "adapter")   # survives a sleeping Mac

    res = Coordinator(assessor, curriculum, actor, verifier, learner).run(cfg.steps, cfg.tasks, cfg.group, cfg.temp, on_step)
    log.close()

    b, a = res["before_records"], res["after_records"]
    fixed = sorted([(x, y) for x, y in zip(b, a, strict=True) if x["reward"] < y["reward"]], key=lambda p: -p[0]["level"])
    broken = [(x, y) for x, y in zip(b, a, strict=True) if x["reward"] > y["reward"]]
    before = {"tag": "before", "suite": suite.meta(), "policy": policy.describe(), "summary": res["before"], "records": b}
    after = {"tag": "after", "suite": suite.meta(), "policy": policy.describe(), "summary": res["after"], "records": a}
    (out / "eval_before.json").write_text(json.dumps(before, indent=1))
    (out / "eval_after.json").write_text(json.dumps(after, indent=1))
    (out / "examples.json").write_text(json.dumps({"fixed": fixed[:10], "broken": broken[:5]}, indent=1))
    name = cfg.model if cfg.backend == "mlx" else policy.describe()
    results = {"model": name, "backend": cfg.backend, "suite": suite.meta(), "steps": cfg.steps,
               "before": res["before"], "after": res["after"],
               "fixed": len(fixed), "broken": len(broken), "held_out": len(suite.tasks)}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    cmp = compare(before, after)
    (out / "COMPARE.md").write_text(to_markdown(cmp, title=out.name))
    bus.send("Coordinator", "all", f"done: {cmp['verdict']}, {cmp['before']:.1%} -> {cmp['after']:.1%} on {suite.name}, "
             f"fixed {cmp['fixed']}, broke {cmp['broken']} | {out}")
    return {**results, "compare": cmp, "out": str(out)}


def add_arguments(ap: argparse.ArgumentParser) -> None:
    for k, v in asdict(Config()).items():
        extra = {"choices": BACKENDS} if k == "backend" else {}
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v, **extra)
    ap.add_argument("--smoke", action="store_true", help="2 steps on the 12-problem smoke suite: checks the plumbing")


def config_from_args(args: argparse.Namespace) -> Config:
    cfg = Config(**{k: getattr(args, k) for k in asdict(Config())})
    if args.smoke:
        cfg.steps, cfg.tasks, cfg.group, cfg.suite = 2, 2, 4, "calc-smoke"
        cfg.name = cfg.name or f"smoke-{cfg.backend}"
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(ap)
    run(config_from_args(ap.parse_args(argv)))


if __name__ == "__main__":
    main()
