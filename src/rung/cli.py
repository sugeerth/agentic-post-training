"""rung: self-learning agentic RL post-training with measured before/after evals.

  rung demo                              whole loop with the toy policy: before -> train -> after -> verdict (seconds)
  rung train --name NAME                 real training on Apple silicon (does the before and after evals itself)
  rung eval --out FILE [--adapter DIR]   one eval of a named suite, on its own
  rung compare RUN | BEFORE AFTER        paired before/after verdict; --min-gain turns it into a pass/fail gate
  rung suites                            list the named eval suites
  rung report RUN                        REPORT.md + report.png for a run
  rung ui RUN                            web page for a run: verdict, every problem, curves, agent log (docs/)
  rung ask --adapter DIR --question Q    one question, base model vs trained, side by side
  rung publish RUN                       push a run's data to the web demo (docs/)
  rung sim ...                           the older simulated pipeline (no real training)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _demo(args) -> int:
    from rung.selflearn.train import Config, run
    res = run(Config(backend="toy", name=args.name, steps=args.steps, seed=args.seed), echo=not args.quiet)
    print("\n" + (Path(res["out"]) / "COMPARE.md").read_text())
    print(f"This was the toy policy (5 parameters, no language model). Files: {res['out']}/\n"
          "Real run on Apple silicon: pip install -e \".[mlx]\" && rung train --name my-run")
    return 0


def _train(args) -> int:
    from rung.selflearn.train import config_from_args, run
    res = run(config_from_args(args))
    print("\n" + (Path(res["out"]) / "COMPARE.md").read_text())
    return 0


def _eval(args) -> int:
    from rung.evals import get_suite, run_eval, save_eval
    from rung.selflearn.backends import load_policy
    from rung.selflearn.verifier import reward
    suite = get_suite(args.suite)
    policy = load_policy(args.backend, model=args.model, adapter=args.adapter, trainable=False, seed=args.seed)
    tag = args.tag or ("after" if args.adapter else "before")
    result = run_eval(suite, policy.rollout, reward, tag, policy.describe())
    path = save_eval(result, Path(args.out))
    s = result["summary"]
    print(f"{tag}: {suite.name} accuracy {s['accuracy']:.1%} ("
          + " ".join(f"L{k} {v:.0%}" for k, v in s["by_level"].items()) + f") -> {path}")
    return 0


def _compare(args) -> int:
    from rung.evals import compare, gate, load_eval, to_markdown
    if len(args.paths) == 1:
        run = Path(args.paths[0])
        before, after, title = run / "eval_before.json", run / "eval_after.json", run.name
    elif len(args.paths) == 2:
        before, after = map(Path, args.paths)
        title = ""
    else:
        raise SystemExit("usage: rung compare RUN_DIR   or   rung compare BEFORE.json AFTER.json")
    result = compare(load_eval(before), load_eval(after), alpha=args.alpha)
    fails = gate(result, args.min_gain, args.max_broken)
    gated = args.min_gain is not None or args.max_broken is not None
    if args.json:
        print(json.dumps({**result, "gate": {"passed": not fails, "failures": fails} if gated else None}, indent=1))
    else:
        md = to_markdown(result, title)
        print(md)
        if args.out:
            Path(args.out).write_text(md)
        if gated:
            print("GATE: " + ("pass" if not fails else "FAIL: " + "; ".join(fails)))
    return 1 if fails else 0


def _suites(args) -> int:
    from rung.evals import SUITES, get_suite
    for name, (description, _) in SUITES.items():
        s = get_suite(name)
        print(f"{name:<12} {len(s.tasks):>4} problems  fingerprint {s.fingerprint}  {description}")
    return 0


def _report(args) -> int:
    from rung.selflearn.report import build
    print(build(Path(args.run), chart=not args.no_chart))
    return 0


def _ui(args) -> int:
    from rung.ui import build
    page = build(Path(args.run), Path(args.out))
    print(f"{page}  (view it with: python3 -m http.server -d {page.parent}  then open /results.html)")
    return 0


def _publish(args) -> int:
    from rung.selflearn.publish import build
    print(build(Path(args.run)))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["sim"]:                     # hand the rest to the simulated pipeline's own CLI
        from rung.sim.pipeline.cli import main as sim_main
        return sim_main(argv[1:])
    if argv[:1] == ["ask"]:                     # needs mlx; has its own arguments
        from rung.selflearn.demo import main as ask_main
        ask_main(argv[1:])
        return 0

    ap = argparse.ArgumentParser(prog="rung", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    p = sub.add_parser("demo", help="whole loop with the toy policy, in seconds")
    p.add_argument("--name", default="demo-toy")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quiet", action="store_true", help="do not print the agents' messages")
    p.set_defaults(func=_demo)

    p = sub.add_parser("train", help="before eval -> self-learning -> after eval -> verdict")
    from rung.selflearn.train import DEFAULT_MODEL, add_arguments
    add_arguments(p)
    p.set_defaults(func=_train)

    p = sub.add_parser("eval", help="run one eval of a named suite")
    p.add_argument("--suite", default="calc-v1")
    p.add_argument("--backend", default="mlx", choices=("mlx", "toy"))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--adapter", default=None, help="trained weights (runs/<name>/adapter); omit for the base policy")
    p.add_argument("--tag", default="", help="label stored in the file (default: before / after)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="where to write the eval JSON")
    p.set_defaults(func=_eval)

    p = sub.add_parser("compare", help="paired before/after verdict")
    p.add_argument("paths", nargs="+", help="a run folder, or BEFORE.json AFTER.json")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--min-gain", type=float, default=None,
                   help="gate: exit 1 unless accuracy rose by at least this (0.05 = 5 points) and significantly")
    p.add_argument("--max-broken", type=int, default=None, help="gate: exit 1 if more problems than this were broken")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", default=None, help="also write the markdown here")
    p.set_defaults(func=_compare)

    sub.add_parser("suites", help="list named eval suites").set_defaults(func=_suites)

    p = sub.add_parser("report", help="REPORT.md + report.png for a run")
    p.add_argument("run")
    p.add_argument("--no-chart", action="store_true", help="skip report.png (no matplotlib needed)")
    p.set_defaults(func=_report)

    p = sub.add_parser("ui", help="web page for a run")
    p.add_argument("run")
    p.add_argument("--out", default="docs", help="folder to write results.html and results.json into")
    p.set_defaults(func=_ui)

    p = sub.add_parser("publish", help="update the web demo's data from a run")
    p.add_argument("run")
    p.set_defaults(func=_publish)

    sub.add_parser("ask", help="one question, base vs trained (mlx)")
    sub.add_parser("sim", help="the older simulated pipeline")

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
