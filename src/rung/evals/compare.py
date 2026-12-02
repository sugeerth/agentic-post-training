"""Before/after comparison of two evals of the same suite. Pure Python, no model needed.

Both evals answered the same questions, so the comparison is paired: what matters is the problems whose outcome
changed. `fixed` went wrong -> right, `broken` went right -> wrong.

  gain       accuracy after - accuracy before
  95% CI     paired bootstrap over problems (resample problems, keep each before/after pair together)
  p-value    exact McNemar test: if training did nothing, a changed problem is equally likely to be fixed or broken
  verdict    improved / regressed when p < alpha, otherwise "no significant change"
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from rung.evals.suites import fingerprint, identify


def load_eval(path: Path) -> dict:
    data = json.loads(Path(path).read_text())
    if "records" not in data:
        raise SystemExit(f"{path} is not an eval file (no 'records')")
    return data


def mcnemar_p(fixed: int, broken: int) -> float:
    """Exact two-sided McNemar p-value: a binomial(fixed + broken, 1/2) at least as lopsided as the one observed."""
    n, k = fixed + broken, min(fixed, broken)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def bootstrap_ci(diffs: list[float], level: float = 0.95, resamples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """Percentile interval for the mean of the per-problem differences (after - before)."""
    rng, n = random.Random(seed), len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    lo = means[int((1 - level) / 2 * resamples)]
    hi = means[min(resamples - 1, int((1 + level) / 2 * resamples))]
    return lo, hi


def compare(before: dict, after: dict, alpha: float = 0.05) -> dict:
    b, a = before["records"], after["records"]
    fb = fingerprint([(r["question"], r["answer"]) for r in b])
    fa = fingerprint([(r["question"], r["answer"]) for r in a])
    if fb != fa:
        raise SystemExit(f"cannot compare: the two evals answered different questions (before {len(b)} problems, "
                         f"fingerprint {fb}; after {len(a)} problems, fingerprint {fa}). Re-run both on the same suite.")
    n = len(b)
    diffs = [y["reward"] - x["reward"] for x, y in zip(b, a, strict=True)]
    fixed, broken = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    acc_b, acc_a = sum(r["reward"] for r in b) / n, sum(r["reward"] for r in a) / n
    lo, hi = bootstrap_ci(diffs)
    p = mcnemar_p(fixed, broken)
    gain = acc_a - acc_b
    verdict = "no significant change" if p >= alpha or gain == 0 else ("improved" if gain > 0 else "regressed")
    levels = sorted({r["level"] for r in b})
    by_level = []
    for lv in levels:
        idx = [i for i, r in enumerate(b) if r["level"] == lv]
        by_level.append({"level": lv, "n": len(idx),
                         "before": sum(b[i]["reward"] for i in idx) / len(idx),
                         "after": sum(a[i]["reward"] for i in idx) / len(idx),
                         "fixed": sum(diffs[i] > 0 for i in idx), "broken": sum(diffs[i] < 0 for i in idx)})
    suite = after.get("suite") or before.get("suite") or {"name": identify(fb) or "unnamed"}
    return {"suite": {**suite, "fingerprint": fb, "size": n}, "n": n, "before": acc_b, "after": acc_a, "gain": gain,
            "ci95": [lo, hi], "fixed": fixed, "broken": broken, "p_value": p, "alpha": alpha, "verdict": verdict,
            "by_level": by_level,
            "calls": [sum(r["calls"] for r in x) / n for x in (b, a)]}


def gate(result: dict, min_gain: float | None = None, max_broken: int | None = None) -> list[str]:
    """Reasons the comparison fails the acceptance gate (empty list = pass)."""
    fails = []
    if min_gain is not None:
        if result["gain"] < min_gain:
            fails.append(f"gain {result['gain']:+.1%} is below the required {min_gain:+.1%}")
        if result["verdict"] != "improved":
            fails.append(f"gain is not statistically significant (p = {result['p_value']:.3g})")
    if max_broken is not None and result["broken"] > max_broken:
        fails.append(f"{result['broken']} problems broken, more than the allowed {max_broken}")
    return fails


def _p(p: float) -> str:
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def to_markdown(r: dict, title: str = "") -> str:
    pts = lambda x: f"{100 * x:+.1f} pts"  # noqa: E731
    s = r["suite"]
    md = [f"# Before / after: {title}" if title else "# Before / after", "",
          f"Suite `{s['name']}` ({r['n']} problems, fingerprint `{s['fingerprint']}`), greedy decoding, "
          "same questions before and after.", "",
          f"**Verdict: {r['verdict']}.** Accuracy {r['before']:.1%} -> {r['after']:.1%} "
          f"({pts(r['gain'])}, 95% CI {pts(r['ci95'][0])} to {pts(r['ci95'][1])}). "
          f"Fixed {r['fixed']}, broke {r['broken']}; exact McNemar p {_p(r['p_value'])}.", "",
          "| | n | before | after | fixed | broken |", "|---|---|---|---|---|---|",
          f"| **all** | {r['n']} | **{r['before']:.1%}** | **{r['after']:.1%}** | {r['fixed']} | {r['broken']} |"]
    md += [f"| level {x['level']} | {x['n']} | {x['before']:.0%} | {x['after']:.0%} | {x['fixed']} | {x['broken']} |"
           for x in r["by_level"]]
    md += ["", f"Tool calls per problem: {r['calls'][0]:.2f} -> {r['calls'][1]:.2f}.", ""]
    return "\n".join(md)


def compare_run(run: Path, alpha: float = 0.05) -> dict:
    """Compare eval_before.json and eval_after.json inside a run folder."""
    return compare(load_eval(run / "eval_before.json"), load_eval(run / "eval_after.json"), alpha)
