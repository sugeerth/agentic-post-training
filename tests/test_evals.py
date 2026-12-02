"""Before/after evals: suites, the comparison statistics, the gate, and the whole loop end to end (toy backend)."""
import json
from pathlib import Path

import pytest

from rung.cli import main
from rung.evals import compare, gate, get_suite, load_eval, run_eval, to_markdown
from rung.evals.compare import bootstrap_ci, mcnemar_p
from rung.selflearn.backends.toy import INITIAL, ToyPolicy, parse
from rung.selflearn.train import Config, run
from rung.selflearn.verifier import reward

REAL_RUN = Path(__file__).resolve().parent.parent / "runs" / "qwen0.5b-selflearn"


def _eval(rewards, level=1):
    return {"records": [{"level": level, "question": f"q{i}", "answer": i, "reward": float(r), "calls": 1}
                        for i, r in enumerate(rewards)]}


def test_suites_are_fixed_and_fingerprinted():
    a, b = get_suite("calc-v1"), get_suite("calc-v1")
    assert a.fingerprint == b.fingerprint == "d10c630233b2" and len(a.tasks) == 120
    assert get_suite("calc-smoke").fingerprint != a.fingerprint
    with pytest.raises(SystemExit):
        get_suite("nope")


def test_mcnemar_exact_values():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 5) == 1.0
    assert mcnemar_p(1, 0) == 1.0                      # one changed problem proves nothing
    assert mcnemar_p(6, 0) == pytest.approx(2 / 64)
    assert mcnemar_p(29, 2) == mcnemar_p(2, 29) < 1e-6


def test_bootstrap_ci_brackets_the_mean_and_is_deterministic():
    diffs = [1.0] * 30 + [0.0] * 60 + [-1.0] * 10
    lo, hi = bootstrap_ci(diffs)
    assert lo < 0.2 < hi and lo > 0 and bootstrap_ci(diffs) == (lo, hi)


def test_compare_counts_fixed_and_broken_and_gives_a_verdict():
    r = compare(_eval([0] * 20 + [1] * 5), _eval([1] * 20 + [0] * 1 + [1] * 4))
    assert (r["fixed"], r["broken"], r["verdict"]) == (20, 1, "improved")
    assert r["gain"] == pytest.approx(19 / 25) and "improved" in to_markdown(r)
    assert compare(_eval([1, 0, 1, 0]), _eval([1, 1, 1, 0]))["verdict"] == "no significant change"
    assert compare(_eval([1] * 20), _eval([0] * 20))["verdict"] == "regressed"


def test_compare_refuses_evals_of_different_questions():
    with pytest.raises(SystemExit, match="different questions"):
        compare(_eval([0, 1]), _eval([0, 1, 1]))


def test_gate():
    good = compare(_eval([0] * 20), _eval([1] * 20))
    assert gate(good, min_gain=0.5, max_broken=0) == []
    assert gate(good, min_gain=1.5)
    flat = compare(_eval([1, 0, 1, 0]), _eval([1, 1, 1, 0]))
    assert any("not statistically significant" in f for f in gate(flat, min_gain=0.1))


def test_committed_real_run_reproduces_its_published_numbers():
    r = compare(load_eval(REAL_RUN / "eval_before.json"), load_eval(REAL_RUN / "eval_after.json"))
    assert r["suite"]["name"] == "calc-v1" and r["n"] == 120
    assert (r["before"], r["after"], r["fixed"], r["broken"], r["verdict"]) == (0.375, 0.6, 29, 2, "improved")
    assert main(["compare", str(REAL_RUN), "--min-gain", "0.05", "--max-broken", "5"]) == 0
    assert main(["compare", str(REAL_RUN), "--min-gain", "0.5"]) == 1


def test_toy_policy_parses_every_step_and_solves_when_it_drops_nothing():
    suite = get_suite("calc-v1")
    assert all(len(parse(t.question)[1]) == t.level for t in suite.tasks)
    perfect = ToyPolicy(dict.fromkeys(INITIAL, 5.0))
    assert run_eval(suite, perfect.rollout, reward)["summary"]["accuracy"] == 1.0
    base = run_eval(suite, ToyPolicy().rollout, reward)["summary"]
    assert 0.1 < base["accuracy"] < 0.6          # starts out dropping steps


def test_whole_loop_end_to_end_with_the_toy_backend(tmp_path):
    res = run(Config(backend="toy", name="t", steps=60, seed=0), root=tmp_path, echo=False)
    out = tmp_path / "t"
    for f in ("config.json", "messages.jsonl", "steps.jsonl", "eval_before.json", "eval_after.json", "examples.json",
              "results.json", "COMPARE.md", "adapter/toy_policy.json"):
        assert (out / f).exists(), f
    assert res["compare"]["verdict"] == "improved"
    assert res["after"]["accuracy"] > res["before"]["accuracy"] + 0.3
    before = load_eval(out / "eval_before.json")
    assert before["suite"] == get_suite("calc-v1").meta() and before["tag"] == "before"
    # the saved weights reproduce the "after" eval through the standalone eval command
    assert main(["eval", "--backend", "toy", "--adapter", str(out / "adapter"), "--out", str(out / "again.json")]) == 0
    assert json.loads((out / "again.json").read_text())["summary"] == json.loads((out / "eval_after.json").read_text())["summary"]
    assert main(["compare", str(out / "eval_before.json"), str(out / "again.json"), "--min-gain", "0.3"]) == 0


def test_mlx_backend_fails_with_a_clear_message_when_mlx_is_missing(tmp_path):
    try:
        import mlx  # noqa: F401
    except ImportError:
        with pytest.raises(SystemExit, match="--backend toy"):
            run(Config(backend="mlx", name="x"), root=tmp_path, echo=False)
    else:
        pytest.skip("mlx is installed")


def test_run_viewer_builds_a_page_and_its_data_from_a_run(tmp_path):
    from rung.ui import build
    page = build(REAL_RUN, tmp_path)
    data = json.loads((tmp_path / "results.json").read_text())
    assert page.read_text().startswith("<!doctype html>") and "results.json" in page.read_text()
    assert len(data["problems"]) == 120 and len(data["training"]) == 60 and data["messages"]
    assert data["compare"]["fixed"] == 29 and data["compare"]["suite"]["name"] == "calc-v1"
    assert sum(p["after_ok"] and not p["before_ok"] for p in data["problems"]) == 29
