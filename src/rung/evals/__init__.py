"""Evals: named suites, one runner, and a paired before/after comparison with a pass/fail gate."""
from rung.evals.compare import compare, compare_run, gate, load_eval, to_markdown
from rung.evals.runner import run_eval, save_eval
from rung.evals.suites import SUITES, Suite, get_suite

__all__ = ["SUITES", "Suite", "compare", "compare_run", "gate", "get_suite", "load_eval", "run_eval", "save_eval",
           "to_markdown"]
