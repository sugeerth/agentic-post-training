"""Named eval suites. A suite is a fixed, ordered list of tasks with a fingerprint, so a "before" and an "after"
can be proven to have answered the same questions.

Adding a suite = adding one entry to SUITES. Bump the name (v1 -> v2) whenever the questions change.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

from rung.selflearn import tasks as T


def fingerprint(pairs: list[tuple[str, object]]) -> str:
    """Short hash of the (question, answer) pairs, in order."""
    h = hashlib.sha256()
    for question, answer in pairs:
        h.update(f"{question}\x1f{answer}\x1e".encode())
    return h.hexdigest()[:12]


@dataclass(frozen=True)
class Suite:
    name: str
    description: str
    tasks: tuple[T.Task, ...]

    @property
    def fingerprint(self) -> str:
        return fingerprint([(t.question, t.answer) for t in self.tasks])

    def meta(self) -> dict:
        return {"name": self.name, "fingerprint": self.fingerprint, "size": len(self.tasks)}


SUITES: dict[str, tuple[str, Callable[[], list[T.Task]]]] = {
    "calc-v1": ("120 held-out calculator word problems: 20 per level, levels 1-6 (steps per problem), seed 1234",
                lambda: T.make_eval_set(per_level=20, seed=1234)),
    "calc-smoke": ("12 problems (2 per level), for plumbing checks only: far too small to measure anything",
                   lambda: T.make_eval_set(per_level=2, seed=1234)),
}


def get_suite(name: str) -> Suite:
    if name not in SUITES:
        raise SystemExit(f"unknown eval suite {name!r}; available: {', '.join(SUITES)}")
    description, build = SUITES[name]
    return Suite(name, description, tuple(build()))


def identify(fp: str) -> str | None:
    """Name of the registered suite with this fingerprint (for eval files written before suites had names)."""
    return next((name for name in SUITES if get_suite(name).fingerprint == fp), None)
