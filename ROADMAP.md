# Roadmap

Each item is small enough to finish in one sitting and has a check that says when it is done. "Before" is the
state today; "done when" is a command that passes.

## Done

| Item | Check |
|---|---|
| One installable package (`src/rung`), one command (`rung`) | `pip install -e ".[dev]" && rung --help` |
| Named eval suites with fingerprints | `rung suites` |
| Paired before/after comparison with a gate | `rung compare runs/qwen0.5b-selflearn --min-gain 0.05` |
| Whole loop runs on any machine (toy policy) | `rung demo` |
| CI: lint, tests, toy loop, gate on the real run | `make check` |
| Simulated code separated from real code | everything simulated lives in `src/rung/sim/` |

## Next, in order

| # | Item | Before | Done when | Size |
|---|---|---|---|---|
| 1 | Re-run the real backend after the restructure | The `mlx` path was moved, not re-run (no Apple silicon in CI) | `rung train --smoke` finishes on a Mac, then `rung train --name qwen-v2 && make compare RUN=qwen-v2` passes | 1 hour |
| 2 | Three seeds | One seed; run-to-run variance unknown | `rung train --seed {0,1,2}`; all three pass the gate; README reports the range | 2 hours of compute |
| 3 | Out-of-distribution suite `calc-ood-v1` | `calc-v1` uses the same generator as practice | New entry in `evals/suites.py` (levels 7-8, an unseen theme); before/after reported next to `calc-v1` | half a day |
| 4 | Regression suite | Nothing checks that training left other abilities alone | A small no-tool arithmetic or chat suite; `rung compare ... --max-broken N` passes on it | half a day |
| 5 | `torch` backend | Real training needs Apple silicon | `rung train --backend torch --smoke` on Linux/CUDA; the four `Policy` methods in `backends/torch.py` | 1-2 days |
| 6 | Give `rung.sim` real evals or retire it | `EvaluationAgent` reports random scores | It calls `rung.evals.run_eval`, or `src/rung/sim` is deleted | 1 day |

Not planned: more simulated techniques, cloud backends, or a docs site, until items 1-5 are done.

History: the May 2026 audit and refactor plan for the simulated pipeline are in [`docs/history/`](docs/history/).
