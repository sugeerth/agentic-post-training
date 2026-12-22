# Rung

**New:** [post-training an agent on any chat model](https://sugeerth.github.io/agentic-post-training/any-model.html), with code in [`examples/any_model`](examples/any_model) and a picture-reading agent in [`examples/multimodal_agent`](examples/multimodal_agent).

[![CI](https://github.com/sugeerth/agentic-post-training/actions/workflows/ci.yml/badge.svg)](https://github.com/sugeerth/agentic-post-training/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Demo](https://img.shields.io/badge/Demo-GitHub%20Pages-blue)](https://sugeerth.github.io/agentic-post-training/demo.html)

**Self-learning agentic RL post-training, with a measured before/after eval on every run.**

<p align="center"><a href="https://sugeerth.github.io/agentic-post-training/demo.html"><img src=".github/demo.png" alt="Rung demo: the real training run, held-out accuracy 37.5% to 60.0%" width="880"></a></p>
<p align="center"><b><a href="https://sugeerth.github.io/agentic-post-training/demo.html">Replay the real run in your browser →</a></b></p>

A small model teaches itself to use a calculator on multi-step word problems, with no human labels. Five agents
run the loop: it tests itself, picks what to practise, attempts problems with the tool, has its answers checked, and
updates its own weights with GRPO. Every run ends with a verdict on a fixed, named eval suite:

```
Verdict: improved. Accuracy 37.5% -> 60.0% (+22.5 pts, 95% CI +15.0 pts to +30.8 pts).
Fixed 29, broke 2; exact McNemar p < 0.0001.
```

That is the committed real run: Qwen2.5-0.5B-Instruct-4bit, 60 steps, 36 minutes on an Apple M3 Pro.

## What is real and what is not

| Part | Status |
|---|---|
| `rung.selflearn` + `mlx` backend | **Real training.** LoRA + GRPO on an LLM. Needs Apple silicon. Results below are measured. |
| `rung.evals` | **Real.** Named suites, eval runner, paired before/after comparison, pass/fail gate. Pure Python. |
| `rung.selflearn` + `toy` backend | **Real loop, toy policy.** A 5-parameter policy, not a language model. Runs anywhere in under a second. |
| `rung.sim` | **Simulation.** The older multi-agent pipeline: its training curves and benchmark scores are generated, not measured. |

## Try it in one minute (any machine)

```bash
pip install -e ".[dev]"
rung demo
```

`rung demo` runs the whole loop with the toy policy: before eval, 60 self-learning steps, after eval, verdict. It
uses the same tasks, tool, verifier, curriculum, GRPO advantages, eval suite and comparison as a real run; only the
policy is a stand-in. Its numbers say the plumbing works, nothing about LLMs.

## The before/after workflow

```bash
pip install -e ".[mlx]"                    # Apple silicon
rung train --smoke                         # 1 minute: checks the plumbing
rung train --name my-run                   # before eval -> train -> after eval -> runs/my-run/COMPARE.md
rung compare runs/my-run --min-gain 0.05 --max-broken 5    # exit code 1 if the run did not earn its keep
rung report runs/my-run                    # REPORT.md + report.png
```

Each step on its own:

| Command | What it does |
|---|---|
| `rung suites` | lists the named eval suites and their fingerprints |
| `rung eval --out before.json` | evaluates the base model on a suite (default `calc-v1`) |
| `rung eval --adapter runs/my-run/adapter --out after.json` | evaluates trained weights on the same suite |
| `rung compare before.json after.json` | paired verdict; refuses if the two files answered different questions |
| `rung ask --adapter runs/my-run/adapter --question "..."` | one question, base vs trained, side by side |
| `rung ui runs/my-run` | builds the run viewer web page (`docs/results.html`): verdict, every problem, curves, agent log |
| `rung publish runs/my-run` | updates the web demo's data |

How the comparison is made (`src/rung/evals/compare.py`):

- **Same questions.** A suite is a fixed list of problems with a fingerprint. `calc-v1` is 120 held-out problems,
  20 per level, level = number of steps. Training tasks are generated fresh and never include a held-out question.
- **Paired.** Each problem is scored before and after, so the result is the count of problems *fixed* and *broken*.
- **Uncertainty.** 95% confidence interval from a paired bootstrap; p-value from the exact McNemar test.
- **Verdict.** `improved`, `regressed`, or `no significant change`.
- **Gate.** `--min-gain` and `--max-broken` turn the verdict into an exit code, for CI or a release checklist.

## Result: Qwen2.5-0.5B-Instruct-4bit, 60 steps

Suite `calc-v1`, greedy decoding. Reproduce the table from the committed eval files with
`rung compare runs/qwen0.5b-selflearn`.

| | n | before | after | fixed | broken |
|---|---|---|---|---|---|
| **all** | 120 | **37.5%** | **60.0%** | 29 | 2 |
| level 1 | 20 | 90% | 100% | 2 | 0 |
| level 2 | 20 | 75% | 95% | 4 | 0 |
| level 3 | 20 | 20% | 70% | 10 | 0 |
| level 4 | 20 | 25% | 45% | 6 | 2 |
| level 5 | 20 | 10% | 35% | 5 | 0 |
| level 6 | 20 | 5% | 15% | 2 | 0 |

Calculator calls per problem went from 0.97 to 2.50: the base model often answers after its first calculation and
drops the remaining steps; after self-learning it keeps calling the tool until every step is done.
Full report: [`runs/qwen0.5b-selflearn/REPORT.md`](runs/qwen0.5b-selflearn/REPORT.md).
Browse the run in the [run viewer](https://sugeerth.github.io/agentic-post-training/results.html): the verdict, a map of all
120 problems, both attempts at each one side by side, the training curves and the agents' message log.
The [web demo](https://sugeerth.github.io/agentic-post-training/demo.html) replays every held-out problem and the
agents' message log.

![self-learning report](runs/qwen0.5b-selflearn/report.png)

**Example (level 6, answer 20864).** A farm has 1815 eggs. It gives away 1306 eggs. It receives 34 baskets with 16 eggs each. It gets 640 more eggs. It gives away 389 eggs. Then the number of eggs at the farm quadruples. Then the number of eggs at the farm quadruples. How many eggs does the farm have now?

```
BASE MODEL (wrong)
<calc>1815 - 1306 + 34 * 16 + 640 - 389</calc>

<result>1304</result>
<answer>1304</answer>

AFTER SELF-LEARNING (right)
<calc>1815 - 1306 + 34 * 16 + 640 - 389</calc>

<result>1304</result>
<calc>1304 * 4</calc>

<result>5216</result>
<calc>5216 * 4</calc>

<result>20864</result>
<answer>20864</answer>
```

**What it learned.** Calculator calls per problem went from 0.97 to 2.50. The base model often answers after its first
calculation and drops the remaining steps; after self-learning it keeps calling the tool until every step is done.

**Live check on a new question** (in neither the training data nor the held-out set; answer 5110):

```
$ python3 -m selflearn.demo --adapter runs/qwen0.5b-selflearn/adapter --answer 5110 --question "A bakery has 2400 cookies.
  It gives away 950 cookies. It receives 25 trays with 36 cookies each. Then the number of cookies at the bakery doubles.
  It gets 410 more cookies. How many cookies does the bakery have now?"

=== BASE MODEL  -> wrong                       (skipped the "doubles" step)
<calc>2400 - 950 + 25 * 36 + 410</calc>  <result>2760</result>  <answer>2760</answer>

=== AFTER SELF-LEARNING  -> correct
<calc>2400 - 950 + 25 * 36</calc>  <result>2350</result>
<calc>2350 * 2 + 410</calc>  <result>5110</result>
<calc>5110</calc>  <result>5110</result>  <answer>5110</answer>      (one redundant check, a habit it picked up)
```

**Limits.** One seed, one small model, synthetic word problems, and the suite is in-distribution (same generator
as the practice tasks, different questions). The gain is well outside noise for this run; other seeds, models and
tasks need their own runs. See [`ROADMAP.md`](ROADMAP.md).

## How the loop works

![architecture](docs/selflearn-architecture.svg)

| Agent | One job | File (`src/rung/selflearn/`) |
|---|---|---|
| Assessor | greedy accuracy on the eval suite, per level | `agents.py`, `../evals/runner.py` |
| Curriculum | samples levels with probability ∝ `1 − pᴳ − (1 − p)ᴳ`: the chance a group of its own attempts disagrees, i.e. carries GRPO signal | `curriculum.py` |
| Actor | multi-turn tool use: `<calc>…</calc>` → `<result>…</result>` → `<answer>…</answer>` | `rollout.py`, `tools.py` |
| Verifier | binary, exact reward from the final answer | `verifier.py` |
| Learner | GRPO: group-relative advantages, groups with no spread dropped, loss only on model-written tokens | `advantages.py`, `grpo.py` |

The Coordinator (`coordinator.py`) runs `assess → calibrate → [propose → act → verify → observe → learn] × steps →
re-assess`. It imports no ML library and is tested with fake agents. Agents report on a message bus (`bus.py`),
logged to `messages.jsonl`.

A backend supplies the policy: four methods (`rollout`, `step`, `save`, `describe`) in
`src/rung/selflearn/backends/`. Adding a backend, a tool (`tools.py`) or an eval suite (`evals/suites.py`) is one
new entry; the loop does not change.

Design notes: LoRA scale 2 (mlx's default of 20 collapsed the policy in one step in a smoke test); one on-policy
update per batch, so no PPO clipping or KL term is needed at this scale.

## Layout

```
src/rung/
  cli.py          the `rung` command
  selflearn/      the loop: agents, coordinator, curriculum, tasks, tools, verifier, report
    backends/     mlx (real LLM) and toy (pure Python)
  evals/          suites, runner, before/after comparison
  ui/             run viewer page (`rung ui`)
  sim/            simulated pipeline (agents, techniques, pipeline, optimization, core, backends)
runs/             one folder per named run; the committed real run is runs/qwen0.5b-selflearn
tests/            119 tests, no model or GPU needed
docs/             GitHub Pages demo; docs/history has the old audit and plan
examples/         scripts for the simulated pipeline
notebooks/        Colab and Kaggle notebooks (self-contained)
```

Files in a run folder: `config.json`, `messages.jsonl`, `steps.jsonl`, `eval_before.json`, `eval_after.json`,
`examples.json`, `results.json`, `COMPARE.md`, `REPORT.md`, `report.png`, `adapter/` (weights, not committed).

## The simulated pipeline (`rung.sim`)

An earlier design: a Coordinator dispatching Training, Optimization and Evaluation agents over an asyncio message
bus, with a technique registry and YAML run-specs. It is useful as a sketch of orchestration, and it runs without a
GPU, but **it does not train or evaluate a model**: loss curves come from a decay formula and benchmark scores from
a random number generator. Seven techniques (PPO, GRPO, DPO, SPO, RLHF, KTO, ORPO) include real loss functions that
run when `torch` is installed; RLAIF, SPIN, SimPO and IPO are stubs.

```bash
rung sim list techniques
rung sim run examples/orpo_quickstart/run.yaml --dry-run
python3 examples/agent_demo.py
```

The notebooks ([Colab](https://colab.research.google.com/github/sugeerth/agentic-post-training/blob/main/notebooks/agentic_post_training_colab.ipynb),
[Kaggle](https://www.kaggle.com/kernels/welcome?src=https://github.com/sugeerth/agentic-post-training/blob/main/notebooks/agentic_post_training_kaggle_t4x2.ipynb))
are self-contained and do not import this package.

## Development

```bash
make install    # pip install -e ".[dev]"
make check      # lint, tests, toy demo, before/after gate on the committed run (what CI runs)
```

## License

Apache 2.0, see [LICENSE](LICENSE).
