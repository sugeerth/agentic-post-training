"""Rung: self-learning agentic RL post-training with measured before/after evals.

  rung.selflearn   the real loop: assess -> practise -> verify -> learn (GRPO) -> re-assess
  rung.evals       named eval suites, the eval runner, and the paired before/after comparison
  rung.sim         the older simulated multi-agent pipeline (no real training or evaluation)
"""

__version__ = "0.2.0"
