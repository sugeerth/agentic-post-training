"""The self-learning loop: a policy assesses itself, practises with tools, is verified, and updates itself with GRPO.

Backends (rung.selflearn.backends): `mlx` trains a real LLM with LoRA on Apple silicon; `toy` is a five-parameter
policy in pure Python that runs the identical loop in seconds on any machine.
"""
