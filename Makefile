.PHONY: install demo smoke train compare test lint check clean

PYTHON ?= python3
RUN ?= qwen0.5b-selflearn
NAME ?= my-run

install:            ## core + dev tools (add the real-training extra with: pip install -e ".[mlx]")
	$(PYTHON) -m pip install -e ".[dev]"

demo:               ## whole loop with the toy policy: before -> train -> after -> verdict (seconds, any machine)
	rung demo

smoke:              ## 1-minute plumbing check of the real backend (Apple silicon)
	rung train --smoke

train:              ## real run (Apple silicon, about 36 minutes): make train NAME=my-run
	rung train --name $(NAME)
	rung report runs/$(NAME)

compare:            ## before/after verdict for a run, as a pass/fail gate: make compare RUN=my-run
	rung compare runs/$(RUN) --min-gain 0.05 --max-broken 5

test:
	$(PYTHON) -m pytest

lint:
	ruff check .

check: lint test demo compare   ## everything CI runs

clean:
	rm -rf build dist src/*.egg-info .pytest_cache .ruff_cache .mypy_cache runs/demo-toy runs/smoke*
	find . -type d -name __pycache__ -exec rm -rf {} +
