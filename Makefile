MODEL ?= local-llama
LIMIT ?= 2
SAMPLES ?= 1

BENCH := uv run personal-llm-benchmark

.PHONY: help smoke run

help:
	@echo "make smoke  quick check: $(LIMIT) questions, $(SAMPLES) judge sample(s), model $(MODEL), verbose (shows question and verdict text)"
	@echo "make run    full benchmark of model $(MODEL)"
	@echo "Override with e.g. make smoke MODEL=other LIMIT=5"

smoke:
	$(BENCH) run --model $(MODEL) --limit $(LIMIT) --samples $(SAMPLES) --verbose

run:
	$(BENCH) run --model $(MODEL)
