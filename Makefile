# make export HF=path/to/hf/checkpoint
HF ?= models/qwen3.5-0.8b

sync:
	uv sync --extra data

export:
	uv run kyse export $(HF) .

test:
	uv run python -m unittest discover -s tests

.PHONY: sync export test
