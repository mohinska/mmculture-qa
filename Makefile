# Shortcuts. `setup` and `reproduce` are the two targets the course template asks for;
# `lint` and `test` run the same checks as CI.

PYTHON ?= python3
VENV   := .venv
BIN    := $(VENV)/bin
# preds files to score with `make reproduce` (preds/ is local, generated on Kaggle)
PREDS  ?= $(filter-out %.scores.jsonl,$(wildcard preds/t2_text_dev_en_*.jsonl))

.PHONY: setup reproduce lint test

setup: ## Create .venv, install runtime + dev deps and the mmcqa package (editable), pre-commit hooks, .env
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt -r requirements-dev.txt
	$(BIN)/pip install -e .
	$(BIN)/pre-commit install
	test -f .env || cp .env.example .env

reproduce: ## Download dev and score the preds files into results/ (one PREDS=... file or all t2_text dev preds)
	$(BIN)/python scripts/download_data.py dev --task qa --no-media
	@test -n "$(PREDS)" || (echo "No preds files. Generate them on Kaggle (README: Usage) or pass PREDS=..."; exit 1)
	for p in $(PREDS); do \
		$(BIN)/python -c "import sys; from mmcqa.common.metrics import evaluate; r = evaluate(sys.argv[1], 'dev'); print(sys.argv[1], r['n'], round(r['bertscore_f1'], 4))" $$p; \
	done

lint: ## What CI runs
	$(BIN)/ruff check . && $(BIN)/ruff format --check .

test: ## Unit tests, no data needed
	$(BIN)/pytest
