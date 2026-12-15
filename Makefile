# Shortcuts. `setup` and `reproduce` are the two targets the course template asks for;
# `lint` and `test` run the same checks as CI.

# 3.11-3.13 (see requires-python in pyproject.toml): faster-whisper needs onnxruntime, not built for 3.15 yet
PYTHON ?= python3.12
VENV   := .venv
BIN    := $(VENV)/bin
# preds files to score with `make reproduce` (preds/ is local, generated on Kaggle)
PREDS  ?= $(filter-out %.scores.jsonl,$(wildcard preds/t2_text_dev_en_*.jsonl))

.PHONY: setup reproduce viewer lint test

setup: ## Create .venv, install runtime + dev deps and the mmcqa package (editable), pre-commit hooks, .env
	test -x $(BIN)/python || $(PYTHON) -m venv $(VENV)
	$(BIN)/python -c "import sys; v = sys.version_info[:2]; sys.exit(0 if (3, 11) <= v <= (3, 13) else f'.venv has Python {v}, need 3.11-3.13: rm -rf .venv && make setup')"
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt -r requirements-dev.txt
	$(BIN)/pip install -e .
	$(BIN)/pre-commit install
	test -f .env || cp .env.example .env

reproduce: ## Download dev and score the preds files into results/ (one PREDS=... file or all t2_text dev preds)
	$(BIN)/python scripts/download_data.py dev --task qa --no-media
	@test -n "$(strip $(PREDS))" || (echo "No preds files. Pull them from the Hub (README: Quick start) or pass PREDS=..."; exit 1)
	for p in $(strip $(PREDS)); do \
		$(BIN)/python -c "import sys; from mmcqa.common.metrics import evaluate; r = evaluate(sys.argv[1], 'dev'); print(sys.argv[1], r['n'], round(r['bertscore_f1'], 4))" $$p; \
	done

viewer: ## Task 2 predictions viewer (Streamlit): scored dev preds side by side, for error analysis and the demo
	$(BIN)/streamlit run app/streamlit_app.py

lint: ## What CI runs
	$(BIN)/ruff check . && $(BIN)/ruff format --check .

test: ## Unit tests, no data needed
	$(BIN)/pytest
