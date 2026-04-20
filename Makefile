.PHONY: install test test-all lint format ingest eval serve clean

# ── Setup ─────────────────────────────────────────────────────────────────────
install:
	python -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt
	cp -n .env.example .env || true
	@echo "\n✓ Install complete. Fill in .env with your Azure endpoints.\n"

# ── Testing ───────────────────────────────────────────────────────────────────
test:
	# Fast tests only — no Azure credentials needed (mocked)
	pytest -m "not integration" -v

test-all:
	# All tests including integration tests (requires real .env credentials)
	pytest -v

test-cov:
	pytest -m "not integration" --cov=src --cov=api --cov-report=term-missing

# ── Code quality ──────────────────────────────────────────────────────────────
lint:
	ruff check src/ api/ config/ tests/ scripts/

format:
	ruff format src/ api/ config/ tests/ scripts/

typecheck:
	mypy src/ api/ config/ --ignore-missing-imports

# ── Pipeline commands ─────────────────────────────────────────────────────────
ingest:
	# Usage: make ingest FOLDER=data/raw STRATEGY=sentence
	python scripts/ingest_docs.py \
		--folder $(or $(FOLDER),data/raw) \
		--strategy $(or $(STRATEGY),sentence) \
		--chunk-size 512 \
		--overlap 64 \
		--overwrite

eval:
	# Usage: make eval (runs against data/eval_set.json)
	python scripts/run_evaluation.py \
		--test-set data/eval_set.json \
		--output docs/eval_report.json

# ── Local development ─────────────────────────────────────────────────────────
serve:
	uvicorn api.main:app --reload --port 8000

# ── Azure deployment ──────────────────────────────────────────────────────────
deploy:
	az webapp up \
		--name doc-qa-app \
		--resource-group rg-doc-qa \
		--runtime "PYTHON:3.11" \
		--sku B2 \
		--logs

assign-identity:
	az webapp identity assign \
		--name doc-qa-app \
		--resource-group rg-doc-qa

# ── Cleanup ───────────────────────────────────────────────────────────────────
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	@echo "✓ Clean complete"