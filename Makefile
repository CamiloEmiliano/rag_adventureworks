PYTHON ?= .venv/bin/python

.PHONY: install-dev lock test coverage lint format-check typecheck build audit quality validate-database-role validate-evaluation validate-few-shot evaluate

install-dev:
	$(PYTHON) -m pip install --require-hashes -r requirements-dev.lock.txt
	$(PYTHON) -m pip install --no-deps -e .

lock:
	$(PYTHON) -m piptools compile \
		--allow-unsafe \
		--generate-hashes \
		--strip-extras \
		--upgrade \
		--output-file=requirements.lock.txt \
		requirements.txt
	$(PYTHON) -m piptools compile \
		--allow-unsafe \
		--generate-hashes \
		--strip-extras \
		--all-extras \
		--all-build-deps \
		--upgrade \
		--constraint=requirements.txt \
		--output-file=requirements-dev.lock.txt \
		pyproject.toml

test:
	$(PYTHON) -m pytest

coverage:
	$(PYTHON) -m pytest --cov --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check .

format-check:
	$(PYTHON) -m ruff format --check .

typecheck:
	$(PYTHON) -m mypy

build:
	$(PYTHON) -m build

audit:
	$(PYTHON) -m pip_audit --require-hashes -r requirements.lock.txt
	$(PYTHON) -m pip_audit --require-hashes -r requirements-dev.lock.txt

validate-database-role:
	RUN_DATABASE_ROLE_TESTS=1 $(PYTHON) -m pytest -q tests/test_database_role_integration.py

validate-evaluation:
	$(PYTHON) -m evaluation --validate-only

evaluate:
	$(PYTHON) -m evaluation --output eval/baseline_report.json

validate-few-shot:
	$(PYTHON) -m few_shot

quality: test coverage lint format-check typecheck build audit
