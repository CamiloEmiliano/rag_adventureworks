PYTHON ?= .venv/bin/python

.PHONY: install-dev lock test coverage lint format-check typecheck build audit quality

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

quality: test coverage lint format-check typecheck build audit
