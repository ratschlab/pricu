.PHONY: install install-dev sync format lint type-check test test-cov examples clean help

# Detect if uv is available
UV := $(shell command -v uv 2> /dev/null)
ifdef UV
    PIP := uv pip
else
    PIP := pip
endif

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

venv:  ## Create virtual environment (uses uv if available)
ifdef UV
	uv venv
else
	python -m venv .venv
endif
	@echo "Activate with: source .venv/bin/activate"

install:  ## Install package
	$(PIP) install -e .

install-dev:  ## Install package with dev dependencies
	$(PIP) install -e ".[dev]"

sync:  ## Sync dependencies (uv only)
ifdef UV
	uv pip sync pyproject.toml
else
	@echo "uv not found, using pip install instead"
	pip install -e ".[dev]"
endif

format:  ## Format code with ruff
	ruff format src/ tests/

lint:  ## Lint code with ruff
	ruff check src/ tests/

lint-fix:  ## Lint and fix code with ruff
	ruff check --fix src/ tests/

type-check:  ## Type check with mypy
	mypy src/

test:  ## Run tests
	pytest

test-cov:  ## Run tests with coverage
	pytest --cov=pricu --cov-report=html --cov-report=term

test-fast:  ## Run the unit suite in parallel (data tests excluded; they must run serially)
	pytest -m "not (integration or comparison or extensive)" -n auto

examples:  ## Run the notebooks in examples/ and store their outputs (needs .[dev,examples])
	python scripts/run_examples.py

clean:  ## Clean build artifacts
	rm -rf build/ dist/ *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

check: format lint type-check test  ## Run all checks (format, lint, type, test)

build:  ## Build package
	python -m build

bench:  ## Benchmark on the demos (BENCH_ID=<machine label> BENCH_DATA=<data dir>, see benchmarks/README.md)
	python benchmarks/run.py --id $(BENCH_ID) $(if $(BENCH_DATA),--data-dir $(BENCH_DATA))

.DEFAULT_GOAL := help
