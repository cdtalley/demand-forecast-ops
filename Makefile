.PHONY: install test lint demo quick

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check . && ruff format --check .

# Full study (about 10-15 minutes): regenerates everything under docs/
demo:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 demand-forecast-ops demo --out docs --cache cache

# Small configuration, about 15 seconds
quick:
	demand-forecast-ops demo --quick --out /tmp/dfo-quick
