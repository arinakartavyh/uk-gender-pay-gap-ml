.PHONY: install test tune benchmark

install:
	pip install -r requirements.txt

test:
	pytest -q tests

tune:
	python scripts/tune.py

benchmark:
	python scripts/run_benchmark.py
