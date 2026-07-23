.PHONY: help install test bench run-engine run smoke clean

help:
	@echo "Targets:"
	@echo "  install     pip install -r requirements.txt"
	@echo "  test        pytest"
	@echo "  bench       run engine benchmark; writes benchmarks/results/bench.json"
	@echo "  run-engine  start miniredis on 127.0.0.1:6380 (verify with redis-cli)"
	@echo "  run         start full app (engine + Gradio) on localhost:7860"
	@echo "  clean       remove __pycache__ and .pytest_cache"

install:
	python3 -m pip install -r requirements.txt

test:
	PYTHONPATH=src python3 pytest -q

bench:
	python3 benchmarks/bench.py

run-engine:
	PYTHONPATH=src python3 -m miniredis.server --port 6380 --maxmemory 134217728

run:
	python3 app.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache
