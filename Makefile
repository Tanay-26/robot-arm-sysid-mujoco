.PHONY: help install dev run fast mass clean test lint format report docker-build docker-run

PY ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

help:                ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

$(BIN)/python:
	$(PY) -m venv $(VENV)

install: $(BIN)/python  ## create the venv and install the package
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e .

dev: $(BIN)/python   ## install with the test/lint extras
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

run: ## full experiment: collect -> identify -> evaluate -> report
	$(BIN)/sysid run -c configs/default.yaml

fast: ## smoke test (~20 s): a reduced experiment end to end
	$(BIN)/sysid run -c configs/fast.yaml

mass: ## 28-parameter variant that also identifies link masses
	$(BIN)/sysid run -c configs/with_mass.yaml

report: ## re-render figures and report.html from the collected data
	$(BIN)/sysid report -c configs/default.yaml

test: ## run the test suite
	$(BIN)/pytest tests -q

lint: ## ruff check
	$(BIN)/ruff check src tests

format: ## ruff format
	$(BIN)/ruff format src tests

clean: ## delete generated data, results and caches
	$(BIN)/python scripts/clean.py

docker-build: ## build the container image
	docker build -t robot-arm-sysid .

docker-run: ## run the full experiment in the container, writing output to ./results
	docker run --rm -v "$$(pwd)/results:/app/results" -v "$$(pwd)/data:/app/data" robot-arm-sysid
