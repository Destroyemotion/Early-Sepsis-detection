# Makefile for the Early-Stage Sepsis Detection project.
#
# Layout:
#   backend/   Python ML pipeline + FastAPI serving API
#   frontend/  React dashboard (Vite)
#
# Recipe lines MUST be TAB-indented (required by make).
# Run `make` or `make help` to list every target.

# Prefer the project virtualenv over whatever `python3` happens to resolve to.
# Bare `python3` picks up /Library/Frameworks/Python.framework on macOS even
# when .venv exists, which fails with `ModuleNotFoundError: No module named
# 'motor'`. Using the venv interpreter by absolute path means no target ever
# depends on the venv being activated first.
VENV_PYTHON := $(CURDIR)/.venv/bin/python
PYTHON    ?= $(if $(wildcard $(VENV_PYTHON)),$(VENV_PYTHON),python3)
BACKEND   ?= backend
FRONTEND  ?= frontend
DATA      ?= data/synthetic.csv
ARTIFACTS ?= artifacts
API_PORT  ?= 8000
WEB_PORT  ?= 5173

.DEFAULT_GOAL := help
.PHONY: help install install-api install-web demo generate train \
        api web seed reseed predict-demo mongo mongo-stop test test-api test-web lint clean clean-web

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------- install ----

install: ## Install ML pipeline dependencies (numpy/pandas/sklearn/xgboost/lightgbm/shap)
	cd $(BACKEND) && $(PYTHON) -m pip install -r requirements.txt

install-api: ## Install serving dependencies (fastapi/uvicorn/motor/pydantic)
	cd $(BACKEND) && $(PYTHON) -m pip install -r requirements-api.txt

install-web: ## Install React dependencies
	cd $(FRONTEND) && npm install

# ------------------------------------------------------------- ML pipeline ---

demo: ## End-to-end demo on synthetic data (generate -> train -> evaluate)
	cd $(BACKEND) && $(PYTHON) main.py demo

generate: ## Generate a synthetic dataset -> backend/$(DATA)
	cd $(BACKEND) && $(PYTHON) main.py generate --out $(DATA)

train: ## Train + evaluate on backend/$(DATA)
	cd $(BACKEND) && $(PYTHON) main.py train --data $(DATA)

# ----------------------------------------------------------------- serving ---

mongo: ## Start MongoDB in Docker (required before `make api`)
	docker start sepsis-mongo 2>/dev/null \
		|| docker run -d -p 27017:27017 --name sepsis-mongo mongo:7

mongo-stop: ## Stop the MongoDB container
	docker stop sepsis-mongo

api: ## Run the FastAPI server on :$(API_PORT) with autoreload
	cd $(BACKEND) && $(PYTHON) -m uvicorn api.main:app --reload --port $(API_PORT)

web: ## Run the React dev server on :$(WEB_PORT)
	cd $(FRONTEND) && npm run dev -- --port $(WEB_PORT)

seed: ## Fill the running API with a synthetic 7-patient ward
	cd $(BACKEND) && $(PYTHON) seed.py --url http://127.0.0.1:$(API_PORT)

reseed: ## Clear the board, then seed it fresh (use before a demo)
	cd $(BACKEND) && $(PYTHON) seed.py --url http://127.0.0.1:$(API_PORT) --clear

predict-demo: ## Generate varied patients, score them with the model, print predictions
	cd $(BACKEND) && $(PYTHON) predict_demo.py --url http://127.0.0.1:$(API_PORT) --clear

# ------------------------------------------------------------------ checks ---

test: test-api test-web ## Run every test suite

test-api: ## Run the Python test suite
	cd $(BACKEND) && $(PYTHON) -m pytest -q

test-web: ## Run the frontend triage-rule tests (node built-in runner, no deps)
	cd $(FRONTEND) && node --test src/*.test.mjs

lint: ## Byte-compile all Python sources (quick syntax check)
	cd $(BACKEND) && $(PYTHON) -m py_compile main.py conftest.py src/*.py api/*.py tests/*.py

# ------------------------------------------------------------------- clean ---

clean: ## Remove generated artifacts, data and Python caches
	cd $(BACKEND) && rm -rf $(ARTIFACTS) $(DATA) .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

clean-web: ## Remove frontend node_modules and build output
	rm -rf $(FRONTEND)/node_modules $(FRONTEND)/dist
