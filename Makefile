# Convenience targets. On Windows use Git Bash (or run the commands directly).
PYTHON ?= $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python,$(if $(wildcard .venv/bin/python),.venv/bin/python,python))
PORT ?= 8000

.PHONY: install test run eval eval-chaos smoke docker-build docker-run

install:          ## install runtime + dev dependencies
	$(PYTHON) -m pip install -r requirements-dev.txt

test:             ## unit tests (no network, no API keys)
	$(PYTHON) -m pytest -q

run:              ## local server with eval hooks on (reads .env if present)
	EVAL_HOOKS_ENABLED=true $(PYTHON) -m uvicorn app.main:app --reload --port $(PORT) $(if $(wildcard .env),--env-file .env)

eval:             ## 300 gold conversations against the fake TMS
	$(PYTHON) -m eval.run_eval

eval-chaos:       ## same, with 500s, lost responses and 429s injected
	$(PYTHON) -m eval.run_eval --chaos

smoke:            ## live sandbox smoke test against a running server (make run first)
	$(PYTHON) scripts/smoke_live.py --server http://localhost:$(PORT)

docker-build:
	docker build -t dellivery-ndr-rescue .

docker-run:       ## reads secrets from .env
	docker run --rm -p $(PORT):8000 --env-file .env -e EVAL_HOOKS_ENABLED=true -v ndr-data:/var/data dellivery-ndr-rescue
