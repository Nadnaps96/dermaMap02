.PHONY: \
	api \
	web \
	clean-room \
	lint \
	test \
	web-check \
	web-test \
	web-build \
	verify \
	training-fixture \
	evaluation-config \
	release-validate \
	container-config \
	container-model-config \
	container-build \
	container-up \
	container-model-up \
	container-down

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
UVICORN ?= .venv/bin/uvicorn
NPM ?= npm
FIXTURE_OUTPUT ?= /tmp/dermamap-acnefusion-software-fixture
EVALUATION_CONFIG ?= configs/evaluation/frozen.json
RELEASE_DIR ?=

clean-room:
	$(PYTHON) tools/verify_clean_room.py

lint:
	$(RUFF) check .
	$(RUFF) format --check .

test:
	$(PYTEST) -q

web-check:
	$(NPM) --prefix apps/web run check

web-test:
	$(NPM) --prefix apps/web test

web-build:
	$(NPM) --prefix apps/web run build

verify: clean-room lint test web-check web-test web-build

api:
	$(UVICORN) dermamap_acnefusion.api:app --host 127.0.0.1 --port 8000 --reload

web:
	$(NPM) --prefix apps/web run dev -- --host 127.0.0.1

training-fixture:
	$(PYTHON) -m dermamap_acnefusion.training.cli fixture \
		--output "$(FIXTURE_OUTPUT)" \
		--protected-registry governance/protected_challenge_images.v1.json \
		--execute

evaluation-config:
	$(PYTHON) -m dermamap_acnefusion.evaluation.cli validate-config \
		--config "$(EVALUATION_CONFIG)"

release-validate:
	@test -n "$(RELEASE_DIR)" || \
		{ echo "RELEASE_DIR=/absolute/path/to/release-package is required" >&2; exit 2; }
	$(PYTHON) -m dermamap_acnefusion.releases.cli "$(RELEASE_DIR)"

container-config:
	docker compose config --quiet

container-model-config:
	@test -n "$(RELEASE_DIR)" || \
		{ echo "RELEASE_DIR=/absolute/path/to/release-package is required" >&2; exit 2; }
	DERMAMAP_RELEASE_HOST_PATH="$(RELEASE_DIR)" docker compose \
		-f compose.yaml \
		-f deploy/compose.model-release.example.yaml \
		config --quiet

container-build:
	docker compose build

container-up:
	docker compose up -d

container-model-up:
	@test -n "$(RELEASE_DIR)" || \
		{ echo "RELEASE_DIR=/absolute/path/to/release-package is required" >&2; exit 2; }
	DERMAMAP_RELEASE_HOST_PATH="$(RELEASE_DIR)" docker compose \
		-f compose.yaml \
		-f deploy/compose.model-release.example.yaml \
		up --build -d

container-down:
	docker compose down

research-pilot-prepare:
	$(PYTHON) -m dermamap_acnefusion.research_pilot.cli prepare --workspace $(WORKSPACE)

research-pilot-all:
	$(PYTHON) -m dermamap_acnefusion.research_pilot.cli all --workspace $(WORKSPACE) --max-images $(MAX_IMAGES) --epochs $(EPOCHS)

