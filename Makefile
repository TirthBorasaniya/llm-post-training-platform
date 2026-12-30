# Project targets. Heavy jobs run through scripts/run_job.sh, which uses the backend in
# configs/compute.yaml (slurm or local). Variables are passed as VAR=value.
export UV_CACHE_DIR := $(CURDIR)/.cache/uv
export UV_PYTHON_INSTALL_DIR := $(CURDIR)/.cache/uv-python
export HF_HOME := $(CURDIR)/.cache/hf

RUN := scripts/run_job.sh
GPUS ?= 1
CHAIN ?= 1
STAGE ?= sft
SCALING_GPUS ?= 1 2 4 8
CHECKPOINT ?=
CANDIDATE ?=
REFERENCE ?=
REPO ?= teacher
KIND ?= cpu
RUN_NAME ?=
SEED ?=
SPLIT ?=
RELEASE ?=
LIMIT ?=
BUNDLE ?= .cache/contracts-demo

.PHONY: setup lint test check test-launch test-slow test-integration clean \
	sync pull-results setup-envs env-info compile-envs check-wheels \
	data judge-prompts train scaling merge set-teacher eval generate eval-variant judge judge-local e1-summary \
	distill teacher-gen sft-baseline e3 quantize gguf cards publish \
	serve-bench benchmark agent-traces agent-bench speculative disagg \
	chart-check up down logs loadtest k8s-up k8s-load k8s-report k8s-down \
	contracts-data contracts-baselines contracts-check contracts-train contracts-predict \
	contracts-checkpoints contracts-forms contracts-gate contracts-handoff contracts-abstain \
	contracts-package contracts-load \
	contracts-test contracts-test-score contracts-large contracts-summary contracts-release-summary \
	contracts-fetch contracts-throughput contracts-sizes \
	contracts-demo-build contracts-demo-score contracts-demo-time contracts-demo \
	contracts-demo-requirements \
	demo smoke results results-check

# ============= Development =============

setup:
	uv sync --python 3.11 --frozen --extra ml

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

test:
	uv run pytest

# runs every job script on a CPU; fetches the engine sources it compares against on first use
test-launch:
	uv run python scripts/fetch_engine_sources.py
	uv run pytest tests/launch

test-slow:
	uv run pytest -m slow tests/e2e

test-integration:
	uv run pytest -m "integration or slow" tests

check: lint test

smoke:
	uv run python scripts/smoke.py

results:
	uv run python scripts/render_results.py

results-check:
	uv run python scripts/render_results.py --check

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist .tmp/smoke

# ============= Machines and environments =============

sync:
	scripts/sync.sh

pull-results:
	scripts/pull_results.sh

setup-envs:
	$(RUN) setup_envs

env-info:
	$(RUN) env_info

compile-envs:
	scripts/compile_envs.sh
	$(MAKE) check-wheels

# looks inside new pins for the CUDA version they were built for; reads about 1 GB for all of them
check-wheels:
	uv run python -m llmplatform.common.wheel_libraries

# ============= Data =============

data:
	$(RUN) data

judge-prompts:
	uv run python scripts/prepare_data.py --judge-only

# ============= Alignment =============

# make train STAGE=sft|dpo|orpo|simpo [GPUS=N CHAIN=K]
train:
	$(RUN) train --gpus $(GPUS) --chain $(CHAIN) -- --stage $(STAGE)

# one point of the scaling experiment per GPU count; counts above the backend limit are skipped
scaling:
	@for n in $(SCALING_GPUS); do \
		echo "scaling with $$n GPUs"; \
		$(RUN) scaling --gpus $$n || echo "skipped $$n GPUs"; \
	done

merge:
	$(RUN) merge -- --stage $(STAGE)

# make set-teacher STAGE=dpo points the teacher at that stage's merged checkpoint
set-teacher:
	scripts/set_teacher.sh $(STAGE)

# ============= Evaluation =============

# make eval CHECKPOINT=name ; make generate CHECKPOINT=name ; make judge CANDIDATE=name
eval:
	$(RUN) eval --gpus $(GPUS) -- --checkpoint $(CHECKPOINT)

generate:
	$(RUN) generate --gpus $(GPUS) -- --checkpoint $(CHECKPOINT)

eval-variant:
	$(RUN) eval_variant --gpus $(GPUS) -- --checkpoint $(CHECKPOINT)

# judge runs where the responses are stored; judge-local runs in the development environment
judge:
	$(RUN) judge -- --candidate $(CANDIDATE) $(if $(REFERENCE),--reference $(REFERENCE))

judge-local:
	uv run python scripts/eval.py judge --candidate $(CANDIDATE) $(if $(REFERENCE),--reference $(REFERENCE))

e1-summary:
	uv run python scripts/eval.py summary

# ============= Distillation =============

distill:
	$(RUN) distill --gpus $(GPUS) --chain $(CHAIN)

teacher-gen:
	$(RUN) teacher_gen --gpus $(GPUS)

sft-baseline:
	$(RUN) sft_baseline --gpus $(GPUS) --chain $(CHAIN)

e3:
	$(RUN) e3

# ============= Quantization and publishing =============

quantize:
	$(RUN) quantize --gpus $(GPUS)

gguf:
	$(RUN) gguf

cards:
	uv run python scripts/render_model_card.py --repo $(REPO)

publish:
	$(RUN) publish -- --repo $(REPO)

# ============= Serving experiments =============

serve-bench:
	$(RUN) serve_bench --gpus 1

benchmark: serve-bench

agent-traces:
	uv run python scripts/bench.py agent-traces

agent-bench:
	$(RUN) agent_bench --gpus 1

speculative:
	$(RUN) speculative --gpus 1

disagg:
	$(RUN) disagg --gpus 2

# ============= Contract clause extraction =============

contracts-data:
	$(RUN) contracts_data

# scores "always none" and a word ranker on the validation contracts; no GPU
contracts-baselines:
	uv run python scripts/contracts.py baselines
	uv run python scripts/contracts.py summary

contracts-check:
	$(RUN) contracts_check --gpus 1

# make contracts-train STAGE=contracts_sft [RUN_NAME=contracts_sft_s43 SEED=43 CHAIN=K]
contracts-train:
	$(RUN) contracts_train --gpus $(GPUS) --chain $(CHAIN) -- --stage $(STAGE) \
		$(if $(RUN_NAME),--run $(RUN_NAME)) $(if $(SEED),--set seed=$(SEED))

# make contracts-predict RUN_NAME=contracts_sft, or RUN_NAME=base_1_5b SPLIT=test RELEASE=v1
contracts-predict:
	$(RUN) contracts_predict --gpus 1 -- --run $(RUN_NAME) \
		$(if $(SPLIT),--split $(SPLIT)) $(if $(RELEASE),--release $(RELEASE))

# downloads base models at their pinned revision; make contracts-fetch MODELS="minicpm5_2b"
contracts-fetch:
	$(RUN) fetch_models --gpus 0 -- $(MODELS)

# speed and cost of a model without a server; make contracts-throughput RUN_NAME=contracts_sft
contracts-throughput:
	$(RUN) contracts_throughput --gpus 1 $(if $(GPU_TYPE),--gpu-type $(GPU_TYPE)) \
		-- --run $(RUN_NAME)

# compares the base models of configs/contracts/sizes.yaml from their saved answers
contracts-sizes:
	$(RUN) contracts_sizes --gpus 0

# scores every checkpoint of a run; make contracts-checkpoints RUN_NAME=contracts_sft
contracts-checkpoints:
	$(RUN) contracts_checkpoints --gpus 1 -- --run $(RUN_NAME)

# merged models against the same weights as adapters, from saved answers, no GPU
# make contracts-forms RUNS="contracts_sft contracts_grpo"
contracts-forms:
	uv run python scripts/contracts_release.py forms --runs $(RUNS)

# hosted large model, no GPU, needs CEREBRAS_API_KEY in .env; make contracts-large LIMIT=3 shows the price first
contracts-large:
	uv run python scripts/contracts.py large --env-file .env $(if $(LIMIT),--limit $(LIMIT)) \
		$(if $(SPLIT),--split $(SPLIT)) $(if $(RELEASE),--release $(RELEASE))

contracts-summary:
	uv run python scripts/contracts.py summary $(if $(SPLIT),--split $(SPLIT))

# fails when the candidate may not replace the released version; both need saved validation answers
contracts-gate:
	uv run python scripts/contracts_release.py gate --candidate $(CANDIDATE) --released $(RELEASED)

# confidence and hand-off threshold from saved validation answers, no GPU; make contracts-handoff
# SYSTEM=<run>/checkpoint-<step>, with NO_LARGE=1 while the large model has not answered
contracts-handoff:
	uv run python scripts/contracts_release.py handoff --name $(SYSTEM) $(if $(NO_LARGE),--no-large)

# scores with "none" for unsure answers, on average over runs that differ by the seed, no GPU
# make contracts-abstain RUNS="contracts_sft contracts_sft_s43" COMPARE=contracts_grpo
contracts-abstain:
	uv run python scripts/contracts_release.py abstain --runs $(RUNS) \
		$(if $(COMPARE),--compare $(COMPARE))

# release folder of a checkpoint that passed the gate; make contracts-package RELEASE=v1
# SYSTEM=<run>/checkpoint-<step>
contracts-package:
	uv run python scripts/contracts_release.py package --name $(RELEASE) --system $(SYSTEM)

# load test with a switch and a rollback; make contracts-load RELEASE=v1 NEXT=v2
contracts-load:
	$(RUN) contracts_load --gpus 1 -- --release $(RELEASE) --next $(NEXT)

# test questions for the release in use, on a GPU; make contracts-test RELEASE=v1
contracts-test:
	$(RUN) contracts_test --gpus 1 -- --release $(RELEASE)

# scores those answers with the hand-off, once per release, no GPU
contracts-test-score:
	uv run python scripts/contracts_release.py test --release $(RELEASE)

# tables of the release steps; needs the results of at least one of them
contracts-release-summary:
	uv run python scripts/contracts_release.py summary

# ============= Kubernetes =============

chart-check:
	scripts/validate_chart.sh

up: k8s-up

down: k8s-down

logs:
	KUBECONFIG=$(CURDIR)/.kube/config kubectl logs -l app.kubernetes.io/name=llm-serve --tail=200 --all-containers

loadtest: k8s-load

k8s-up:
	scripts/k8s_up.sh

k8s-load:
	scripts/k8s_load.sh

k8s-report:
	uv run python scripts/k8s_report.py --kind $(KIND)

k8s-down:
	scripts/k8s_down.sh

# ============= Demo =============

demo:
	scripts/demo.sh

# files of the clause finder from a merged model, on a CPU; make contracts-demo-build
# RUN_NAME=contracts_sft [CHECKPOINT=<folder>]
contracts-demo-build:
	uv run --extra ml --extra demo python scripts/contracts_demo.py build --name $(RUN_NAME) \
		$(if $(CHECKPOINT),--checkpoint $(CHECKPOINT))

# the same in a CPU job, which also scores the 4-bit model on the validation contracts
# make contracts-demo-score RUN_NAME=contracts_sft
contracts-demo-score:
	$(RUN) contracts_demo --gpus 0 -- --run $(RUN_NAME)

# time of a search on two cores, for the page and the README
# make contracts-demo-time RUN_NAME=contracts_sft
contracts-demo-time:
	$(RUN) contracts_demo_time --gpus 0 -- --run $(RUN_NAME)

# the clause finder on this machine; make contracts-demo [BUNDLE=<folder or URL>]
contracts-demo:
	CONTRACTS_DEMO_BUNDLE=$(BUNDLE) uv run --extra demo streamlit run demo/clause_finder.py

# after a change of the demo packages in uv.lock
contracts-demo-requirements:
	uv export --frozen --extra demo --no-dev --no-emit-project --no-hashes --no-annotate \
		--emit-index-url -o demo/requirements.txt
