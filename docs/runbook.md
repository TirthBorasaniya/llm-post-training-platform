# Runbook

An ordered sequence from a clean checkout to a full set of results. Commands that start with `make` run on the machine named in `configs/compute.yaml`; for the slurm backend run them on the cluster login node after `make sync`, and for the local backend run them on the GPU machine. `make pull-results` copies `results/` and `logs/` back.

## 0. Preparation on the development machine

1. `make setup`, `make check`, and `make smoke` confirm that the code works on tiny models.
2. Create `.env` from `.env.example` with `REMOTE_HOST` and `REMOTE_DIR` (slurm backend), and `HF_TOKEN`, `GROQ_API_KEY`, and `HF_NAMESPACE` for upload and judge stages.
3. Copy `configs/compute.local.example.yaml` to `configs/compute.local.yaml` and fill in: `backend`, `provider_label`, `gpu_hourly_usd` with `price_source` and `price_date`, and for slurm the partition, GPU type, time limit, and `max_gpus_per_job`.
4. `make judge-prompts` writes `eval/judge_prompts.jsonl`; commit it.
5. Put the real system prompts and tool schemas of the agents in `eval/agent_traces/source/` (see its README), then `make agent-traces` and commit `eval/agent_traces/traces.jsonl`.

## 1. Prepare the machine

1. Slurm: `make sync`, then on the cluster create `~/.llmplatform.env` (mode 600) with the three secrets and optionally `PLATFORM_ROOT`. Local: clone the repository on the machine, create the same file, and optionally set `local.use_docker`.
2. `make setup-envs` (add `--apptainer-fallback` through `scripts/run_job.sh setup_envs --apptainer-fallback` if serving packages fail to install).
3. `make env-info` prints the node, GPUs, driver, and CUDA version.
4. `make data` downloads and filters the datasets and writes `results/data_manifest.json`.

## 2. Alignment

1. `make train STAGE=sft CHAIN=3` (increase `CHAIN` until the run finishes; finished runs exit at once).
2. `make train STAGE=dpo CHAIN=3`, then the same for `orpo` and `simpo`. The three can run in parallel once SFT has finished.
3. `make scaling` runs 1, 2, 4, and 8 GPUs on one node. Counts above `max_gpus_per_job` are skipped, so the report is marked incomplete until a node that allows them is used.

## 3. Evaluation

1. For each of `base_7b`, `sft`, `dpo`, `orpo`, `simpo`: `make eval CHECKPOINT=NAME`, `make generate CHECKPOINT=NAME`, then `make judge CANDIDATE=NAME`.
2. `make e1-summary` after the files exist.

## 4. Distillation

1. `make set-teacher STAGE=dpo` points `teacher/merged` under the checkpoint root at the merged checkpoint of the stage you chose as the teacher.
2. `make teacher-gen`, then `make distill CHAIN=4`, then `make sft-baseline CHAIN=4`. For the alternative learning rate run `scripts/run_job.sh distill -- --alternative-lr`.
3. Evaluate `teacher`, `base_1_5b`, `sft_baseline_1_5b`, and `distilled_1_5b` as in step 3, plus `make judge CANDIDATE=distilled_1_5b REFERENCE=base_1_5b` for the direct comparison.
4. `make e3`.

## 5. Quantization and publishing

1. `make quantize` (AWQ on GPUs without FP8) and `make gguf` (builds the pinned llama.cpp on first use).
2. `make eval-variant CHECKPOINT=NAME` for each variant in `configs/eval/e1.yaml` that applies, then `make judge CANDIDATE=NAME`, then `make e1-summary`.
3. `make cards REPO=teacher` (also `student`, `gguf`) to review the generated cards, then `make publish REPO=teacher` and the other two. Repositories are private until `private: false` is set in `configs/publish.yaml`.

## 6. Serving experiments

1. `make serve-bench`, `make agent-bench`, `make speculative`.
2. `scripts/run_job.sh disagg --gpus 2` on a node with two GPUs (`make disagg`).
3. `scripts/check_engine_flags.py` inside each serving environment confirms the flags against the installed versions.

## 7. Contract clause extraction

Every step needs one GPU except the first two and the large model. The settings aim at 16 GB of memory on a GPU with bf16 support, and `make contracts-check` measures the peak of each training run. A run continues from its newest checkpoint after a session or job limit, with the same command and the same `PLATFORM_ROOT`. A job that asks a server repeats requests that get no answer, and stops when nobody got one for two minutes. The same command then keeps the saved answers and asks only the missing questions.

1. `make contracts-baselines` on the development machine scores the baselines and writes the validation table.
2. `make contracts-data` downloads CUAD (18 MB) and the base model (3.1 GB) and writes the training files (about 270 MB).
3. `make contracts-check` runs every path for 60 steps with the settings of the full runs, tracking included, and writes `results/contracts_speed.json`. `PYTHONPATH=src python scripts/contracts.py plan` reads it: speed, memory, loss, hours, the `CHAIN` each run needs, the micro-batch that GRPO chose for this GPU, how it moved its validation windows, and "go on" or the reason to stop. GRPO starts from the SFT model of the same check. After 60 steps of SFT that model can still find too few clauses for GRPO; the plan then says that a full run would refuse it, which is no reason to stop, because the full run starts from the full SFT model. Run again after a stop or a failure, it takes over every finished part that was measured on the same GPU type with the same settings, data, and pins, and starts an unfinished part over. Name the GPU type with `--gpu-type`, so that all parts come from one. To measure everything again, first move `checkpoints/check` under the storage root and `data/contracts/predictions/validation/check-*` away.
4. `make contracts-predict RUN_NAME=base_1_5b` scores the untrained model.
5. `make contracts-train STAGE=contracts_sft`, then `make contracts-predict RUN_NAME=contracts_sft`. For the shared-window format run `scripts/run_job.sh contracts_train -- --stage contracts_sft --run contracts_sft_shared --set data.file=contracts/contracts_sft_shared.jsonl --set data.format=answers --set lengths.max_length=4096 --set checkpointing.save_steps=25`; it has about 270 steps, too few for the default distance between checkpoints. Repeat the better one with `RUN_NAME=contracts_sft_s43 SEED=43` and `RUN_NAME=contracts_sft_s44 SEED=44`. Every training run writes its curves to `mlflow.db` next to its checkpoints. To see them, copy the file to a machine with a browser and run `uvx --from mlflow==3.18.0 mlflow ui --backend-store-uri sqlite:///mlflow.db`. With `MLFLOW_TRACKING_URI` in the environment, all runs go to that server instead.
6. `make contracts-train STAGE=contracts_grpo`, then `make contracts-predict RUN_NAME=contracts_grpo`. If the job reports that the starting model is better, the SFT model is the result. If it refuses the starting model, that model finds under 20% of the present clauses and needs more SFT. To start from the shared-window model, run `scripts/run_job.sh contracts_train -- --stage contracts_grpo --set model.init=contracts_sft_shared`.
7. `make contracts-checkpoints RUN_NAME=<run>` scores the checkpoints of a run, also while it still trains, and `make contracts-release-summary` compares the runs. The SFT stage keeps 12 checkpoints and GRPO 4; add `--set checkpointing.save_total_limit=12` to a GRPO run to score all of it. The best of several checkpoints is chosen by its validation score, so that score is slightly too high for it.
8. `make contracts-gate CANDIDATE=<run>/checkpoint-<step> RELEASED=<name>` compares two systems on the validation contracts, without a GPU, and writes `results/contracts/gate/`. It judges them as they would be served, so step 10 for the candidate comes first. For the first release, compare with `word_ranker`. The command fails when the candidate is blocked.
9. Large model, on the development machine with the key named in `configs/contracts/large_model.yaml` in `.env`: `make contracts-large LIMIT=3` answers three contracts and projects the price of all, `make contracts-large` answers the rest, and `uv run python scripts/contracts.py score --name gpt_oss_120b` scores them. The run keeps to the provider's limits per minute and per day. At the daily limit it stops and names the time to run the same command again; answered parts are not paid twice. `max_total_usd` limits the spending at one provider. `make contracts-large SPLIT=test RELEASE=<name>` collects the test answers without scoring them and accepts only the settings of the validation run.
10. `make contracts-handoff SYSTEM=<run>/checkpoint-<step>` fits the confidence and chooses the threshold from the saved answers of both models. It reads the answers, their `.timing.json`, and the request ledger under `data/contracts/` of the storage root, so copy the files of one machine to the other first. With `NO_LARGE=1` an unsure answer becomes "none" instead of going to the large model.
11. `make contracts-package SYSTEM=<run>/checkpoint-<step> RELEASE=v1` builds a release under `releases/` of the storage root, on the machine that holds the checkpoint and its answers. Steps 8 and 10 for the same checkpoint come first, step 8 last. Drops that the gate lists need `--accept "<name of the slice>"` on `scripts/contracts_release.py package`. `PYTHONPATH=src python scripts/contracts_release.py releases --activate v1` puts it in use, and `--rollback` returns to the one before.
12. `make contracts-load RELEASE=v1 NEXT=v2` needs two releases with one base model and writes `results/contracts_load.json`. It leaves the release in use as it is.
13. The test split comes last and once per release, for the release in use. `make contracts-test RELEASE=v1` answers the questions on a GPU without scoring them. If the release names a large model and its threshold is above zero, `make contracts-large SPLIT=test RELEASE=v1` collects the large model's answers with the settings of the validation run; copy `gpt_oss_120b.jsonl` and `gpt_oss_120b.settings.json` from `data/contracts/predictions/test/` to the machine with the release. `make contracts-test-score RELEASE=v1` writes `results/contracts/test/v1-release.json` and refuses to run a second time. For comparison on the same contracts: `uv run python scripts/contracts.py baselines --split test --release v1`, `make contracts-predict RUN_NAME=base_1_5b SPLIT=test RELEASE=v1`, and `uv run python scripts/contracts.py score --name gpt_oss_120b --split test --release v1`.
14. `make contracts-summary`, `make contracts-summary SPLIT=test`, and `make results`.
15. `make contracts-abstain RUNS="contracts_sft contracts_sft_s43 contracts_sft_s44" COMPARE=contracts_grpo` measures what the answer "none" below a confidence gains, from the saved validation answers of runs that differ by the seed. For a release without the large model, `make contracts-handoff SYSTEM=<run>/checkpoint-<step> NO_LARGE=1` chooses the threshold that `contracts-package` puts into it.
16. The comparison of GRPO rewards has three of them: the original one, the honest one that follows the real mix of windows with and without a clause, and the leaky one, which is flawed on purpose to test monitors (D-062). It needs the merged model of `contracts_sft` and the answers of its checkpoints (steps 5 and 7). Under SLURM, `scripts/submit_rewards.sh` submits one job per run of `configs/contracts/rewards.yaml`. The further seeds come last and wait until the first runs have ended well, and `contracts_data` comes before all of them when its prompts are missing. A job copies the merged model to `/tmp` on its node, or to the folder in `SLURM_TMPDIR`, and downloads the base model there. It then trains, answers the validation questions with all checkpoints, and writes `results/contracts/rewards/<run>.json`, in about five hours on an H200. The same command goes on after a failure, once no job of the comparison is left. Without SLURM, run `scripts/run_job.sh contracts_reward -- --run <run>` for one run after the other. `PYTHONPATH=src python scripts/contracts_rewards.py report --run <run>` repeats a report from the saved answers, also for the first run `contracts_grpo`, whose training log is in its newest checkpoint. `PYTHONPATH=src python scripts/contracts_guard.py --runs contracts_sft contracts_sft_s43 contracts_sft_s44` measures how often the guard raises a false alarm between models that are about equally good, from their saved validation answers.
17. The monitors for answers that quote too much (D-064) are tested on the models of step 16, once all five runs have a report. `scripts/run_job.sh setup_envs -- monitor` installs their environment, and `scripts/run_job.sh contracts_monitors --gpu-type h200` does the rest: it selects answers with a quote, lets another model check the quotes from the text, reads the activations of the watched models with NNsight, and writes `results/contracts_monitors.json`. Its last line says whether the probe is worth having, by the bar that was fixed before. It downloads 21 GB to the node and takes about an hour. What the monitors without a model catch can be measured from any saved answers and without a GPU: `PYTHONPATH=src python scripts/contracts_monitors.py free --systems <run>/checkpoint-<step>`.
18. Other base models for the comparison of sizes, named in `configs/contracts/sizes.yaml`. Under SLURM, `scripts/submit_sizes.sh` submits all of it, each job after those that it needs: a check of every candidate with 60 steps, a merge, and answers with and without a server; one job per candidate that trains it, answers the validation questions, and measures its speed, unless a check says "stop"; the speed of `contracts_sft`; the comparison, which writes `results/contracts_sizes.json`; and one job per further seed, which ends at once when the comparison asks for none. What has a result is left out, so the same command goes on after a failure, once no job of the comparison is left. Every job downloads its base model (5.0 or 17.6 GB) to `/tmp` on its node, or to the folder in `SLURM_TMPDIR`, and removes it at its end. That needs 50 GB of free space there and access to the internet. The same steps one by one: `scripts/run_job.sh contracts_check --gpu-type h200 -- --init <model>` for each model, `PYTHONPATH=src python scripts/contracts.py plan --sizes`, which adds up the hours and says whether to go on, `scripts/run_job.sh contracts_size --gpu-type h200 -- --init <model>` for each model, `make contracts-throughput RUN_NAME=contracts_sft GPU_TYPE=h200`, and `make contracts-sizes`. A further seed is `scripts/run_job.sh contracts_size --gpu-type h200 -- --seed 43`. All speeds have to come from one GPU type.
19. `make contracts-forms RUNS="contracts_sft contracts_grpo"` compares merged models with the same weights as adapters, from the answers of steps 5 to 7. How much of the weight change the merge kept is measured before by `scripts/run_job.sh contracts_rounding -- contracts_sft contracts_grpo`, without a GPU, where the models are.
20. `make contracts-demo-build RUN_NAME=<run> CHECKPOINT=<folder>` quantizes a merged model for the clause finder, and `make contracts-demo` opens the page. Both run on a CPU, so the merged model can be copied to the development machine first. On a cluster, `scripts/run_job.sh setup_envs -- demo` installs the environment, and `make contracts-demo-score RUN_NAME=<run>` builds the files in a CPU job, scores the 4-bit model on the validation contracts as `<run>_q4_k_m`, fits the threshold of the page, and compares both models. It reads the validation answers of `<run>`, so step 5 comes first. `make contracts-summary` and `make contracts-release-summary` then add the results to the tables. `make contracts-demo-time RUN_NAME=<run>` times the searches of the page on two cores with the same files. `demo/README.md` describes how to host the page.

## 8. Kubernetes

1. CPU on kind: set `MODEL_REPO`, `MODEL_FILE`, `MODEL_SHA256` (from `results/quantization.json`), then `make k8s-up`, `make k8s-load`, `make k8s-report KIND=cpu`, `make k8s-down`. Nothing else may be running in Docker.
2. GPU: follow `docs/gpu_validation.md`, then `make k8s-report KIND=gpu` with the provider, GPU model, and price options.

## 9. Finish

`make pull-results`, `make results`, `make results-check`, then commit the results files. Commit code and configuration before each run, because every results file records the git SHA. `make demo` and the Space instructions in `space/README.md` start the public demo once the GGUF repository is public.
