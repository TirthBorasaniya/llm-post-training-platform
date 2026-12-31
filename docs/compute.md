# Compute backends

All heavy stages run through `scripts/run_job.sh JOB [--gpus N] [--chain K] [--time HH:MM:SS] [--smoke] [-- job arguments]`. The script reads the compute config and hands the job to the configured backend. Job bodies are in `jobs/` and are the same for both backends.

## Configuration

`configs/compute.yaml` holds the defaults. Partitions, paths, and accounts of a machine go into `configs/compute.local.yaml`, which is laid over the defaults and ignored by git and by `make sync`. `configs/compute.local.example.yaml` is its template. `LLMPLATFORM_COMPUTE_CONFIG` names a complete file instead of both.

| Key | Meaning |
|---|---|
| `backend` | `slurm` or `local` |
| `provider_label` | Free-text description stored in every results file |
| `gpu_hourly_usd`, `price_source`, `price_date` | Price per GPU hour used for cost, with its source and date; a results file for a GPU run cannot be written while the price is unset |
| `gpu_prices.<type>` | The same per GPU type, for machines with several; the type is looked up in the detected GPU name |
| `gpu_model` | Optional override when `nvidia-smi` is not visible to the job |
| `gpu_driver` | NVIDIA driver of the GPU nodes, for the setup job; GPU jobs compare it with the real one |
| `work_root` | Storage for environments, caches, datasets, and checkpoints; variables such as `$USER` are expanded, and `PLATFORM_ROOT` overrides it |
| `slurm.partition`, `cpu_partition`, `smoke_partition` | Partitions for GPU, CPU-only, and short GPU jobs |
| `slurm.gpu_types`, `fallback_after_minutes` | GPU types in order of preference, and the wait after which the next one is taken |
| `slurm.max_gpus_per_job`, `time_limit`, `smoke_time_limit` | Per-job GPU ceiling and time limits |
| `slurm.cpus_per_gpu`, `mem_per_gpu_gb`, `account`, `qos`, `extra_args` | Further `sbatch` options |
| `slurm.max_chain` | Longest `--chain` accepted |
| `local.max_gpus`, `time_limit_hours`, `max_restarts` | Single-machine limits and restart policy |
| `local.use_docker`, `docker_image`, `docker_extra_args` | Run job bodies inside the container |
| `jobs.<name>.gpus`, `cpus`, `mem_gb`, `short` | Default GPU count of each job body, its CPU cores and memory where those per GPU do not fit, and whether it fits the short partition |

A job that asks for more GPUs than the backend allows fails before submission with a message naming the limit. Multi-GPU jobs need a partition or machine that provides them; the scaling experiment skips GPU counts above `max_gpus_per_job`.

## Slurm

`slurm/submit.sh` turns the configuration into `sbatch` options and submits `slurm/run_job.sbatch`, which runs the matching body in `jobs/`. It asks the scheduler with `sbatch --test-only` when the job would start on each GPU type and requests the first type that starts within `fallback_after_minutes`, or else the one that starts first. `--gpu-type TYPE` skips the question. Types that the pinned packages do not support are refused in the config. With `--chain K` it submits K jobs on one GPU type with `--dependency=afterany`. Finished runs write a completion marker, so later jobs in a chain exit at once, and unfinished runs resume from the newest complete checkpoint. `--dependency JOBID` starts the first job only after that job succeeded. `--dry-run` prints the commands without submitting.

A new clone on a login node needs the packages that read the config: `uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r envs/core.txt`. Set `gpu_driver` in `configs/compute.local.yaml` to the driver version of the GPU nodes. `setup_envs` runs on a node without a GPU, compares that version with the CUDA version of every requested environment, and installs nothing when one cannot run. Everything heavy runs as a job: `setup_envs`, `contracts_data` (downloads), and `env_info --gpus 1`, which tests the driver and every installed GPU environment in a few minutes. Environments, model files, and package caches stay under `work_root`.

## Local

`local/run.sh` runs the job body directly. It restarts after a time-limit stop or a failure, up to `local.max_restarts` times, and each restart resumes from the newest checkpoint. Run it under `tmux` or `nohup` for long jobs. With `local.use_docker: true` it delegates to `local/docker_run.sh`, which mounts the repository and the storage root into the image built from `docker/Dockerfile` and forwards `HF_TOKEN`, `GROQ_API_KEY`, and `HF_NAMESPACE` by name.

## Checking launches without a GPU

`make test-launch` runs every job script on a CPU through both backends and checks the resulting commands against the pinned packages. It downloads about 120 MB of engine source on first use, into `.cache/engine-sources` or the directory named by `ENGINE_SOURCE_DIR`. It does not load a model or start a server, so run a short job of each kind on a new machine before a long one.

`python scripts/ci_local.py [JOB ...]` runs CI jobs in a fresh clone of the current commit, with a new virtual environment and without the caches and variables of this checkout. It reads the commands from the workflow files. Use it for a failure that appears in CI but not in the working copy. `--include PATH` adds an uncommitted file or folder. The clones stay in `.tmp/ci-local`, about 1.5 GB for a job that installs PyTorch.

## Secrets and storage

Secrets for job bodies live in `~/.llmplatform.env` on the machine that runs them (mode 600, never synced), with `HF_TOKEN`, `GROQ_API_KEY`, `HF_NAMESPACE`, and optionally `PLATFORM_ROOT`, `LLAMA_CPP_DIR`, and `MLFLOW_TRACKING_URI`. `jobs/common.sh` sources it. A run writes its MLflow file next to its checkpoints. When a slow shared disk holds up the training, `MLFLOW_TRACKING_URI="sqlite:////tmp/mlflow-${SLURM_JOB_ID:-$$}.db"` puts it on the node, with a file of its own for every job (D-046). `.env` in the repository holds `REMOTE_HOST` and `REMOTE_DIR` for `make sync` and `make pull-results` and is excluded from every sync.

## Environments

`make setup-envs` runs `jobs/setup_envs.sh`, which creates one virtual environment per file in `envs/` under `$PLATFORM_ROOT/envs`. Running it again replaces packages whose pins changed and removes the ones that are gone. `train`, `grpo`, and `serve-vllm` hold CUDA 12 builds and run from NVIDIA driver 525 on. `core` and `demo` need no GPU. The others hold CUDA 13 builds and need driver 580. After an install, the job imports what the jobs of that environment import, lists every entry point that does not load with its cause, and fails. In the training environments it also records a run in a tracking store on the disk of the checkpoints and reads it back. If installing SGLang or vLLM fails against the machine's CUDA, `jobs/setup_envs.sh --apptainer-fallback` pulls the official container named in `envs/images.txt` and job bodies run inside it. Results record whether a virtual environment or a container ran.

`make compile-envs` resolves the pins again. `envs/cuda12-excludes.txt` names the packages that stay out of the CUDA 12 environments although vLLM asks for them. `envs/cuda-libraries.txt` records which CUDA versions the libraries inside each pinned wheel need, because a version number on PyPI does not say it. `make check-wheels` updates it by reading new wheels from the index, and a unit test rejects a pin that is missing there or has no libraries for CUDA 12.
