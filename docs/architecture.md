# Architecture

The platform is a chain of stages whose outputs are checkpoints on the storage root and measurements in `results/`. The README shows the path of contract extraction, and `docs/platform.md` that of the 7B stages.

```mermaid
flowchart TB
  subgraph Machine["Machine: slurm cluster or single GPU host"]
    JOBS["jobs/*.sh"] --> ENVS["isolated Python environments"]
    ENVS --> CK[("checkpoints and data on the storage root")]
  end
  CFG["configs/*.yaml"] --> JOBS
  CK --> RES[("results/*.json")]
  RES --> REND["render_results.py"]
  REND --> DOC["README and docs tables"]
  RES --> CARD["render_model_card.py"]
  CARD --> HUB["Hub repositories"]
```

## Stages and files

| Stage | Input | Output |
|---|---|---|
| Contract data | CUAD, `eval/cuad_split.json` | SFT, GRPO, and probe files with a manifest under `data/contracts/` |
| Contract training | those files, the base or the SFT model | checkpoints, adapter, merged model, and per run `step_metrics.jsonl`, `probe_metrics.jsonl`, `step_profile.jsonl`, and `mlflow.db` |
| Contract scores | answers of the baselines, the checkpoints, and the large model | `results/contracts/<split>/<system>.json`, `results/contracts_validation.json`, `contracts_checkpoints.json` |
| GRPO rewards | the SFT model and its scored checkpoints, `configs/contracts/rewards.yaml` | checkpoints and `run_inputs.json` per run, `results/contracts/rewards/<run>.json` |
| Monitors | the checkpoints of the GRPO rewards and their answers, `configs/contracts/monitors.yaml` | selected answers and the scores of all monitors under `data/contracts/monitors/`, activations on the node of the job, `results/contracts_monitors.json`, `contracts_monitors_free.json`, `contracts_monitors_power.json` |
| Contract release | a checkpoint with its gate and hand-off results | a folder under `releases/`, `results/contracts_handoff.json`, `contracts_load.json`, `contracts_test.json` |
| Clause finder | a merged model, the CUAD questions, three validation contracts, the validation answers of the full model | the quantized model, a model card, and `bundle.json` with the threshold and the finished examples under `.cache/contracts-demo/`, `contracts_demo_quality.json`, `contracts_demo_time.json` |
| Data | pinned Hub datasets | `sft.jsonl`, `preferences.jsonl`, `distillation_prompts.jsonl`, `eval/judge_prompts.jsonl`, `results/data_manifest.json` |
| SFT, DPO, ORPO, SimPO | prepared data, base model | adapters and merged bf16 checkpoints |
| Evaluation | checkpoints | `results/e1/<checkpoint>.json`, `results/e1_summary.json` |
| Distillation | teacher, student, prompts | `results/vocab_check.json`, distilled student, ledger |
| SFT baseline | teacher completions, ledger | baseline student |
| Quantization | checkpoints | AWQ checkpoints or online FP8, Q4_K_M GGUF, `results/quantization.json` |
| Serving experiments | servers | `results/e4_serving.json`, `e6_speculative.json`, `e7_disaggregation.json`, `e8_agent_workloads.json` |
| Kubernetes | chart, GGUF | `results/e5_k8s_cpu.json`, `e5_k8s_gpu.json` |

## Why the Python environments are separate

The training stack, the distillation stack with TRL 1.x and Transformers 5, the evaluation harness, SGLang, vLLM, and the quantization tools pin incompatible versions of PyTorch, Transformers, and each other. One virtual environment per concern, built from exact files in `envs/`, removes the conflicts. The platform package itself is pure Python with light dependencies and is imported from the repository through `PYTHONPATH`, so every environment runs the same code.

## Results files

Every result is one JSON file with a schema version, a run id, the code version (the git SHA, or the `.sync_sha` value on a synced machine), the config path and its SHA-256, the Python version and package versions, the hardware record (GPU model, GPU count, provider label, hourly price), the metrics, and notes. `scripts/render_results.py` is the only writer of the result tables in the README and the docs.

## Serving processes

`llmplatform.serve.launch` starts a server in its own process group, waits for `/health`, runs a command with the server addresses substituted for `{base_url}`, `{openai_url}`, and `{metrics_url}`, and stops the server whether or not the command succeeds. The benchmark, agent, speculative, and disaggregation jobs all use it, directly or through `ManagedProcess`.
