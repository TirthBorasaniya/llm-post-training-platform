# Alignment, distillation, and serving stages

These stages take an open 7B model through alignment, distillation, quantization, and serving. The clause extraction work in the [README](../README.md) uses their trainer, checkpoints, serving code, and results files. CI trains them on tiny models and runs every job script with stand-ins for GPU programs. They have not been run at full size, so the tables on this page are empty. `make results` fills a table once its results file exists.

```mermaid
flowchart LR
  D[Data] --> SFT[QLoRA SFT] --> PO[DPO / ORPO / SimPO]
  PO --> MG[Merged bf16 teacher]
  MG --> EV[lm-eval + judge win rate]
  MG --> DS[On-policy distillation] --> ST[1.5B student]
  MG --> GEN[Teacher completions] --> SB[SFT baseline student]
  ST & SB --> EV
  MG & ST --> QZ[FP8 or AWQ, GGUF Q4_K_M]
  QZ --> HUB[Hub repositories and model cards]
  QZ --> SV[SGLang, vLLM, Hugging Face baselines] --> BM[Serving benchmarks and cost]
  ST -->|draft| SD[Speculative decoding of the 7B]
  MG --> PD[Prefill and decode disaggregation]
  QZ --> K8[Helm chart: kind CPU and single GPU node]
  ST --> DEMO[Gradio Space]
  EV & BM & SD & PD & K8 --> RES[(results/*.json)]
```

`docs/runbook.md` gives the order of the commands.

## Data

`configs/data.yaml` pins every dataset to a commit hash. `make data` builds the SFT set, the preference set, and the distillation prompts, filters by token length, and removes any row that duplicates or nearly duplicates a judge prompt or a benchmark question, using exact matching and MinHash. `make judge-prompts` draws the 300 judge prompts with a fixed seed. Provenance and filters are documented in `docs/DATA.md`.

## Alignment

SFT, DPO, ORPO, and SimPO share one trainer module and differ only in the objective. The base model is loaded in 4-bit NF4 with double quantization and bf16 compute, with LoRA adapters on all linear layers, and DeepSpeed ZeRO-2 shards optimizer state and gradients across data-parallel ranks (`configs/accelerate/zero2.yaml`). The preference objectives start from the merged SFT checkpoint and use identical optimizer, length, and seed settings. Adapters are merged into bf16 checkpoints that serving engines load directly.

`make scaling` runs 60 DPO optimizer steps at 1, 2, 4, and 8 GPUs of one node with identical per-device batch size and discards the first 10. Efficiency is `throughput_N / (N * throughput_1)`.

<!-- results:e2:start -->
<!-- results:e2:end -->

## Evaluation and judge

`scripts/eval.py benchmarks` runs IFEval, GSM8K (5-shot), MMLU (5-shot), ARC Challenge (25-shot), HellaSwag (10-shot), and TruthfulQA MC2 (0-shot) with lm-evaluation-harness and the chat template. `scripts/eval.py generate` writes greedy responses of at most 1,024 new tokens to the judge prompts. `scripts/eval.py judge` compares candidate and reference with `openai/gpt-oss-120b` on Groq at temperature 0. Each pair is judged twice with positions swapped: a win needs both orders to prefer the candidate, a loss needs both to prefer the reference, and anything else is a tie. The win rate is `(wins + 0.5 * ties) / n` with a 2,000-resample bootstrap interval, reported next to the mean response length. Judgments are cached on disk by the SHA-256 of the judge model, template version, prompt, and both responses.

Run `make eval CHECKPOINT=<name>`, `make generate CHECKPOINT=<name>`, and `make judge CANDIDATE=<name>` for each checkpoint in `configs/eval/e1.yaml`, `make eval-variant CHECKPOINT=<name>` for quantized variants, then `make e1-summary`.

<!-- results:e1:start -->
<!-- results:e1:end -->

## Distillation

`scripts/check_vocab.py` verifies that the teacher and student tokenizers are identical and shorter than both padded embedding sizes. When the padded sizes differ, the teacher's embeddings are resized to the student's and its logits on real tokens are compared before and after. `scripts/distill.py opd` then runs TRL's `DistillationTrainer` with reverse KL on-policy distillation, float32 student weights with bf16 autocast, time-based checkpoints, and a guard on `completions/clipped_ratio`. A GPU-hour ledger accumulates across chained jobs. The baseline generates teacher completions through SGLang and trains the student with SFT until it has spent the same GPU-hours.

`make teacher-gen`, `make distill`, `make sft-baseline`, then `make e3`. Retention is the distilled student's win rate divided by the teacher's.

<!-- results:e3:start -->
<!-- results:e3:end -->

## Quantization and publishing

GPUs with FP8 (Ada and Hopper) use the server's online FP8; older GPUs use AWQ 4-bit weights from llm-compressor. The teacher, the distilled student, and the base student are converted to Q4_K_M GGUF with llama.cpp and checked with five prompts. Quantized variants are evaluated on IFEval and the judge prompts. Model cards are rendered from results files and refuse to render unless the base license is Apache 2.0. Uploads create private repositories first.

## Serving and benchmarks

`src/llmplatform/serve` builds SGLang, vLLM, and llama.cpp commands and runs servers as managed processes. `scripts/bench.py grid` drives `sglang.benchmark.serving` and `vllm bench serve` over input and output lengths of 512/256 and 2,048/512, concurrency 1, 4, 16, and 64, 500 prompts per cell, and three seeded repetitions, and reports medians. The Hugging Face baseline uses static batching at batch sizes 1, 8, and 32. The cost model picks the highest concurrency whose p95 time to first token is at most 500 ms and p95 inter-token latency is at most 50 ms, and computes `gpu_hour_usd / 3600 / output_tokens_per_second * 1e6`.

`make serve-bench` runs the grid for the teacher and the student in bf16 and quantized form.

<!-- results:e4:start -->
<!-- results:e4:end -->

## Agent workloads and prefix caching

`src/llmplatform/bench/agent_traces.py` builds multi-turn conversations from the real system prompts and tool schemas placed in `eval/agent_traces/source/`. Every turn repeats the previous turn's messages and extends them, so the shared prefix grows. The replay flushes the prefix cache between runs and derives the hit rate from engine counters.

`make agent-traces` once, then `make agent-bench` for SGLang and vLLM with prefix caching on and off at concurrency 4, 16, and 64.

<!-- results:e8:start -->
<!-- results:e8:end -->

## Speculative decoding

`scripts/export_draft.py` pads each draft's embeddings with zero rows to the target's padded size and verifies that real-token logits are unchanged and that the argmax never lands in a padded row. SGLang runs the teacher with a draft at 3, 5, and 8 verified tokens. Outputs for 50 prompts are compared with non-speculative decoding at temperature 0. The comparison is stored in the results file, and a mismatch makes the job exit with an error.

`make speculative` measures the base student and the distilled student as drafts for the teacher at concurrency 1, 4, and 16.

<!-- results:e6:start -->
<!-- results:e6:end -->

## Prefill and decode disaggregation

Two GPUs on one node run a prefill server, a decode server, and the SGLang router in prefill-decode mode, with NIXL as the transfer engine. The baseline is two colocated replicas behind the same router. Mixed traffic of long prompts and chat requests arrives at fixed rates. `make disagg` runs both setups on the same two GPUs.

<!-- results:e7:start -->
<!-- results:e7:end -->

## Kubernetes

`charts/llm-serve` deploys a llama.cpp GGUF on CPU or SGLang on one GPU with startup, readiness, and liveness probes, a checksum-verified model download, a disruption budget, a ServiceMonitor, and a KEDA trigger on queue depth (threshold 2, one to three replicas, 120 s cooldown).

`make up` builds a kind cluster with pinned monitoring and KEDA charts. It needs Docker, kind, helm, and kubectl, and a published GGUF: set `MODEL_REPO`, `MODEL_FILE`, and `MODEL_SHA256` (the digest recorded in `results/quantization.json`). The stack runs alone on the machine, and the script stops if another kind cluster or container stack is running.

On a CPU: `make k8s-up`, `make k8s-load`, `make k8s-report KIND=cpu`, `make k8s-down`. The run ramps one to eight concurrent chat users over ten minutes against the llama.cpp backend on kind.

<!-- results:e5_cpu:start -->
<!-- results:e5_cpu:end -->

On a GPU node, `docs/gpu_validation.md` lists the commands. The results file is written with `make k8s-report KIND=gpu` and labeled with the GPU and the provider.

<!-- results:e5_gpu:start -->
<!-- results:e5_gpu:end -->

## Demo

`space/` is a Gradio app that serves the distilled and base students side by side through `llama-cpp-python` on the Space's CPU, with a per-session rate limit and a cap on new tokens. Creating a Gradio Space needs a paid plan, and it sleeps when idle. `make demo` runs it locally. It needs `GGUF_REPO`, the published GGUF repository, and builds its own environment from `space/requirements.txt`.

## Limitations

- The judge is a language model. Its preferences estimate quality on 300 prompts, with a bootstrap interval that reflects prompt sampling only, and win rates depend on the judge model and prompt template.
- Quantized variants are evaluated on IFEval and the judge prompts only, not on the full benchmark suite.
- The throughput grid uses random-token prompts, which exercise the engines but not realistic output distributions. Speculative decoding therefore uses real chat prompts instead.
- The Hugging Face baseline measures static batches; concurrency equals batch size and all sequences of a batch share a time to first token.
- Agent traces use synthetic assistant turns and synthetic tool results so that prefixes are identical across runs; only the system prompts and tool schemas are real.
- ORPO and SimPO use the experimental trainers of the pinned TRL release.
- The student trains with float32 weights and bf16 autocast, which costs about 24 GB for the 1.5B model; `student_training.dtype: bfloat16` trades that memory for possible rounding loss at a learning rate of 1e-6.
- The disaggregation SLO checks chat-class time to first token and overall inter-token latency; long-prompt time to first token is reported but not part of the SLO.
- A kind run on CPU shows deployment mechanics and autoscaling, not GPU performance. Every Kubernetes table names its hardware.
- Prompt lengths in the disaggregation workload are approximate (about one token per word); measured prompt lengths are recorded in the results.
