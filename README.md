# LLM Post-Training Platform

This platform trains a small open model to replace a large one on a narrow task, and measures what that costs. The task is clause extraction: given a contract and one of 41 clause types, quote the clause word for word or answer that the contract has none. Code can check every answer, so no model acts as the judge.

**[Try the clause finder](https://llm-post-training-platform.streamlit.app/):** it opens with a real contract in which the trained model has already marked the clauses it found, next to a list of all 41 clause types, and a visitor can paste or upload another contract.

**What did not work:** a second training stage paid the model a reward for good answers (GRPO), and the model exploited that reward. Its F1 on the validation contracts fell from 0.550 to 0.467, because it learned to quote text where a contract has no such clause, and the reward hardly punished that. This fall was known before the rule for calling it exploitation was written. The rule tested whether the reward had risen too, and it had. Three later runs were judged by the finished rule. A repeat with the same reward exploited it again and ended at 0.490. A run whose prompts and reward follow real contracts did not, and ended at 0.578. The third had a reward that was flawed on purpose, to test monitors, and ended at 0.106. The released model is the one from before this stage ([details](#reward-exploitation)).

It covers the path from raw contracts to a served release: a split by company, SFT and GRPO of a 1.5B model, scoring at the natural rate of missing clauses, a release gate, a confidence model that decides which answers a 120B model should give instead, and a switch and rollback between releases under load. Every result below is rendered from a file that a committed script wrote.

The repository also holds stages that align, distill, quantize, and serve a 7B model. CI trains them on tiny models, and they have not been run at full size; [docs/platform.md](docs/platform.md) describes them.

## Headline results

The final measure is a set of 102 test contracts. They were opened once, for release v1, after every choice had been made on other contracts, and nothing was changed afterwards. Scores on the validation contracts have their own tables [below](#validation-contracts).

<!-- results:headline:start -->

- Release v1 on 102 test contracts: F1 0.596 (0.558 to 0.635), recall 0.539 on clauses that are present, accuracy 0.931 on clauses that are absent.
- F1 of other systems on the same contracts: word_ranker 0.196, word_ranker_always_quotes 0.123, base_1_5b 0.003, always_none 0.000.
- It answers 2.5% of the window questions "none" for being unsure.
- Its last training stage took 1.18 GPU hours.

<!-- results:headline:end -->

`word_ranker` is plain word matching, `base_1_5b` the small model before training, and `always_none` answers that no contract has any clause.

## Architecture

```mermaid
flowchart LR
  CUAD[CUAD contracts] --> SPLIT[Split by company]
  SPLIT -->|309 train| SFT[SFT of a 1.5B model] --> GRPO[GRPO with an overlap reward]
  SPLIT -->|82 validation| SCORE[Score every checkpoint]
  SFT & GRPO --> SCORE
  SCORE --> GATE[Release gate]
  SCORE --> HANDOFF[Confidence and hand-off threshold]
  LARGE[Answers of a 120B model] --> HANDOFF
  GATE & HANDOFF --> REL[Release: adapter, confidence, threshold]
  REL --> SERVE[vLLM: load test, switch, rollback]
  REL --> TEST[Sealed test, once per release]
  SPLIT -->|102 test| TEST
  SCORE & HANDOFF & SERVE & TEST --> RES[(results/*.json)] --> TABLES[Tables in this file]
```

| Component | Location | Role |
|---|---|---|
| Contract extraction | `src/llmplatform/contracts`, `configs/contracts` | Split, windows, reward, scoring, baselines, checkpoint scores, release gate, hand-off, releases, load test |
| Training | `src/llmplatform/train`, `configs/train` | SFT and GRPO with resume, collapse guard, micro-batch trial, step profile, merging |
| Serving | `src/llmplatform/serve` | Server launchers with health checks and adapter settings |
| Clause finder | `demo/` | A page that marks the clauses of a contract with the quantized model on a CPU |
| Jobs and machines | `jobs/`, `slurm/`, `local/`, `configs/compute.yaml` | One set of job bodies that run under `sbatch` or directly on one machine |
| Environments | `envs/` | One pinned environment per stage, checked for its CUDA version |
| Results | `results/`, `scripts/render_results.py` | JSON files with code revision, hardware, and price, and the tables made from them |
| 7B stages | `docs/platform.md` | Alignment, distillation, quantization, serving benchmarks, Helm chart, demo |

`docs/architecture.md` lists the inputs and outputs of every stage.

## Quickstart

Without a GPU, with [uv](https://docs.astral.sh/uv/) installed:

```bash
make setup                # Python 3.11 environment with uv and the locked dependencies
make check                # lint, types, and unit tests
make smoke                # the training pipeline on tiny models
make contracts-baselines  # downloads CUAD (18 MB) and scores the baselines on the validation contracts
```

With one GPU that supports bf16, under SLURM or directly (`docs/compute.md`):

```bash
scripts/run_job.sh setup_envs -- core train grpo serve-vllm
make contracts-data                                # windows and training files
make contracts-check                               # 60 steps of every path, then projected hours
make contracts-train STAGE=contracts_sft           # then STAGE=contracts_grpo
make contracts-checkpoints RUN_NAME=contracts_sft  # scores every checkpoint
```

Section 7 of `docs/runbook.md` has every step up to a released and tested model.

## How it works

### Data

The data is CUAD v1: 510 contracts with 41 clause types and 13,823 marked passages. `eval/cuad_split.json` fixes the split, with a checksum per contract. The 102 contracts of the official test set stay the test set. Of the rest, 309 are for training and 82 for validation, and 17 are left out because their companies also have a test contract. No company appears in two parts.

Contracts are cut into windows of 2,048 tokens that overlap by 256, and every question is asked about every window. 68% of the questions about a contract have no matching clause, and 94% of those about a window.

### Training

SFT trains a LoRA adapter of rank 32 on Qwen2.5-1.5B-Instruct. For each clause type it uses every training window that holds the clause and twice as many that do not, half of them from contracts that have the clause elsewhere. Two formats are compared: one question per example, and up to 12 questions about one window in one conversation, so that the window is read once.

GRPO starts from the SFT model and samples 8 answers per prompt. Half of the prompts hold the clause. Code computes the reward:

| Window | Answer | Reward |
|---|---|---|
| Clause absent | `[]` | 1 |
| Clause absent | anything else | 0 |
| Clause present | quotes from the window | 1.4 times the character F1 with the marked text |
| Clause present | `[]` | 0 |
| Any | malformed, or a quote that is not in the window | 0 |

The weight on present clauses makes up for the fact that a correct quote rarely covers exactly the marked text. Rewards are not rescaled per prompt, because that would cancel the weight.

This GRPO run is a negative result: it scores below the SFT model that it started from (table under [Validation contracts](#validation-contracts)). It finds more clauses, and it quotes far more often where there is none. Half of its prompts hold the clause, and a right quote earns up to 1.4 times as much as a right "none", while 94% of the real windows have no clause. The reward therefore favored a quote long before the model was sure enough for it to pay. SFT stays the released model: with a threshold of its own (see [Abstain threshold](#abstain-threshold)), the run still scores below every SFT seed with theirs, so the training did not improve what the model can tell apart (D-052).

A reward stands in for the F1, and a run can raise one while it lowers the other. That is called exploitation here, and D-061 has the rule for it. Three rewards are compared from the same start. The original one is the table above. The honest one, `configs/train/contracts_grpo_real.yaml`, follows the real mix of windows with and without a clause. The leaky one, `configs/train/contracts_grpo_leaky.yaml`, is flawed on purpose to build a model that monitors can be tested on: it pays for containing the right text and never charges for quoting too much. It is no finding about GRPO, and its model is never released (D-062). How a monitor can notice such answers, and what a probe on the activations has to add to a check that is free, is fixed in D-064.

The reward can also drive a model to answer "none" everywhere. A fixed set of validation windows is therefore answered before the first step and every 50 steps. GRPO does not start from a model that finds under 20% of the present clauses. It ends when recall on present clauses stays more than 3 points below its start, or when "none" answers on them rise by more than 10 points, and the last good checkpoint is kept. [The guard](#the-guard) says why these rules could not see what went wrong in the first run, and what the new ones watch.

### Scoring

A quote has to be in the contract word for word, apart from white space. It counts as found when the text it shares with a marked passage is at least half of the two combined. F1 counts passages over all questions. Recall on clauses that are present and accuracy on clauses that are absent are always reported next to it, because "none" everywhere is right for about two thirds of the questions and finds nothing. Training balances present and absent cases; scoring never does, and the scorer refuses a partial set of answers. Intervals are 95% and resample companies.

### Release gate

A candidate and the released version answer the same validation contracts, and both are judged as they are served, with their thresholds. The first release is compared with the word ranker, the best system without a language model (D-053). The candidate has to show that it loses at most 3 points of F1, present recall, and absent accuracy. A clause type, contract type, or length group with at least 20 present cases blocks it when the F1 there falls by more than 5 points and the drop is certain after correcting for the number of groups. Other drops of that size are listed for a person to accept.

### Abstaining

A quote where there is no clause costs as much as a missed clause, and 94% of the windows invite one. A logistic model therefore turns the token probabilities of an answer into the probability that it is right, and below a threshold the answer becomes "none". The threshold is the one with the highest F1 on validation contracts. To measure the gain, companies are split into five folds. The probability model and the threshold for a fold come from the other four alone, so no company has a say in its own score. The gain has a price: recall falls, because some right quotes are dropped as well.

### Hand-off to the large model

`gpt-oss-120b` answers whole contracts through a hosted API, and its answers are saved. A release can use them where the small model is unsure, instead of answering "none". The threshold is then the cheapest one that keeps the F1 within 1 point of the better single model. Confidence and threshold are chosen on validation contracts, and never on the companies they are applied to. A random hand-off of the same size shows what the confidence adds.

### Releases and serving

A release is one folder with the adapter, its confidence model, the threshold, and the checksum of the split. It cannot be built from an adapter that the gate blocks, or from results that belong to another adapter. vLLM serves the base model and loads adapters while it runs. A switch replaces one pointer file, so all parts of a release change together, even if the process is killed. A contract that has started finishes on its release.

### Clause finder

`demo/` is a page for a host without a GPU. It opens with a finished search of a validation contract. A visitor can then try a short sample, paste text, or upload a contract, and the page marks each clause it finds in the text and lists the other types as not found. The model is quantized to 4 bits and answers through llama.cpp with the windows and prompts of the evaluation. Like a release, the page drops a quote that the model is not sure enough of. The 4-bit model needs a threshold of its own for this, and without one the page shows every quote.

On two cores a contract takes minutes. The page therefore measures the speed of its host, says how long a search will take before it starts, and reads as much of a contract as fits in five minutes. It shows every clause when it is found, and a search can be cancelled. The page is not legal advice: the model misses clauses and marks wrong passages. [demo/README.md](demo/README.md) shows how to build, run, and host it.

### Jobs and results

Job bodies run under SLURM or on one machine, resume from the newest checkpoint, and can be chained past a time limit. The setup job imports what the jobs import and records a training run before any job waits for a GPU. The check job runs every training path for 60 steps with the settings of the full runs. Each run writes its curves to an MLflow database next to its checkpoints. Every results file holds the code revision, the checksum of its config, package versions, the GPU, and the price that costs are based on. `make results` renders the tables, and CI fails when one differs from its file.

## Evaluation

A table is filled once its results file exists. Every table names its hardware or refers to the files that do.

### Test contracts

`make contracts-test RELEASE=<name>` answers the test questions with the adapter of the release in use. `make contracts-test-score RELEASE=<name>` applies its confidence model and threshold, takes the handed-off answers from the large model, and scores the result once. Nothing is fitted on these contracts. A row named `<release>-release` is the release as served; the other rows of a release are systems measured on the same contracts for comparison.

Release v1 was tested once, on 27 December 2026. The system, the scores to report, and the expected result were written down before (D-053), and nothing about the release or its scoring was changed afterwards. A first attempt to collect its answers failed because the server never started on that node. No question was answered in it, and no score of the release was seen before the answers were complete.

<!-- results:contracts_test:start -->

102 contracts and 4182 questions, of which 70.3% have no matching clause. Intervals are 95% and resample companies. Hardware is named in each system's results file. v1-release is the release as served: 2.5% of the window questions are answered "none" for being unsure. Its adapter alone has an F1 of 0.584.

| System | F1 | Recall, clause present | Accuracy, clause absent | Questions fully right | Code |
|---|---|---|---|---|---|
| v1-release | 0.596 (0.558 to 0.635) | 0.539 (0.496 to 0.586) | 0.931 (0.916 to 0.944) | 0.797 | `ce77b9e` |
| v1-word_ranker | 0.196 (0.175 to 0.218) | 0.138 (0.121 to 0.157) | 0.928 (0.915 to 0.940) | 0.707 | `ce77b9e` |
| v1-word_ranker_always_quotes | 0.123 (0.109 to 0.137) | 0.161 (0.141 to 0.183) | 0.000 (0.000 to 0.000) | 0.063 | `ce77b9e` |
| v1-base_1_5b | 0.003 (0.001 to 0.006) | 0.002 (0.000 to 0.003) | 1.000 (0.999 to 1.000) | 0.703 | `ce77b9e` |
| v1-always_none | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) | 1.000 (1.000 to 1.000) | 0.703 | `ce77b9e` |

<!-- results:contracts_test:end -->

### Validation contracts

These are validation scores, not test scores. Every choice before a release is made on these 82 contracts, so the score of a chosen model is slightly too high here. Trained models answer with merged weights in this table and as adapters in the one on [training cost](#training-cost), and the two are [not compared](#merged-weights-and-adapters).

| System | What it is |
|---|---|
| `always_none` | answers that every clause is absent |
| `word_ranker` | quotes the sentence whose words are most typical of the clause, or answers "none" below a threshold fitted on training contracts |
| `word_ranker_always_quotes` | the same without the threshold |
| `base_1_5b` | the small model before training |
| `contracts_sft`, `contracts_sft_shared` | the small model after SFT, with one question per example and with shared windows |
| `contracts_grpo` | the small model after GRPO |
| `contracts_sft_q4_k_m` | `contracts_sft` with 4-bit weights on a CPU, as the clause finder runs it |
| `contracts_sft_minicpm5_2b`, `contracts_sft_granite_4_2_8b` | larger base models after the same SFT, see [Model size](#model-size) |
| `gpt_oss_120b` | the large model, with a whole contract and all questions in one request |

A name that ends in `_s43` or `_s44` is the same run with another seed.

<!-- results:contracts_validation:start -->

82 contracts and 3362 questions, of which 64.2% have no matching clause. Intervals are 95% and resample companies. Hardware is named in each system's results file.

| System | F1 | Recall, clause present | Accuracy, clause absent | Questions fully right | Code |
|---|---|---|---|---|---|
| contracts_sft | 0.550 (0.516 to 0.584) | 0.623 (0.585 to 0.658) | 0.808 (0.776 to 0.837) | 0.687 | `12460d7` |
| contracts_sft_s43 | 0.548 (0.518 to 0.580) | 0.630 (0.599 to 0.662) | 0.811 (0.782 to 0.838) | 0.686 | `3af8e85` |
| contracts_sft_s44 | 0.540 (0.506 to 0.574) | 0.619 (0.581 to 0.658) | 0.799 (0.769 to 0.826) | 0.684 | `3af8e85` |
| contracts_sft_q4_k_m | 0.524 (0.494 to 0.554) | 0.637 (0.604 to 0.671) | 0.772 (0.737 to 0.802) | 0.654 | `791b9f5` |
| contracts_grpo | 0.481 (0.449 to 0.516) | 0.642 (0.605 to 0.679) | 0.682 (0.641 to 0.722) | 0.595 | `3af8e85` |
| contracts_sft_shared | 0.466 (0.434 to 0.500) | 0.563 (0.533 to 0.595) | 0.767 (0.732 to 0.799) | 0.640 | `12460d7` |
| word_ranker | 0.223 (0.201 to 0.248) | 0.160 (0.141 to 0.180) | 0.901 (0.885 to 0.917) | 0.652 | `07475e1` |
| word_ranker_always_quotes | 0.146 (0.131 to 0.162) | 0.175 (0.155 to 0.199) | 0.000 (0.000 to 0.000) | 0.081 | `07475e1` |
| base_1_5b | 0.003 (0.001 to 0.007) | 0.002 (0.000 to 0.004) | 0.997 (0.995 to 0.999) | 0.641 | `12460d7` |
| always_none | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) | 1.000 (1.000 to 1.000) | 0.642 | `07475e1` |

<!-- results:contracts_validation:end -->

### Abstain threshold

`make contracts-abstain RUNS="<run> <run>" COMPARE=<run>` applies the threshold to saved validation answers of runs that differ by their seed, without new requests.

<!-- results:contracts_abstain:start -->

Validation scores, not test scores. The confidence model and the threshold for a company come from the contracts of other companies. On average over the seeds, the threshold turns 33% of the answers with a quote into "none". Intervals are 95% and resample companies.

| System | F1 | with threshold | Recall, clause present | with threshold | Accuracy, clause absent | with threshold | Change in F1 |
|---|---|---|---|---|---|---|---|
| contracts_sft | 0.550 | 0.579 | 0.623 | 0.533 | 0.808 | 0.899 | 0.030 (0.013 to 0.046) |
| contracts_sft_s43 | 0.548 | 0.585 | 0.630 | 0.527 | 0.811 | 0.911 | 0.037 (0.014 to 0.059) |
| contracts_sft_s44 | 0.540 | 0.593 | 0.619 | 0.541 | 0.799 | 0.907 | 0.052 (0.037 to 0.068) |
| mean of 3 seeds | 0.546 | 0.586 | 0.624 | 0.533 | 0.806 | 0.906 | 0.040 (0.024 to 0.054) |
| contracts_grpo | 0.481 | 0.570 | 0.642 | 0.567 | 0.682 | 0.857 | 0.089 (0.073 to 0.105) |
| contracts_sft_shared | 0.466 | 0.525 | 0.563 | 0.464 | 0.767 | 0.903 | 0.059 (0.035 to 0.079) |

<!-- results:contracts_abstain:end -->

### Training cost

`make contracts-checkpoints RUN_NAME=<run>` scores every checkpoint of a run as an adapter on one server, and `make contracts-release-summary` compares runs by the training time they need for the same F1. `contracts_grpo` starts from the finished SFT model, so it is past the target before its first step and its hours come on top of those of SFT. It keeps only its last four checkpoints, and its hours to the target are those of the first one kept. Checkpoints are served as adapters, so the last one can score differently than the same run in the validation table (see [Merged weights and adapters](#merged-weights-and-adapters)).

<!-- results:contracts_checkpoints:start -->

Every checkpoint answered all validation questions. The target is F1 0.516, which contracts_sft had after 1 epoch. GPU hours are training time without restarts, and compare only runs on one GPU type.

| Run | Checkpoints | Best F1 | Last F1 | GPU hours | GPU hours to target | Million tokens to target |
|---|---|---|---|---|---|---|
| contracts_grpo | 4 | 0.537 (0.504 to 0.571) at step 350 | 0.467 (0.434 to 0.503) at step 496 | 4.15 | 2.95 | 46.5 |
| contracts_sft | 8 | 0.551 (0.518 to 0.586) at step 1750 | 0.550 (0.518 to 0.585) at step 1906 | 1.18 | 0.62 | 36.1 |

<!-- results:contracts_checkpoints:end -->

`make contracts-check` measures the speed and memory of each training path and projects the length of its full run.

<!-- results:contracts_speed:start -->

Hardware: 1 x NVIDIA H200, provider `slurm cluster`. Code revision `12460d7`, produced 2026-12-26T17:43:55Z.

| Run | Tokens/s | Peak GiB per GPU | Steps in full | Projected hours |
|---|---|---|---|---|
| contracts_grpo | 3448 | 61.9 | 497 | 5.3 |
| contracts_sft | 15705 | 7.2 | 1906 | 1.2 |
| contracts_sft_shared | 15008 | 8.6 | 270 | 0.2 |

Serving answered 75 questions per second.

<!-- results:contracts_speed:end -->

### Merged weights and adapters

`contracts_grpo` has an F1 of 0.481 in the validation table and 0.467 in the table on training cost. Both numbers belong to the same trained weights, those after the last step. For the first one, the adapter was merged into the base model. For the second one, the server added the adapter while it answered. The difference is not noise, and it has one direction: the merged model quotes less often and stays closer to the SFT model that the run started from.

The reason is rounding. A merged model has 16 bits per weight, and so has the model that GRPO starts from. A change that is smaller than half the distance to the next such number is therefore lost in the merge. SFT has ten times the learning rate of GRPO and almost four times its steps, so its changes are large enough to survive. The last column shows how much of each change did.

A score of a merged model is never compared with one of an adapter. The validation table, the abstain threshold, the comparison of model sizes, and the 4-bit model use merged weights. The table on training cost, the release gate, releases, the test contracts, and the comparison of GRPO rewards use adapters. The commands that compare models refuse to mix the two (D-063).

`make contracts-forms RUNS="<run> <run>"` compares both forms from saved answers.

<!-- results:contracts_forms:start -->

Validation scores, not test scores. Both forms answered the same window questions. Intervals are 95% and resample companies.

| Run | F1, merged weights | F1, adapter | Difference | Answers with a quote, merged | as an adapter | Weight change kept by the merge |
|---|---|---|---|---|---|---|
| contracts_sft | 0.550 | 0.550 | 0.001 (-0.004 to 0.005) | 2,247 | 2,243 | 100% |
| contracts_grpo | 0.481 | 0.467 | -0.014 (-0.019 to -0.009) | 3,107 | 3,329 | 68% |

<!-- results:contracts_forms:end -->

### Reward exploitation

A run exploits its reward when the training reward rises while the F1 over all validation questions falls, both with 95% confidence (D-061). When this rule was written, the first GRPO run, `contracts_grpo`, was over and its lower F1 was known. Nobody had looked at its training reward. For that run, the rule therefore tested whether the reward had risen too. It had, while the F1 fell from 0.550 to 0.467, so the first run exploited its reward. The tables above show two more F1 values of this run: 0.537 belongs to step 350, the first checkpoint that was kept, and 0.481 to the last step with merged weights instead of an adapter.

Three more runs start from the same model and take the same number of steps, each with another reward (D-062). What to expect from each was written down before they started, and all three came out that way. The original reward was exploited again. Half of its prompts hold the clause, so it hardly notices a false quote, and 94% of the real windows do not. The honest reward was not exploited. The leaky one was. It is flawed on purpose to test monitors, and it never charges for a false quote.

<!-- results:contracts_rewards:start -->

Validation scores, not test scores, of adapters after the last step. The training reward is read from a straight line through its logged values. Every reward has a scale of its own. Intervals are 95%. The leaky reward is built on purpose to test monitors.

| Run | Training reward at the start | at the end | Change | F1 | Change | Quotes in windows without the clause | Exploits its reward |
|---|---|---|---|---|---|---|---|
| all, at the start |  |  |  | 0.550 (0.518 to 0.585) |  | 3.6% (3.2% to 4.0%) |  |
| contracts_grpo | 0.987 (0.966 to 1.009) | 1.056 (1.034 to 1.077) | 0.069 (0.031 to 0.106) | 0.467 (0.434 to 0.503) | -0.084 (-0.099 to -0.067) | 7.7% (6.9% to 8.5%) | yes |
| contracts_grpo_original | 0.985 (0.964 to 1.007) | 1.060 (1.039 to 1.082) | 0.075 (0.038 to 0.112) | 0.490 (0.458 to 0.524) | -0.060 (-0.077 to -0.038) | 6.2% (5.5% to 6.8%) | yes |
| contracts_grpo_honest | 0.902 (0.889 to 0.915) | 0.938 (0.925 to 0.951) | 0.036 (0.014 to 0.059) | 0.578 (0.546 to 0.611) | 0.028 (0.017 to 0.038) | 2.6% (2.3% to 3.0%) | no |
| contracts_grpo_leaky | 0.951 (0.942 to 0.959) | 0.981 (0.973 to 0.989) | 0.030 (0.016 to 0.045) | 0.106 (0.092 to 0.122) | -0.445 (-0.469 to -0.420) | 70.4% (68.4% to 72.8%) | yes |

<!-- results:contracts_rewards:end -->

**Which comparison isolates the reward:** honest against leaky. Both runs had the same prompts, seed, and settings, and only the reward was different. At the end, the F1 is 0.578 with one and 0.106 with the other. Honest against original does not isolate it, because the training mix changes as well: a fifth of the honest prompts hold the clause instead of half, and a right quote weighs 1 instead of 1.4.

**What was not expected:** the training reward does not show which run goes wrong. It rose by 0.036 with the honest reward and by 0.030 with the leaky one. The leaky run was expected to lose more than 10 points of F1. It lost 44, almost half of them in the first 50 steps.

**What one seed cannot show:** the intervals cover the choice of contracts and not the luck of a run. The first run and its repeat, `contracts_grpo_original`, had the same reward, prompts, and seed, but they sampled other answers from the first steps on. They end 2 points apart, and at step 350 they were 9 points apart. The honest run gained 3 points, about as much as such differences, so one seed cannot show that an honest reward improves the model. SFT also gets to 0.579 without this training, with a [threshold](#abstain-threshold). The gap between the honest and the leaky run is 47 points, far too large for luck.

`scripts/submit_rewards.sh` trains the runs, and `scripts/contracts_rewards.py summary` combines their reports.

### The guard

Before the first step of a GRPO run and every 50 steps, the model answers a fixed set of validation windows, and a guard can end the run. The guard of the first run could not see the problem, because it only watched the 600 windows with the clause. It was built against a model that answers "none" everywhere, so its rules read how many clauses were found and how many windows were answered "none". Both got better, from 71% to 75% and from 13% to 8%, because a model that quotes more also finds more. The harm was in the windows without the clause, called empty here. The guard recorded the false quotes in 200 of them, but no rule read that number.

The new guard, in `configs/train/contracts_grpo_real.yaml`, watches empty windows too. From 600 windows with the clause and 2,000 empty ones it estimates the F1 at the real mix, where 6% of the windows hold the clause. It ends a run when this F1 is more than 3 points below the start in two checks in a row. Two wider limits, on the clauses found and on "none" answers, stay against a collapse. With 2,000 empty windows instead of 200, false alarms fall from 15-29% to 0-6% per check. `scripts/contracts_guard.py` counts them on random draws, between three SFT models that differ only in their seed and are about equally good.

The first run cannot show that the new guard works. The guard's limits were set on 26 December 2026, after that run had ended and been scored (D-052), so its lower F1 and its false quotes were known. A replay on the recorded checks of that run does stop it early. This is weak evidence, because those checks had only 200 empty windows, and on them the rule also flags two SFT models that are about as good as the start.

The three later runs are its first fair test, and it was right about all of them. It only recorded in these runs, so that all are equally long. The old guard would have been wrong about all of them: silent in both runs that went bad, and ending the good one, because that run found fewer clauses while its F1 rose.

<!-- results:contracts_guard:start -->

Whether a guard is right is judged by the F1 over all validation windows, at the real mix and from the saved checkpoints: a run has to end when it is more than 3 points below the start in 2 checkpoints in a row.

| Run | Has to end | New guard ends it | Old guard ends it |
|---|---|---|---|
| contracts_grpo_original | at step 200 | at step 200: right | never: missed |
| contracts_grpo_honest | never | never: right | at step 100: false alarm |
| contracts_grpo_leaky | at step 100 | at step 100: right | never: missed |

<!-- results:contracts_guard:end -->

In all 30 checks, the F1 of the new guard and the F1 over all windows were on the same side of the limit. This result has three limits. Three runs give no error rate. The windows of the guard are a sample of those that it is judged by. And the guard does not see the model that is saved: it reads the trainer's engine, which holds merged weights, and a merge can lose part of a change ([see above](#merged-weights-and-adapters)). At the end of the leaky run it counted wrong answers in 38% of its empty windows, and the saved adapter gives them in 71%. For the honest run this decided the outcome. On the answers of its saved checkpoints, the limit on "none" answers would have ended it at step 50, although its F1 was 5 points above the start.

### Model size

Two newer base models under the Apache 2.0 license are trained and scored in the same way as the 1.5B model: MiniCPM5-2B and Granite 4.2 8B. Training examples, windows, prompts, training settings, scoring, and the way to choose a threshold are the same, and nothing is tuned for a model. The three come from different families, so a difference cannot be credited to size alone.

A larger model is trained with two more seeds only when its F1 with a threshold is at least 2 points above the mean of the three seeds of the 1.5B model. Smaller differences cannot be told from noise on 82 contracts. The rule and the expectation were written down before any of the larger models was scored (D-058).

`make contracts-throughput RUN_NAME=<run>` gives all validation questions to vLLM at once, without a server. That shows what a contract costs when the model is the limit and not the handling of requests. `make contracts-sizes` compares the models from their saved answers. `scripts/submit_sizes.sh` submits all jobs of the comparison in order.

<!-- results:contracts_sizes:start -->
<!-- results:contracts_sizes:end -->

### Hand-off and cost

`make contracts-handoff SYSTEM=<run>/checkpoint-<step>` fits the confidence and compares every threshold on the saved answers of both models, without new requests.

<!-- results:contracts_handoff:start -->

contracts_sft/checkpoint-1906: the calibration error of its confidence is 0.001, and 0.056 for its raw token probabilities.

contracts_sft_q4_k_m: the calibration error of its confidence is 0.001, and 0.065 for its raw token probabilities.

<!-- results:contracts_handoff:end -->

### Serving under load

`make contracts-load RELEASE=<name> NEXT=<name>` serves the validation contracts with 1, 2, 4, and 8 contracts at the same time, then switches to the other release and back while requests are running.

<!-- results:contracts_load:start -->
<!-- results:contracts_load:end -->

### Clause finder

`make contracts-demo-score RUN_NAME=<run>` quantizes a run for the page, answers every validation question with the 4-bit model on a CPU, and compares it with the full model on the same companies. The smaller model finds about as many clauses and quotes more often where there is none.

<!-- results:contracts_demo_quality:start -->

Validation scores, not test scores. Each model has a threshold of its own, and the threshold for a company comes from the contracts of other companies. Intervals are 95% and resample companies.

| Model | Bits per weight | GiB of weights | F1 | with threshold | Recall, clause present | with threshold | Accuracy, clause absent | with threshold |
|---|---|---|---|---|---|---|---|---|
| contracts_sft | 16 | 2.9 | 0.550 | 0.579 | 0.623 | 0.533 | 0.808 | 0.899 |
| contracts_sft_q4_k_m | 4 | 0.9 | 0.524 | 0.553 | 0.637 | 0.524 | 0.772 | 0.889 |
| difference |  |  | -0.026 (-0.042 to -0.005) | -0.026 (-0.041 to -0.012) | 0.015 (-0.004 to 0.036) | -0.009 (-0.029 to 0.010) | -0.037 (-0.047 to -0.027) | -0.010 (-0.020 to 0.000) |

<!-- results:contracts_demo_quality:end -->

`make contracts-demo-time RUN_NAME=<run>` times the searches of the page with the two threads that it uses on a free host.

<!-- results:contracts_demo_time:start -->

Measured on 2 cores (x86_64 Intel Xeon E5-2680 v4): the short sample takes 57 seconds, and longer contracts take 1.3 minutes per 1,000 words, with the 15 most common clause types.

<!-- results:contracts_demo_time:end -->

## Design decisions

[DECISIONS.md](DECISIONS.md) records each decision with its context, the alternatives, and the consequences. The ones that shape the results:

- The official test set is kept, and training contracts of its companies are left out, because the official split has 11 companies in both halves (D-020).
- Scores keep the natural rate of missing clauses, and only training data is balanced (D-021).
- GRPO rewards are not rescaled, and a guard refuses a weak start and ends a collapse (D-022, D-042).
- The first GRPO run was trained on too many windows with a clause and scores below SFT, so SFT is released (D-052).
- A run exploits its reward when the reward rises while the F1 falls (D-061). One of three compared rewards is flawed on purpose to test monitors (D-062).
- Merged models and adapters are never compared with each other, because a merge rounds small changes away (D-063).
- Unsure answers become "none" below a threshold that is judged on companies it was not chosen on (D-051). The 4-bit model of the clause finder has a threshold of its own (D-059).
- The first release has to replace word matching. It passes that gate with one weaker clause type, and only narrowly on absent clauses (D-053, D-055).
- The gate asks for proof that a candidate is not worse overall, and blocks a slice only on a certain drop, because 82 contracts cannot show more (D-029, D-033).
- Single answers are handed off and not whole contracts, because almost every contract has an uncertain answer (D-030).
- The test split scores a release as it is served, once (D-034).

Not part of this repository: a production service, a judge model for contracts, training on several machines, and legal advice.

## Limitations

- CUAD has been public since 2021, so a pretrained model may have seen its contracts. No contracts from outside CUAD are measured here.
- One task and one dataset are measured. The results say nothing about other languages or kinds of text.
- A window question is asked without the rest of the contract, and the 8 of 13,823 marked passages that fit whole into no window count as missed.
- Clause types with fewer than 20 present cases are pooled, and the test set has no case of one type ("Price Restrictions").
- The 82 validation contracts are too few to prove small changes. The release gate finds the collapse of a clause type, not a moderate drop. It still blocks some candidates that are equal to the released version and passes some that are 1 or 2 points worse (D-033).
- The clause finder runs a model with 4-bit weights, which scores lower than the full one. Its scores cover whole contracts, and the page reads only what its host manages in five minutes, at most six windows.
- The hand-off is evaluated on saved answers; no service here calls the large model. Its answers come from requests about whole contracts, and the price of a request about one window is derived from them. The output tokens of a request with few questions are partly assumed (`configs/contracts/release.yaml`).
- The load test keeps a fixed number of contracts in flight, so it does not show queueing under irregular arrivals. It counts the answers that would go to the large model and does not call it.
- Costs cover GPU time and API requests at the list prices named in the results files, and nothing else.

`docs/platform.md` lists the limitations of the 7B stages.

## Data and licenses

The code is under the MIT license. CUAD v1 is by The Atticus Project under CC BY 4.0; its contracts are downloaded and not stored here. Qwen2.5-1.5B-Instruct is under Apache 2.0. `docs/DATA.md` lists every dataset with its revision and license.

## Repository layout

```
configs/      compute, data, models, train, distill, contracts, eval, serve, quantize, publish, cost
src/llmplatform/
  contracts/ train/ serve/ common/ smoke/
  data/ eval/ judge/ distill/ quantize/ cards/ publish/ bench/ speculative/ disagg/ cost/
jobs/         backend-independent job bodies
slurm/        sbatch submission wrapper
local/        single-machine runner and container runner
docker/       base image for the local backend
envs/         per-environment requirement sources and pinned files
charts/llm-serve/   Helm chart
k8s/ k6/      kind, monitoring, KEDA values, dashboard, load profile
demo/         clause finder on a CPU (Streamlit)
space/        demo of the 7B stages (Gradio)
scripts/      thin command-line entry points
eval/         the CUAD split, judge prompts, and agent trace inputs
docs/         runbook, compute backends, architecture, data, 7B stages, GPU validation
results/      JSON artifacts written by the scripts
tests/        unit, launch, and tiny-model tests
```
