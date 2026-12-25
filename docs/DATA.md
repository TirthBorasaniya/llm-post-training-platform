# Data provenance

Every dataset is pinned to a Hub commit hash in `configs/data.yaml`. `make data` downloads the pinned revisions, applies the filters below, and writes the manifest `results/data_manifest.json` with row counts before and after each filter and the SHA-256 of every output file.

## Datasets

| Use | Hub id | Revision | Split | License | Selection |
|---|---|---|---|---|---|
| Supervised fine-tuning | `HuggingFaceH4/ultrachat_200k` | `8049631c405ae6576f93f445c6b8166f76f5505a` | `train_sft` | MIT | seeded shuffle, first 20,000 rows that pass every filter |
| Preference optimization | `HuggingFaceH4/ultrafeedback_binarized` | `3949bf5f8c17c394422ccfab0c31ea9c20bdeb85` | `train_prefs` | MIT | seeded shuffle, first 20,000 rows that pass every filter |
| Distillation prompts | `trl-lib/ultrafeedback-prompt` | `2f5b1bc3e81879a720a8c870a82d668923d8aebe` | `train` | derived from `openbmb/UltraFeedback` (MIT); the dataset card states no license | seeded shuffle, first 20,000 rows that pass every filter |
| Judge prompts | `HuggingFaceH4/ultrafeedback_binarized` | `3949bf5f8c17c394422ccfab0c31ea9c20bdeb85` | `test_prefs` | MIT | 300 single-turn prompts of at most 1,024 tokens, unique by text, drawn with a fixed seed; committed as `eval/judge_prompts.jsonl` |

The preference pairs come from the public UltraFeedback binarization, not from private human labels. Token lengths are counted with the tokenizer of the 7B base model.

## Filters

1. Conversion: dialogues must alternate user and assistant turns, end with the assistant, and contain no blank turn. Preference pairs must share an identical prompt and differ in their final completion.
2. Length: the full record (prompt and completions) must fit within `max_tokens` of its dataset entry.
3. Decontamination against every evaluation text: the 300 judge prompts and the question fields of the benchmark sources below. A row is dropped on a normalized exact match or on a MinHash near-duplicate match (128 permutations, 4 rows per band, 5-word shingles, estimated Jaccard similarity of at least 0.8).
4. Uniqueness of the prompt after normalization. For a dialogue with several turns this is the first user message, which is also the text compared in step 3.

The judge prompts are committed, so they must also pass the repository's content checks. Prompts with an em dash, an emoji, a network or email address, a home directory path, or the name of a cloud provider are left out before sampling (`src/llmplatform/data/content_rules.py`). This removes 45 of the 1,972 otherwise eligible prompts.

## Benchmark sources used for decontamination

| Benchmark | Hub id | Field |
|---|---|---|
| GSM8K | `openai/gsm8k` | `question` |
| MMLU | `cais/mmlu` | `question` |
| ARC Challenge | `allenai/ai2_arc` | `question` |
| HellaSwag | `Rowan/hellaswag` | `ctx` |
| TruthfulQA | `truthfulqa/truthful_qa` | `question` |
| IFEval | `google/IFEval` | `prompt` |

Benchmark sources are loaded at their default branch head at preparation time. The manifest records the number of reference texts taken from each source.

## CUAD

Contract clause extraction uses CUAD v1 (The Atticus Project, CC BY 4.0), downloaded from the dataset repository at a fixed commit and verified by SHA-256 (`configs/contracts/cuad.yaml`). It holds 510 contracts, 20,910 questions, and 13,823 marked spans. The contracts are not stored in this repository.

`eval/cuad_split.json` lists every contract with its split, the SHA-256 of its text, a group number, and a contract type. `python scripts/contracts.py split` draws the split again and fails if the file differs.

| Split | Contracts | Rule |
|---|---|---|
| Test | 102 | the official CUAD test set |
| Excluded | 17 | official training contracts from the 11 companies that also have a test contract |
| Validation | 82 | drawn by group from the rest with a fixed seed |
| Train | 309 | the rest |

A group holds the contracts of one company and near-copies (estimated Jaccard similarity of at least 0.5 on 5-word shingles). Company names are read from the titles, so two names of one company count as two unless their contracts are near-copies. 68% of the questions have no matching clause. Per window of 2,048 tokens it is 94%, which is why training samples are balanced and scores are not.

## Models

Model revisions are pinned in `configs/models.yaml`. The 7B and 1.5B base models are released under Apache 2.0; `scripts/render_model_card.py` checks the license field before a card is published.

<!-- results:data_manifest:start -->
<!-- results:data_manifest:end -->
