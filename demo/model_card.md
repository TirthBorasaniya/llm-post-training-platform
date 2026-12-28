---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
base_model_relation: finetune
language:
- en
pipeline_tag: text-generation
tags:
- gguf
- contracts
---

# Contract clause finder, 4-bit

The files of a page that reads a contract and quotes the passages for 41 types of clauses, on a CPU.

| File | Content |
|---|---|
| `*.gguf` | Qwen2.5-1.5B-Instruct after SFT on clause extraction, quantized to Q4_K_M with llama.cpp |
| `bundle.json` | checksum of the model, clause definitions, three example contracts with their finished searches, and under `abstain` the threshold for unsure quotes with its confidence model, once it was fitted |

## Use

The page downloads both files by their URL. For other programs: the model answers one question at a time. The prompt holds an instruction, up to 2,048 tokens of a contract, the name of a clause type, and its definition, and the answer is a JSON list of exact quotes, or `[]`. The model was trained on this format only, and other prompts were not tested.

An answer says nothing about how sure the model is. With `abstain`, the page turns the token probabilities of an answer into the probability that it is right, and drops a quote below the threshold. Without it, the page shows every quote.

## Scores

`contracts_sft` is the model before quantization, and `contracts_sft_q4_k_m` is the file in this repository.

<!-- results:contracts_demo_quality:start -->

Validation scores, not test scores. Each model has a threshold of its own, and the threshold for a company comes from the contracts of other companies. Intervals are 95% and resample companies.

| Model | Bits per weight | GiB of weights | F1 | with threshold | Recall, clause present | with threshold | Accuracy, clause absent | with threshold |
|---|---|---|---|---|---|---|---|---|
| contracts_sft | 16 | 2.9 | 0.550 | 0.579 | 0.623 | 0.533 | 0.808 | 0.899 |
| contracts_sft_q4_k_m | 4 | 0.9 | 0.524 | 0.553 | 0.637 | 0.524 | 0.772 | 0.889 |
| difference |  |  | -0.026 (-0.042 to -0.005) | -0.026 (-0.041 to -0.012) | 0.015 (-0.004 to 0.036) | -0.009 (-0.029 to 0.010) | -0.037 (-0.047 to -0.027) | -0.010 (-0.020 to 0.000) |

<!-- results:contracts_demo_quality:end -->

## Limits

This is not legal advice. The model misses clauses and quotes wrong passages, and an answer of `[]` does not mean that a contract has no such clause. It was trained and measured on English contracts from one public dataset, which a pretrained model may have seen before.

## License

The weights are a modified version of Qwen2.5-1.5B-Instruct, trained further and quantized, under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The training data, the clause definitions, and the example contracts are from CUAD v1 by The Atticus Project, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
