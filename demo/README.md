# Clause finder

A page that reads a contract, marks the clauses it finds in the text, and lists the other clause types as not found. The small model of this repository answers on the CPU of the host, quantized to 4 bits. The page opens with a finished search, because a new one takes minutes on a small host.

It is not legal advice. The model misses clauses and marks wrong passages, and "not found" does not mean that a contract has no such clause. The [main README](../README.md#clause-finder-1) has the scores of the 4-bit model on the validation contracts, next to those of the full model.

## Build the files

Needs a merged model and no GPU:

```bash
make contracts-demo-build RUN_NAME=contracts_sft CHECKPOINT=<folder of the merged model>
```

The command converts the model to GGUF, quantizes it, answers every question about the example contracts, and writes three files to `.cache/contracts-demo`:

| File | Content |
|---|---|
| `contracts_sft-Q4_K_M.gguf` | the quantized model |
| `bundle.json` | checksum of the model, clause definitions, the threshold, and the example contracts with their finished searches |
| `README.md` | the model card from `demo/model_card.md`, for an upload of the folder |

The converter belongs to the llama.cpp release named in `configs/quantize.yaml`. If it is missing, the command ends with the `git clone` that fetches it. While it works, the folder also holds the model in 16 bits, which is about three times as large.

Build the files again after a change of the prompt, the windows, or the examples. `scripts/contracts_demo.py build --keep` keeps the model file and asks only the questions that have no saved answer.

A new model file has no threshold yet, so the page shows every quote. These commands answer all validation questions with the 4-bit model, fit the threshold on the answers, and put it into `bundle.json`. They take a few hours on a laptop:

```bash
PYTHONPATH=src python scripts/contracts_demo.py score
PYTHONPATH=src python scripts/contracts_demo.py threshold
PYTHONPATH=src python scripts/contracts_demo.py build --name contracts_sft --keep
```

On a cluster, one CPU job does all of this and compares the 4-bit model with the full one, and a second job times the page on two cores:

```bash
scripts/run_job.sh setup_envs -- demo
make contracts-demo-score RUN_NAME=contracts_sft
make contracts-demo-time RUN_NAME=contracts_sft
```

The files are then in `contracts-demo/<run>` of the storage root. The score uses the library, the windows, and the prompts of the page, and reads every contract to the end. Several copies of the model share the cores. A stopped job continues with the same command, and answers that an earlier version saved without token probabilities get them without being asked again. The processor needs AVX2. The times go to `results/contracts_demo_time.json`, and the page and the main README state them.

## Run it

```bash
make contracts-demo
```

`BUNDLE=<folder or URL>` selects other files. `CONTRACTS_DEMO_THREADS` sets the CPU threads; the default is in `configs/contracts/demo.yaml`.

## Host it for free

[Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud) runs an app from a public GitHub repository without payment. Its documentation names at most two cores and 2.7 GB of memory. An app sleeps after 12 hours without a visitor and has to load the model again when it wakes up.

1. Upload both files to a place that serves them by name, for example a public model repository on the Hugging Face Hub: `hf upload <owner>/<name> .cache/contracts-demo .`
2. Create an app from this repository with `demo/clause_finder.py` as its main file, and choose Python 3.11 in the advanced settings.
3. Add the secret `CONTRACTS_DEMO_BUNDLE = "https://huggingface.co/<owner>/<name>/resolve/main"` in the same place.

`demo/requirements.txt` is exported from `uv.lock` with `make contracts-demo-requirements`.

## How it works

- The page shows a finished example while the model loads in the background, which takes a minute or two after the host was asleep.
- The contract is cut into the windows of the evaluation, and every question is asked about every window with the same prompt. A quote counts only when it is in the window word for word, apart from white space.
- Questions about one window share its reading, so another question costs little. By default only the common clause types are asked. A type that nobody asked for is listed as not checked.
- When the model is loaded, the page measures how fast its host reads and writes. That gives the time that it announces before a search, and the limit: it reads as many windows as fit in `max_minutes` with the common clause types, at most `max_parts` (`configs/contracts/demo.yaml`). It says before and after a search how much of a contract that is. The time assumes answers of average length; for the short sample, the build measures them.
- Clauses appear as they are found, with the time that is left. "Cancel", any other click, or closing the page ends a search, and what it found stays. Searches of several visitors take turns by window.
- A quote is marked only when the model is sure enough of it. A confidence model turns the token probabilities of an answer into the probability that it is right, and below the threshold the quote is dropped, as in a release. Both are fitted on the validation answers of the 4-bit model. A clause type with dropped quotes only is listed as "not sure" (D-059 in `DECISIONS.md`).
- The examples are validation contracts, one for each of three contract types. The rule that picked them looks at their length and at the number of marked clauses, and not at the answers of the model.
- The short sample, `demo/sample_contract.txt`, was written for the page. Its names and terms are invented.

## Data and license

The example contracts and the clause definitions are from CUAD v1 by The Atticus Project, under CC BY 4.0. They are part of `bundle.json` and not of this repository. An uploaded contract stays in the memory of the host while the page is open and is not stored.
