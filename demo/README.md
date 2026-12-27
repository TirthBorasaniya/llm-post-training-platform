# Clause finder

A page that reads a contract, marks the clauses it finds in the text, and lists the other clause types as not found. The small model of this repository answers on the CPU of the host, quantized to 4 bits.

It is not legal advice. The model misses clauses and marks wrong passages, and "not found" does not mean that a contract has no such clause. The scores in this repository belong to the model before quantization. The 4-bit model gets a score of its own on the validation contracts, and until that is in the main README, it is not known what quantization costs.

## Build the files

Needs a merged model and no GPU:

```bash
make contracts-demo-build RUN_NAME=contracts_sft CHECKPOINT=<folder of the merged model>
```

The command converts the model to GGUF, quantizes it, answers every question about the example contracts, and writes two files to `.cache/contracts-demo`:

| File | Content |
|---|---|
| `contracts_sft-Q4_K_M.gguf` | the quantized model |
| `bundle.json` | checksum of the model, clause definitions, example contracts, and the saved answers about them |

The converter belongs to the llama.cpp release named in `configs/quantize.yaml`. If it is missing, the command ends with the `git clone` that fetches it. While it works, the folder also holds the model in 16 bits, which is about three times as large.

Build the files again after a change of the prompt or the windows. Saved answers then no longer match, and the page would ask the model about its examples.

On a cluster, one CPU job builds the files and scores the 4-bit model on all validation contracts:

```bash
scripts/run_job.sh setup_envs -- demo
make contracts-demo-score RUN_NAME=contracts_sft
```

The files are then in `contracts-demo/<run>` of the storage root. The score uses the library, the windows, and the prompts of the page, and reads every contract to the end. Several copies of the model share the cores. A stopped job continues with the same command. The processor needs AVX2.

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

- The contract is cut into the windows of the evaluation, and every question is asked about every window with the same prompt. A quote counts only when it is in the window word for word, apart from white space.
- Questions about one window share its reading, so another question costs little. Searches of several visitors take turns by window.
- The common clause types are asked first, because every type costs time on a small host. A type that nobody asked for is listed as not checked.
- A contract is read up to a limit of windows, and the page says how much of it was read.
- The examples are validation contracts, one for each of three contract types. The rule that picked them looks at their length and at the number of marked clauses, and not at the answers of the model.

## Data and license

The example contracts and the clause definitions are from CUAD v1 by The Atticus Project, under CC BY 4.0. They are part of `bundle.json` and not of this repository. An uploaded contract stays in the memory of the host while the page is open and is not stored.
