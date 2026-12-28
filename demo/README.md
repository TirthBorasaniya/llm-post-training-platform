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

The model goes to a public repository on the Hugging Face Hub, and the page runs from a public GitHub repository on [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud). Both are free. The documentation of the second names at most two cores and 2.7 GB of memory for an app. An app sleeps after 12 hours without a visitor, and the first visitor after that wakes it with a button and waits for the model to be loaded again.

1. Upload the folder with the files. The first command signs in. A token that is entered there needs write access:

   ```bash
   uvx hf auth login
   uvx hf repos create <owner>/<name> --public
   uvx hf upload <owner>/<name> .cache/contracts-demo .
   ```

2. On [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click "Create app", and say that you already have an app. Enter this repository, its branch, and `demo/clause_finder.py` as the main file path.
3. Under "Advanced settings", choose Python 3.11, which cannot be changed later, and paste this line into "Secrets":

   ```toml
   CONTRACTS_DEMO_BUNDLE = "https://huggingface.co/<owner>/<name>/resolve/main"
   ```

4. Save and deploy. The example is there as soon as the packages are installed, and a live search works after the download of the model (1 GB).

After an upload of new files, reboot the app from its menu, because it reads the description once per start. To see the log, open "Manage app" at the bottom right.

`demo/requirements.txt` is exported from `uv.lock` with `make contracts-demo-requirements`. The host uses it instead of the files in the root of the repository, because it is next to the page.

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
