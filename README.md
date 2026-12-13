# GuillotineMI

**How reliable is "the model got it right"?** A sampling and mechanistic-interpretability study of five small open
language models on a 30-item English version of the word-association game *La Ghigliottina*.

Given five clue words, the model must produce the one word that connects them all:

```
Clues: gluteus, adjustable, sit, office, kitchen
Answer: chair
```

This repository is **Study 2** and the continuation of *"Idioms, Polysemy, and Lexical Collocations Across AI Models"*
(Bianchini, 2026). Study 1 measured accuracy across many models. Study 2 moves to open-weight models run locally,
where the logits and the internal activations are accessible. That access allows two things Study 1 could not do:
compute the *exact* probability of the solution instead of estimating it from a few samples, and look at what happens
inside the model on its way to the answer.

The work has two parts:

1. **Measurement** (done): is the measurement itself reliable, and how much does the verdict "the model solves it"
   depend on the decoding settings and on the number of samples?
2. **Interpretability** (next): where, layer by layer, does the solution emerge, and which internal features
   accompany it? The activations needed for this are already generated and stored.

---

## Table of contents

- [Main findings so far](#main-findings-so-far)
- [Design in one page](#design-in-one-page)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Running the pipeline](#running-the-pipeline)
- [Reproducing the analyses](#reproducing-the-analyses)
- [Data produced](#data-produced)
- [Design decisions worth knowing](#design-decisions-worth-knowing)
- [Status of the claims](#status-of-the-claims)
- [Limitations](#limitations)
- [Documentation](#documentation)
- [Citation and contact](#citation-and-contact)

---

## Main findings so far

All results come from the 30 evaluation items, five models and the prompt described below. Treat them as a description of
this setup, not as statements about language models in general.

| Finding | What the data show |
|---|---|
| **The sampler is correct.** | The observed frequency of the solution agrees with the analytic probability. The 95% exact (Clopper-Pearson) interval of the observed frequency contains the true probability in 96.9–98.2% of informative cells, which matches what a correct sampler is expected to give (96.9–98.3%). No impossible event occurs (no success where p = 0, no failure where p = 1). |
| **"Accuracy" is not a property of the model.** | The same model, prompt and items give very different accuracies depending on how the result is read. With gemma-2-2b the solution is the first token in 20.2% of draws under pure sampling (T = 1, top_p = 1) and in 47.5% under the best cell of the grid. For gpt2-small the range is 0.5% to 11.0%. |
| **Decoding settings unlock solutions the greedy answer misses.** | When greedy decoding fails, raising the temperature increases the probability of the solution in 119 of 128 model-item pairs. When greedy succeeds, it decreases in 22 of 22. |
| **100 samples per cell miss much of the space.** | A condition is *invisible* at n = 100 when the solution has non-zero probability but would be missed with more than 5% probability. The share of invisible conditions ranges from 21% (gemma-2-2b) to 81% (gpt2-small) (`m3_a3_budget.csv`). |
| **Reachable is not findable.** | With 100,000 draws at T = 1 the solution appears at least once in 29–30 of 30 items for every model, but it is the *most frequent* answer in only 1 to 12 items. More samples make the solution reachable, not more likely to be the majority answer. |

The pre-registered predictions for the 100,000-draw experiment (expected number of items with at least one hit, with
tolerance) were all met.

---

## Design in one page

**Items.** 30 clue sets (`data/guillotine.json`, five clues and one solution each, English), plus 30 *sanitize* items
(`data/guillotine_sanitize.json`): the same solution repeated as five clues, a copy task used as a positive control for the
measurement instrument. The sanitize items are not matched to the originals for difficulty. They are a contrast, not a
baseline.

**Models** (`config/models.yaml`, float32 throughout):

| Model | Role |
|---|---|
| gpt2-xl, gemma-2-2b | primary |
| gpt2-small, gpt2-medium, gpt2-large | scaling series within one family |

**Prompt** (`data/prompt_variants.yaml`, variant `C_fewshot`): an instruction line, three demonstrations that are *not* among
the 30 evaluation items (`data/demo_items.json`, fixed order), then the five clues and `Answer:`. The solution is looked up
as a token **with its leading space** (`" chair"`), because after `Answer:` the model predicts the space attached to the
word. The prompt was chosen on criteria fixed in advance (positive control and low probability mass on junk tokens), not on
accuracy.

**Two experiments**, both on the same items and models:

| | Experiment 1: grid | Experiment 2: depth |
|---|---|---|
| Conditions | 150 (T from 0.1 to 1.5, 15 values; top_p from 0.1 to 1.0, 10 values) plus one greedy condition | one (T = 1, top_p = 1) |
| Draws per item and condition | 100 | 100,000 |
| Items | 30 + 30 sanitize | 30 |
| Total generations | 4,500,300 (5 models × 60 items × 15,001) | 15,000,000 |
| Activations stored | yes, every layer and position | no |
| Purpose | how the verdict depends on the decoding settings | how answers behave as the number of samples grows; check the pre-registered predictions |

**Measures.**

- **M3**: probability of the solution's first token under the exact distribution of a given cell (temperature, then nucleus
  filtering, then renormalisation). Computed analytically from the stored logits; it is written into every row of the
  generation tables.
- **Observed frequency**: share of the draws of a cell whose first token is the solution.
- **pass@K**: the solution appears at least once in K draws (reachability).
- **majority@K**: the solution is the *strictly* most frequent answer in K draws; a tie is not a win (findability).
- **Answer** = first line of the generated text, lower-cased. The first token alone would cut multi-token solutions such as
  *petrichor* to a fragment.
- Also computed: entropy, perplexity (2^H), cross-entropy of the solution (−log₂ p), bits per character. They are analytic
  and refer to the first token only, not to a corpus.

**Unit of analysis.** The item. The cells of the grid are never treated as independent observations: every interval that is
not an exact binomial one comes from a bootstrap that resamples items.

---

## Repository layout

```
guillotineMI/
├── guillomi/                 Python package (the code the scripts and notebooks import)
│   ├── sampling.py             the ONE logit transformation shared by the analytic measure and the sampler
│   ├── generation.py           batched, per-row seeded sampler on a TransformerLens model
│   ├── extraction.py           one forward pass per item: stores every tensor needed later
│   ├── pipeline.py             item-level orchestration, resumable
│   ├── storage.py              atomic writes and "is this unit really complete?" checks
│   ├── checkpoint.py           index of finished work units
│   ├── seed_manager.py         seed = pure function of (master seed, key)
│   ├── items.py, prompts.py    item loading with guards, prompt rendering
│   ├── solution_variants.py    the spellings under which a solution is looked up
│   ├── scoring.py              rank, log-probability, emergence layer, junk mass (numpy only)
│   ├── answers.py              what each model actually answered
│   ├── m3_analysis.py          analyses of experiment 1 (coverage, readings, budget, entropy vs p)
│   ├── k_analysis.py           analyses of experiment 2 (pass@K, majority@K, calibration, entropy)
│   └── k_figures.py            figures of experiment 2
├── scripts/                  numbered steps, run in order (see below)
├── config/
│   ├── models.yaml             model registry (Hugging Face id, width, depth, vocabulary)
│   ├── study2.yaml             configuration of experiment 1
│   └── study2_k100000.yaml     configuration of experiment 2
├── data/                     items, demonstrations, prompt variants, instrument-control sets
├── notebooks/
│   ├── m3_analysis.ipynb       experiment 1
│   └── k_analysis.ipynb        experiment 2
├── tests/                    pytest suite
├── docs/                     design, analysis plan, deviations log, reports (mostly in Italian)
├── outputs/                  generated data and analysis tables (not versioned)
└── pyproject.toml, requirements-lock.txt
```

### Scripts

| Script | What it does |
|---|---|
| `00_sae_hook_check.py` | Prints which hook point each Gemma Scope SAE was trained on, so that the right tensors get stored. |
| `01_token_check.py` | Checks how every solution is tokenized, with and without leading space, in both tokenizers. Needs no GPU. |
| `02_sae_check.py` | Checks that the stored tensors fit the chosen SAEs (reconstruction quality, online vs offline). |
| `03_pilot.py` | Pilot with forward passes only: validates the plumbing and selects the prompt format with criteria fixed in advance. |
| `04_instrument_check.py` | Format-independent check that the readout can see a word the model is certain about (20 trivial completions). |
| `05_phase4_one_item.py` | Engineering test on one item: timing, memory, KV-cache path against full recomputation, batch-layout sensitivity, sampler against the analytic distribution. |
| `06_run_production.py` | The production run: extraction and full sampling for every item. Safe to interrupt and relaunch. |
| `07_verify_production.py` | Verifies the outputs from the files alone: completeness, consistency, cross-file checks. No GPU needed. |

---

## Installation

Tested on Windows with an NVIDIA GPU (16 GB of VRAM); Python 3.11 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
pytest
```

Notes:

- `requirements-lock.txt` pins the full environment (PyTorch 2.11 with CUDA 12.8, TransformerLens 3.5.1, SAELens 6.46.1).
  On Linux or CPU-only machines, adjust the PyTorch line.
- **Gemma is gated** on Hugging Face: accept the licence for `google/gemma-2-2b` and log in with `huggingface-cli login`.
- Model weights are downloaded by Hugging Face on first use. All five models fit in 16 GB in float32
  (gemma-2-2b needs about 10.4 GB for the weights).
- The analyses of experiment 1 and 2 read the Parquet files only: they need neither a GPU nor PyTorch.

---

## Running the pipeline

All commands run from the repository root with the virtual environment active.

**1. Preliminary checks (cheap, run once).**

```powershell
python scripts/01_token_check.py
python scripts/00_sae_hook_check.py
python scripts/04_instrument_check.py
python scripts/03_pilot.py --limit 2        # smoke test, about one minute
```

**2. One-item engineering test before committing hours of compute.**

```powershell
python scripts/05_phase4_one_item.py --model gpt2-xl
python scripts/05_phase4_one_item.py --model gemma-2-2b --c3
```

**3. Experiment 1: the grid.**

```powershell
python scripts/06_run_production.py --models gpt2-xl
python scripts/06_run_production.py --models gemma-2-2b
python scripts/06_run_production.py --models gpt2-small gpt2-medium gpt2-large
```

**4. Experiment 2: 100,000 draws on one cell.**

```powershell
python scripts/06_run_production.py --config config/study2_k100000.yaml --models gpt2-xl gpt2-large gpt2-medium gpt2-small
python scripts/06_run_production.py --config config/study2_k100000.yaml --models gemma-2-2b
```

On the machine used here the runs took roughly 1.5, 2.1, 3.3, 4.9 and 19.5 hours for gpt2-small, medium, large, xl and
gemma-2-2b respectively (experiment 2, about 1.8 to 23 ms per draw).

**5. Verify what was produced.**

```powershell
python scripts/07_verify_production.py
python scripts/07_verify_production.py --models gemma-2-2b --deep    # also scans every activation file for NaN/inf
```

**Interrupting and resuming.** The production script can be stopped at any moment (Ctrl-C, power cut) and relaunched with
the same command. Finished items are skipped, an interrupted item continues from the last saved temperature block, and
nothing half-written is trusted. Use `--limit-items N` for a rehearsal that writes to `outputs_rehearsal/`.

---

## Reproducing the analyses

```powershell
jupyter lab notebooks/m3_analysis.ipynb     # experiment 1; tables in outputs/analysis/m3/
jupyter lab notebooks/k_analysis.ipynb      # experiment 2; tables and figures in outputs/analysis/a7/
```

The notebooks are thin: the logic lives in `guillomi/m3_analysis.py` and `guillomi/k_analysis.py`, which have their own
tests (`tests/test_m3_analysis.py`, `tests/test_k_analysis.py`).

What each analysis answers:

- **Coverage of the sampler (H4)**: how often the exact interval of the observed frequency contains the analytic probability.
- **Readings of "accuracy"**: greedy, pure sampling, mean over the grid, best cell. Per item and per model, with a bootstrap
  over items.
- **Sample budget**: the share of conditions in which n draws would never show the solution, and the n needed to see it
  with 95% probability.
- **Entropy and probability**: Spearman correlation within each item. Both are functions of (T, top_p), so the correlation is
  partly mechanical by construction; it is reported as such.
- **What the models answered**: the most frequent answers per temperature and over the grid, and the frequency and rank of
  the solution as a whole word.
- **K analysis**: items reached and items won as a function of the number of draws, with the pre-registered expectations,
  per-item calibration against Binomial(K, p), distinct answers, entropy estimated from the draws against the analytic
  entropy, draws to the first hit against 1/p.

Two readings of the same draws are used on purpose: the **prefix** (the first K draws, one trajectory per item; the reading
the registered predictions refer to) and the **blocks** (disjoint blocks of K draws; a low-noise estimate of pass@K and
majority@K).

---

## Data produced

Under `outputs/` (git-ignored; the activations alone take about 60 GB for the five models):

| Path | Content |
|---|---|
| `generations/{model}_{variant}_{category}.parquet` | one row per draw: cell, seed, run id, generated tokens (at most 5), first-token flag, analytic probability and entropy of the cell, checksum |
| `activations/{model}/{variant}/{prompt_id}.h5` | one HDF5 file per item: residual stream, attention outputs and heads, MLP outputs and transcoder input at every layer and every position (BOS included), last-position logits, solution log-probabilities, logit-lens ranks |
| `checkpoints/` | index of finished work units |
| `production_summary_*.json` | timing and settings of each run |
| `analysis/m3/`, `analysis/a7/` | tables and figures produced by the notebooks |

Things to keep in mind when using the activations:

- Tensors come from TransformerLens' *processed* model (layer-norm folding, weight centring). They are not identical to raw
  Hugging Face activations; this is recorded in the file attributes.
- Position 0 (BOS) has about 12 times the residual norm of other positions. Analyses of SAE features must exclude it.
- SAEs are applied **offline** to the stored tensors, never during the run.
- Every file records the code version, library versions, dtype, device, master seed, prompt text and tokenization.

---

## Design decisions worth knowing

These are the choices that make results hard to reproduce or easy to misread when changed.

1. **One transformation for both sides of H4.** The analytic probability and the sampler call the same
   `transform_logits`. A disagreement between observed and analytic frequency therefore tests the sampling machinery (seeds,
   multinomial draw, batching), not two separate implementations of temperature and nucleus filtering. The transformation
   itself is pinned by a test against an independent numpy reference. A consequence to keep in mind: the comparison
   cannot detect an error in the logits themselves.
2. **Float64 for the distribution.** Logits are float32, but a float32 softmax over a 256k vocabulary at T = 0.1 loses digits
   that the binomial check would then have to absorb.
3. **Seeds are a pure function of the key.** A seed is derived from `(master seed, key)` with BLAKE2b and is 64 bit. The
   first implementation handed out seeds in the order keys were first seen, so a resumed run got different seeds from a clean
   run; and 32-bit seeds produced about 100 expected collisions over roughly 900,000 draws. Now a resumed run produces the
   same file as an uninterrupted one, and `verify_no_collisions` checks the seeds actually issued.
4. **Per-row generators.** Each draw owns a `torch.Generator`, so its random numbers do not depend on its neighbours. The
   floating-point result of a batched matrix product can still depend on the micro-batch layout; that is measured
   (check C9), not assumed, and `micro_batch` is a recorded setting fixed per model.
5. **First token drawn once per cell.** The prompt is run once per item to fill a key/value cache; the first-token
   distribution is a function of the prompt alone, so all rows of a cell draw from the same vector. Only the following
   tokens need a forward pass per row. A reference "full" mode (recompute the whole sequence at each step) exists to verify
   that the cache path gives the same tokens.
6. **Atomic writes and verified completeness.** Nothing is written under its final name until it is finished; a file is
   trusted only after it has been checked (an HDF5 `complete` flag written last, an exact row count for each Parquet part).
7. **Leading space belongs to the answer token.** The prompt ends right after `Answer:` with no trailing space, and the
   solution is looked up as `" word"` as written in the dataset (`" PC"`, not `" pc"`). Looking up the bare or the
   lower-cased string changes the rank of the right token substantially.
8. **Clopper-Pearson, not Wilson, for the coverage test.** With 100 draws the true coverage of the Wilson interval falls to
   0.90–0.92 for p between 0.001 and 0.01, so a correct sampler would look significantly below 95%. The exact interval
   never falls under its nominal level.
9. **Multi-token solutions.** *petrichor* (both tokenizers) and *mandala* (GPT-2 only) are split in several tokens. The
   first-token measures cover only the first piece; the whole word is measured on the generated text. All 30 items are kept
   and the tables are also reported without these items.
10. **The sanitize control mixes two things.** A model can fail the copy task because the readout is faulty or because the
    few-shot demonstrations teach it that the answer is never one of the clues. Hence the separate instrument control
    (`scripts/04_instrument_check.py`), and the sanitize result is reported but does not decide.

---

## Status of the claims

The study separates what was fixed before looking at the data from what was added afterwards.

- **Confirmatory, pre-registered**: the sampler against the analytic probability (H4); the predicted number of items reached
  in experiment 2.
- **Descriptive**: the different readings of accuracy, the sample budget, the answers given.
- **Exploratory**: entropy against probability; calibration checks; everything derived from recurring answers; the
  per-item observations (for example *petrichor* and *PC*), which were chosen after the fact.

Every deviation from the design is logged with date and reason in `docs/deviazioni.md`; the analysis plan is
`docs/PIANO_ANALISI_M3.md` and nothing in the code is supposed to contradict it.

Not yet done: the hypotheses about internal representations (H2, H3, H5, H6 of the design) that need the activation
analysis and the per-item accuracy of Study 1.

---

## Limitations

- 30 items, one language, one prompt with a fixed order of the demonstrations (the sensitivity to the order and to the
  choice of examples is not tested).
- Small base models, float32; the accuracy is low. The results concern the measurement procedure, not the abilities of
  language models.
- The solutions come from a single author (N = 1), as in Study 1.
- The analytic probability covers the **first token** of the solution, not the exactness of the whole answer.
- The sanitize items are not matched to the originals for difficulty.
- The gpt2-xl files of experiment 1 record a code version (`cee4c349`) taken from a working tree that was not committed,
  and the TransformerLens version is recorded as `unknown` in the file metadata (the environment is pinned in
  `requirements-lock.txt`: 3.5.1).
- Time to first token is **not** measured: sampling is batched and no per-draw timing is stored. Only the throughput
  (ms per draw) and the number of draws up to the first hit are available.
- The intervals over items rely on 30 units; independent intervals are not a test of differences between models, for which a
  paired comparison over items would be needed.

---

## Documentation

All design documents are in `docs/`. Most are written in Italian.

| File | Content |
|---|---|
| `STUDIO2_disegno_decisioni_promemoria.md` | The design: hypotheses, decision log, checks. Read this first. |
| `PIANO_ANALISI_M3.md` | The analysis plan for experiments 1 and 2, fixed before running the analyses, with the results of experiment 2. |
| `deviazioni.md` | Every deviation from the design, with date and reason. |
| `PILOTA_risultati_e_scelte_fase4.md` | Pilot results and the choices made before production. |
| `RIEPILOGO_2026-11-17.md` | Summary of the state of the work on 17 November 2026. |
| `Introduction study guillotine_EN.md` | English introduction to the game and to Study 1. |

---

## Citation and contact

If you use this code or the data, please cite Study 1 and refer to this repository:

> Bianchini, L. A. (2026). *Modismi, polisemia e collocazioni lessicali in vari modelli AI* (English version: *Idioms,
> Polysemy, and Lexical Collocations Across AI Models*).

Repository: <https://github.com/AEONPHYTON/guillotine_mech_int>

Licence: not yet specified. Add a `LICENSE` file before reuse by third parties.

Code, comments and data are in English. The design documents are in Italian and the English version of the reports is
planned.
