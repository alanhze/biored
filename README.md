# BioRED relation extraction: a fine-tuned small model vs. frontier LLMs

This project extracts relations between genes, diseases, chemicals and variants in PubMed abstracts, and compares a fine-tuned BiomedBERT-base encoder with Claude Haiku, Sonnet and Opus 5.5 and a QLoRA-tuned Qwen3.5-2B on the 400-abstract BioCreative VIII (BC8) BioRED test set. The encoder, served as an int8 ONNX model on one vCPU, scores 0.438 pair+type F1 against 0.461 for Claude Haiku 5.5 (difference not significant, p = 0.09) at 24 times lower cost per abstract. Claude Sonnet 5.5 scores 0.092 higher, a significant gap, at 311 times the encoder's cost.

## Results

Pair+type F1 on the BC8 test set: 400 abstracts, 6,035 scored gold relations. A prediction counts only if both the entity pair and the relation type match gold. Bold rows are the systems in the three comparisons fixed before testing.

| Model | Pair+type F1 [95% CI] | Cost per 1,000 abstracts | Invalid outputs | Median latency |
|---|---|---|---|---|
| Co-occurrence baseline | 0.243 [0.215, 0.269] | – | 0% | – |
| **BiomedBERT int8, served (seed 21)** | 0.438 [0.417, 0.460] | $0.0294 | 0% | 1.0 s |
| Qwen3.5-2B QLoRA (not served) | 0.333 [0.309, 0.357] | 23.0 T4 GPU-seconds per abstract | 8.0% | – |
| Claude Haiku 5.5, thinking off | 0.431 [0.405, 0.455] | $0.49 | 0.2% | 2.6 s |
| **Claude Haiku 5.5, thinking on** | 0.461 [0.437, 0.486] | $0.72 | 1.2% | 7.2 s |
| **Claude Sonnet 5.5, thinking off** | 0.530 [0.503, 0.556] | $9.13 | 0.0% | 3.9 s |
| **Claude Opus 5.5, effort medium** | 0.524 [0.493, 0.555] | $18.64 | 16.8% | 6.0 s |

Comparisons fixed before testing (paired bootstrap over abstracts, 10,000 resamples; the 98.33% interval is the Bonferroni correction for three comparisons):

| Encoder minus | Difference | 95% CI | 98.33% CI | p |
|---|---|---|---|---|
| Claude Haiku 5.5, thinking on | −0.023 | [−0.050, +0.003] | [−0.055, +0.010] | 0.087 |
| Claude Sonnet 5.5, thinking off | −0.092 | [−0.121, −0.062] | [−0.127, −0.057] | < 0.001 |
| Claude Opus 5.5, effort medium | −0.086 | [−0.118, −0.053] | [−0.124, −0.047] | < 0.001 |

Sources: both tables are copied from [`results/tables/test_results.md`](results/tables/test_results.md), which `scripts/build_table.py` generates from `results/runs/test_scores.json` (F1, intervals, p-values), `results/runs/cost_test.json` (cost), the `results/runs/frontier_test_*.json` and `qlora_test_r2b_s13.json` run records (invalid outputs) and `results/runs/latency_*.json` (latency). Running `python scripts/build_table.py` regenerates that file from the committed records without any data; only the commit stamp in its first line changes. It also has macro-F1, novelty F1, p95 latency, other Claude cost setups and the three fp32 encoder seeds.

How to read the columns:

- **Cost.** For Claude, each model's cheapest setup (Message Batches API with prompt caching), priced from the token counts the API returned, with prices checked on 2026-12-04. For the encoder, Cloud Run request-based billing at 1 vCPU and 2 GiB, using the 1.0 billable seconds per request measured in the latency run. The QLoRA model is not deployed, so its cost is GPU time.
- **Invalid outputs.** The share of abstracts with no usable answer (a refusal, or output that was cut off or did not parse). These abstracts count as zero predictions; they are not dropped.
- **Median latency.** Client round trip, one request at a time from a GitHub Codespace in Virginia: 100 calls per Claude arm on 2026-12-06, and all 400 test abstracts after 20 warm-up requests for the encoder on 2026-12-08.
- **p < 0.001** means none of the 10,000 resampled differences reached zero (the file records p = 0.0).
- **Claude settings** (`configs/frontier_arms.yaml`). "Thinking off" is `thinking: disabled` for Haiku and `thinking: between_tools` for Sonnet; "thinking on" is adaptive thinking. Opus is run at effort levels instead. The Haiku and Sonnet arms all use effort medium.

### What the results show

- **The encoder matches Haiku but not Sonnet or Opus.** It is 0.023 below Haiku with thinking, and the 95% interval includes zero. The gaps to Sonnet (0.092) and Opus (0.086) stay significant after the Bonferroni correction (`results/runs/test_scores.json`).
- **The cost gap depends on the tier:** 24 times cheaper than Haiku with thinking, 311 times cheaper than Sonnet and 634 times cheaper than Opus (`x_encoder_batch_cache` in `results/runs/cost_test.json`).
- **The encoder's weakness is precision, not recall.** It finds slightly more gold relations than Sonnet (2,965 against 2,918 true positives) but makes 2.2 times as many false positives (4,550 against 2,063). Precision is 0.39 against 0.59 at similar recall (0.49 against 0.48). Counts are in `results/runs/test_scorer_agreement.json`, precision and recall in `results/runs/test_scores.json`.
- **Claude does better on rare relation types.** The encoder's macro-F1 is 0.348, against 0.465 to 0.552 for the three Claude arms in the comparisons (`results/runs/test_scores.json`, which also has F1 per relation type).
- **int8 quantization costs little.** The ONNX model shrinks from 424.7 MB to 106.9 MB, dev F1 drops by 0.0014 (`results/runs/onnx_check_encoder_dev_base_nk0.25_s21.json`), and test F1 is 0.005 below the same seed in fp32, 0.4376 against 0.4425 (`results/runs/test_scores.json`).
- **The served seed was not picked on test.** Seed 21 was chosen as the median of three seeds on dev. On test it is the lowest of the three in fp32 (0.4425, against 0.4598 and 0.4552); the three average 0.453 ± 0.009 (`results/runs/test_scores.json`, EVAL.md).
- **Opus refused 67 of 400 test abstracts** (`results/runs/frontier_test_opus-med.json`). On dev it refused 5 to 6 of 100, all on biology-safety grounds (PROMPT_LOG.md). The protocol fixed before testing scores a refusal as zero predictions and uses no fallback model, so the refusals lower Opus's score.
- **The small generative model does worse than the small classifier.** The QLoRA-tuned Qwen3.5-2B scores 0.333, fails on 8% of abstracts and needs 23.0 T4 GPU-seconds per abstract. On dev its main failure was relation typing, not pair finding: in round 1, pair F1 was 0.522 but pair+type F1 only 0.294 (`results/runs/qlora_dev_base_s13.json`). Ordering each training answer by where its pair first appears in the abstract, instead of by relation type, raised dev pair+type F1 from 0.319 to 0.432 at the same epoch and step count (`results/runs/qlora_dev_r2a_s13.json`, `qlora_dev_r2b_s13.json`).
- **Exploratory, not among the fixed comparisons:** Sonnet without thinking scores about the same as Opus (0.530 against 0.524) at half the price, and thinking adds 0.030 for Haiku (0.431 to 0.461).

## Methodology

- **Task.** Each system gets a PubMed abstract with its gold entity mentions and lists every related entity pair, the relation type (8 types) and whether the relation is a new finding of the study (novelty). Scoring uses the BC8 BioRED Subtask 1 metrics; the primary metric is micro-F1 over entity pair plus relation type.
- **Splits** ([DATA_CARD.md](DATA_CARD.md)). Train is the original BioRED train and dev sets (500 abstracts), dev is the original BioRED test set (100 abstracts), and test is the 400-abstract BC8 test set. No PMID appears in more than one split.
- **Dev for choices, test once.** Every model choice was made on dev. Test predictions were written once per system with their SHA-256 recorded, and one script (`scripts/score_test.py`) scored all systems together. The protocol is in [EVAL.md](EVAL.md#test-protocol-fixed-before-any-test-run-tag-test-protocol), at git tag `test-protocol`. The runners refuse to overwrite an existing test prediction file.
- **Frozen Claude prompts.** The prompt went through five versions on dev ([PROMPT_LOG.md](PROMPT_LOG.md)); version 4 was kept and frozen at git tag `frontier-freeze`. Before sending anything, the test runner recomputes each arm's prompt hash and checks that the frozen files are unchanged since the tag (`scripts/run_frontier_test.py`; `scripts/check_freeze.py` runs the same checks on their own).
- **Claude setup.** The system prompt paraphrases the official annotation guideline, with labelling rules for each entity-type pair. Each request adds three worked examples from train, chosen as the abstracts with the most similar mix of entity types, and answers are constrained to a JSON schema (`src/biored/frontier/prompt.py`).
- **Arms.** Haiku, Sonnet and Opus were each run at two settings on dev. The best dev arm in each tier became that tier's arm in the fixed comparisons, and four arms were run on test. Sonnet with thinking and Opus at low effort were not run on test, for cost. The commit that removed them from `configs/test_systems.yaml` (a5d390a) came after the other systems' test predictions were written and before test scores were first committed (ee15049).
- **Statistics.** Paired bootstrap over abstracts, 10,000 resamples, seed 0, with 95% intervals and 98.33% Bonferroni intervals for the three fixed comparisons (`biored.eval.bootstrap`). Everything else is labelled exploratory.
- **Scorer.** `biored.eval` implements the BC8 metrics and was checked against NCBI's official script, `run_biored_eval.py`. On dev the two give identical TP/FP/FN at all four metric levels on 16 prediction sets: 11 controlled perturbations of gold, both baseline variants and the three QLoRA dev runs (`results/runs/scorer_agreement.json`). On test the official script crashes on 13 gold relations whose IDs no mention carries; with those removed, the two give identical counts for all ten systems (`results/runs/test_scorer_agreement.json`). Reported scores use the full gold. 17 test relations cannot be predicted by any pair-based model, so test recall cannot exceed 0.9972 ([DATA_CARD.md §5.2](DATA_CARD.md#52-loader-checks-phase-2-and-scored-relations-phase-3)).

## Design decisions

- **One forward pass per abstract, all pairs scored from it** (`src/biored/models/encoder.py`). Each entity mention is wrapped in typed marker tokens such as `[GENE] insulin [/GENE]`, the abstract is encoded once, and every candidate pair is classified from the pooled marker states of its two entities. This keeps CPU serving to one forward pass per request, however many pairs an abstract has. The cost is a 512-token input limit (`configs/encoder.yaml`): 24% of test abstracts are truncated and 1.8% of reachable test relations are lost (`results/runs/encoder_test_base_nk0.25_s21.json`).
- **Pair representation.** An entity's vector is the logsumexp over its marker positions, and a pair is scored from `a+b`, `a*b`, `|a−b|` and the `[CLS]` vector. These features are symmetric, so a pair gets the same score in either order, which fits the scorer's treatment of a relation as an unordered ID pair.
- **Candidate pairs from train.** A candidate is any pair of two entities whose type pair carries at least one train relation. On dev this candidate set covers every pair the BC8 metric scores (EVAL.md, "Scorer").
- **Negatives and threshold tuned on dev.** Each epoch keeps a fresh random 25% of the unrelated pairs. That share was chosen on dev, where 0.25, 0.5 and 1.0 came within about one point of each other (EVAL.md). A relation is predicted when its best type beats "None" by a margin, also chosen on dev (`configs/encoder.yaml`).
- **int8 ONNX without torch, on a small Cloud Run instance.** The served model is the fp32 checkpoint exported to ONNX and quantized to dynamic int8 weights (`serving/export_onnx.py`). The API (`serving/app.py`) runs it with ONNX Runtime and the `tokenizers` library, with no torch in the image, on Cloud Run with 1 vCPU, 2 GiB, concurrency 1 and zero minimum instances. A cold start takes 9.2 s at the median and 10.6 s at worst over 5 tries (`results/runs/cold_start_encoder_int8.json`).
- **The API is checked against the training code.** `serving/check_onnx.py` runs the API's own code path on dev: with the fp32 ONNX model it reproduces the recorded dev F1 exactly, with 0 of 100 abstracts differing from PyTorch (`results/runs/onnx_check_encoder_dev_base_nk0.25_s21.json`).
- **Conservative cost comparison.** Claude is priced at its cheapest setup (batch plus caching), so the reported cost gap is the smallest one.
- **QLoRA answers ordered by text position.** The QLoRA model writes the same JSON answer as Claude. Ordering the target relations by where each pair first appears makes every relation's type its own decision instead of following from its block in a type-sorted list (`src/biored/models/qlora.py`). On dev this raised pair+type F1 by 11 points over type order at the same budget, with similar pair F1 (EVAL.md, QLoRA round 2). The model gets a short task card instead of the frozen Claude prompt: it learns the labels from 500 answers, the encoder gets no guideline text either, and the long guideline would be paid on every training pass and generation (EVAL.md). Qwen3.5-2B was chosen over Qwen3-1.7B by a smoke-test rule fixed beforehand.

## Install and run

Python 3.11 or later (`pyproject.toml`); the serving image uses Python 3.12.

```bash
pip install -e ".[dev]"        # data loading, scorer, tests
pip install -e ".[serve]"      # the API
pip install -e ".[frontier]"   # Claude runs; set ANTHROPIC_API_KEY
pip install -e ".[train]"      # encoder and QLoRA training, ONNX export (GPU machine)
pytest -q tests
```

The test suite needs no data, GPU or API key. With only the `dev` extra, 36 tests pass and 2 skip (one needs torch, one the official BC8 script); with torch installed, 39 pass and 1 skips. Pass the `tests` folder explicitly: some scripts end in `_test.py`, so a bare `pytest` tries to collect them.

Docstrings refer to the project's phases: 1 data inventory, 2 loader, 3 scorer, 4 baseline, 5 Claude prompts, 6 encoder, 7 QLoRA, 8 test runs, 10 serving.

### Data

The abstract text belongs to the publishers, so no data is in this repository; only PMIDs, offsets, labels, predictions and metrics are. To get it:

1. Download the files listed in [DATA_CARD.md §1](DATA_CARD.md#1-sources) from NCBI's FTP server (BioRED: https://ftp.ncbi.nlm.nih.gov/pub/lu/BioRED/; BC8 track: https://ftp.ncbi.nlm.nih.gov/pub/lu/BC8-BioRED-track/; BioREDirect: https://ftp.ncbi.nlm.nih.gov/pub/lu/BioREDirect/) and check their SHA-256 sums against the data card.
2. Copy four PubTator files into `data/kaggle/` (git-ignored) under the names in `configs/data.yaml`, or pass `--root DIR` to the scripts:

   | Split | File name | Source |
   |---|---|---|
   | train | `biored_train.pubtator` | `BioRED/Train.PubTator` in BIORED.zip |
   | train | `biored_dev_orig.pubtator` | `BioRED/Dev.PubTator` in BIORED.zip |
   | dev | `biored_test_orig.pubtator` | `BioRED/Test.PubTator` in BIORED.zip |
   | test | `bc8_test.pubtator` | `bioredirect/bioredirect_bc8_test.pubtator` in the BioREDirect datasets.zip |

   The test file comes from BioREDirect because no file in the official BC8 releases has gold relations for the 400 test abstracts ([DATA_CARD.md §2](DATA_CARD.md#2-splits)).
3. Run `python scripts/check_data.py`. It fails if any count differs from the data card.

### Training (dev only)

```bash
python scripts/run_baseline.py                                               # co-occurrence baseline
python scripts/train_encoder.py --config configs/encoder.yaml --seed 21      # also 13 and 42; GPU
python scripts/qlora_smoke.py --model Qwen/Qwen3.5-2B                        # model choice
python scripts/train_qlora.py --config configs/qlora_r2b.yaml --seed 13      # Kaggle T4
python scripts/eval_qlora.py --run qlora_r2b_s13                             # checkpoint chosen on dev
python scripts/run_frontier.py --arm haiku-off --prompt configs/prompt_v4.md --k 3   # Claude, dev
```

On Kaggle, add `--root /kaggle/input/<dataset>` and an output folder (`--out` for the training scripts, `--ckpt-root` for the QLoRA evaluation and test scripts). Each script's docstring has its full options. The encoder writes its weights to `artifacts/encoder_dev_base_nk0.25_s<seed>/`. The trained weights are not in this repository.

### Evaluation (test, once)

```bash
python scripts/check_freeze.py
python scripts/run_baseline_test.py
python scripts/predict_encoder_test.py --weights artifacts \
    encoder_dev_base_nk0.25_s13 encoder_dev_base_nk0.25_s21 encoder_dev_base_nk0.25_s42
python scripts/predict_qlora_test.py --run qlora_r2b_s13 --ckpt-root <checkpoint folder>
python scripts/run_frontier_test.py --arm haiku-on             # and haiku-off, sonnet-off, opus-med
python scripts/make_payloads.py                                 # one API request per test abstract
python bench/latency_encoder.py --url $URL --place "<where>"    # also the served model's test predictions
python bench/latency_claude.py --arm haiku-on --place "<where>"
python bench/cold_start.py --url $URL
python bench/cost.py
python scripts/score_test.py                                    # scores every system once
python scripts/check_test_official.py                           # compares counts with the official script
python scripts/build_table.py                                   # writes results/tables/test_results.md
```

Each encoder seed must first reproduce its recorded dev F1 before it predicts test. The prediction files for this repo's results are already committed, so the runners will refuse to write them again.

### API

Build the serving bundle from a trained encoder, check it on dev, and run it locally:

```bash
python serving/export_onnx.py --run encoder_dev_base_nk0.25_s21   # writes artifacts/serve/
python serving/check_onnx.py                                       # ONNX vs. PyTorch, and the API path on dev
BIORED_ART=artifacts/serve uvicorn app:app --app-dir serving --port 8080
```

Or with Docker, from the repository root (the image copies `artifacts/serve/`, so export first):

```bash
docker build -f serving/Dockerfile -t biored-api .
docker run --rm -p 8080:8080 biored-api
python serving/check_live.py --url http://localhost:8080   # same answer as the in-process int8 model
```

The deployed service ran on Cloud Run with 1 vCPU, 2 GiB, concurrency 1 and zero minimum instances; the cost and cold-start scripts assume these settings.

### Example request

The API takes an abstract and its entity mentions as character offsets, and returns the predicted relations with the probability of the predicted type. The text and IDs below are made up:

```bash
curl -s -X POST https://biored-extractor-badpe4yipa-uc.a.run.app/extract \
  -H 'Content-Type: application/json' \
  -d '{"text": "Drugx lowers geneA in fooitis.",
       "entities": [
         {"id": "C1", "type": "ChemicalEntity",             "mentions": [{"start": 0,  "end": 5}]},
         {"id": "G1", "type": "GeneOrGeneProduct",          "mentions": [{"start": 13, "end": 18}]},
         {"id": "D1", "type": "DiseaseOrPhenotypicFeature", "mentions": [{"start": 22, "end": 29}]}]}'
```

Response from the deployed service on 2026-12-10 (illustrative only; this is not a benchmark result):

```json
{"relations": [
  {"entity1_id": "C1", "entity2_id": "D1", "type": "Negative_Correlation", "novel": "Novel", "score": 0.6679722666740417},
  {"entity1_id": "C1", "entity2_id": "G1", "type": "Negative_Correlation", "novel": "Novel", "score": 0.6675949692726135}]}
```

`GET /health` returns the training run the bundle came from. The service scales to zero, so the first request after it has been idle takes about 9 to 11 seconds.

## Limitations

- **Possible contamination.** The test abstracts have been public on PubMed for years, and the BC8 gold labels have been public since the BioREDirect release (January 2025). Claude may have seen the text, and possibly the labels, during pretraining, so its scores may overstate performance on new literature. The encoder was fine-tuned only on the 500 training abstracts, but its BiomedBERT base was pretrained on PubMed text and may include some of the older test abstracts, though not their labels ([DATA_CARD.md §7](DATA_CARD.md#7-contamination)).
- **Small test set.** With 400 abstracts the 95% intervals are 4 to 6 points wide (`results/runs/test_scores.json`). The test set has no Drug_Interaction relations, so test macro-F1 averages 7 types.
- **Not every test abstract is newer than the training data.** 148 of the 400 test PMIDs are below 36,000,000 (reached around September 2022), and 14 fall inside the training period. No document appears in two splits ([DATA_CARD.md §4](DATA_CARD.md#4-time-range)).
- **Gold entities are given.** Every system receives gold entity mentions, so these scores do not include entity recognition errors.
- **Truncation.** The encoder reads at most 512 tokens, which truncates 24% of test abstracts (see Design decisions).
- **Claude sampling noise.** Requests use the default sampling settings, so answers vary between runs. Two dev runs of the frozen prompt on Haiku scored 0.507 and 0.493 (`results/runs/frontier_dev_haiku-off_5abbdf9d028e_rep0.json`, `_rep1.json`). Each arm was run once on test.
- **Latency was measured from one place on one day per system** (a Codespace in Virginia; Claude on 2026-12-06, the encoder on 2026-12-08), and API latency varies with load. Prices were checked on 2026-12-04.
- **The QLoRA result is a single seed**, and its checkpoint was the best of 11 on dev, so its dev score is likely slightly optimistic (EVAL.md).

## Repository layout

```
src/biored/
  data.py          PubTator and BioC XML loaders, candidate pairs
  eval.py          BC8 metrics, paired bootstrap, prediction files
  official.py      wrapper for NCBI's official BC8 scorer (not redistributed)
  features.py      entity markers, shared by training and serving (no torch)
  models/          baseline.py, encoder.py, qlora.py
  frontier/        prompt.py (Claude requests and parsing), freeze.py (freeze checks)
  cost.py          cost from API token counts and Cloud Run billing
  testrun.py       shared helpers for the one-time test runs
  track.py         run records (results/runs/*.json and MLflow)
configs/           data splits, model settings, Claude prompts v1-v5, frozen arms, test systems
scripts/           data checks, training, test runs, scoring, table generation
bench/             cost, Claude and encoder latency, cold start
serving/           ONNX export and checks, FastAPI app, Dockerfile
results/
  runs/            one JSON record per run (config, commit, metrics)
  preds/           predictions as IDs and labels, one JSON line per relation
  usage/           per-request token usage and latency
  tables/          generated results tables
tests/             pytest suite (no data, GPU or API key needed)
```

Further documentation: [EVAL.md](EVAL.md) (protocol, scorer checks and every dev decision), [DATA_CARD.md](DATA_CARD.md) (sources and checksums, splits, label distributions, quirks, license, contamination) and [PROMPT_LOG.md](PROMPT_LOG.md) (every Claude prompt iteration on dev).

## Data and license

NCBI's annotations are U.S. government work; the abstract text belongs to the publishers. This repository publishes only PMIDs, offsets, labels, predictions and metrics. If you use these results, cite the data sources:

- Luo L, Lai P-T, Wei C-H, Arighi CN, Lu Z. *BioRED: a rich biomedical relation extraction dataset.* Briefings in Bioinformatics, 2022.
- The BioCreative VIII BioRED track (NCBI): https://ftp.ncbi.nlm.nih.gov/pub/lu/BC8-BioRED-track/
