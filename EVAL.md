# Evaluation protocol

## Metrics
BC8 BioRED Subtask 1 metrics, micro-F1 = 2TP / (2TP + FP + FN), summed over all documents.
A relation is an unordered entity-ID pair; "None" is never a prediction.

| Level | Match requires | Role |
|---|---|---|
| pair | ID pair | context |
| pair + type | pair and relation type | **primary metric** |
| pair + novelty | pair and Novel/No | EVAL.md only |
| pair + type + novelty | all three | novelty column |
| macro-F1 | pair+type F1 per relation type, averaged over types present in the scored gold | macro column |

Macro-F1 averages 8 types on dev and 7 on test (no Drug_Interaction), so dev and test macro values are not comparable. Dev macro-F1 swings on single relations (Conversion n=1, Drug_Interaction n=2); do not tune on it.

## Scorer
`biored.eval` (check scorer) matches NCBI's `run_biored_eval.py` from `biored_re_source_code.tar`
on the BC8 FTP folder (SHA-256 74d71f00df3faf63d82418784f6f8a8543fb321df442237f3074ac584cc33021,
not redistributed). Like the official script it skips Disease–Disease, Gene–Variant and
Gene–OrganismTaxon relations in gold and predictions.

Agreement on dev (100 docs, 1,163 gold relations): identical TP/FP/FN at all four levels on
13 prediction sets. These are 11 controlled perturbations of the gold and both Phase 4 baseline
variants, read from their JSON-lines files (`scripts/check_scorers.py --pred-jsonl`,
`results/runs/scorer_agreement.json`). `score(gold, gold)` = 1.0 for all 21 metrics.

The no-filter baseline has the same pair-level counts as the every-BC8-candidate-pair set
(TP/FP/FN 1,163 / 5,884 / 0). This confirms that the project's candidate pairs and the pairs
BC8 scores are the same set once Gene–Variant is excluded.

## Predictions
Every system's predictions are stored in `results/preds/<run>.jsonl`, one line per relation
with `pmid`, `e1`, `e2`, `type` and `novel` (IDs and labels only, committed). Both scorers and
the bootstrap read these files. A PMID with no lines has no predictions.

## Test scoring
The official script cannot read the test gold (direction lines, relation IDs with no mention),
so test scores come from `biored.eval`. It scores 6,035 gold relations; the 17 that no
pair-based model can predict count as false negatives (recall ceiling 0.9972).
Final test predictions are also submitted to the BC8 post-task CodaLab Test phase as an
external check; both numbers are reported.

All predictions pass `validate_preds()` before scoring. Test is scored once per final system,
after models and prompts are frozen.

## Uncertainty
Paired bootstrap over abstracts: 10,000 resamples, seed 0, 95% percentile intervals.
Models are compared on the same resampled abstracts.

## Headline comparisons (fixed before any test results)
Primary metric on test, paired bootstrap:
1. Best encoder (chosen on dev) vs Claude Haiku
2. Best encoder vs Claude Sonnet
3. Best encoder vs Claude Opus

Three comparisons: report 98.3% intervals (Bonferroni) alongside the 95% ones.
Everything else is exploratory, including Qwen, thinking settings, per-type F1, the
learning curve, the PMID < 36,000,000 vs ≥ 36,000,000 contamination split, and the
baseline variant choice below.

## Baseline (Phase 4)
`biored.models.baseline.CooccurrenceBaseline` (`scripts/run_baseline.py`). It predicts every
candidate pair with the relation type and novelty most common in train for that entity-type
pair. The train majority labels are:
- Chemical–Disease: Positive_Correlation
- Chemical–Chemical: Negative_Correlation
- all other pairs: Association
- novelty: Novel for every pair.

The same-sentence variant keeps only pairs whose entities have mentions in a shared sentence.
It uses a rough regex splitter, and the title counts as one sentence.

Dev results (pair + type unless noted):

| Variant | Predictions | P | R | F1 | 95% CI | Pair F1 | Type+novelty F1 | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| all candidate pairs | 7,591 | 0.102 | 0.618 | 0.1752 | [0.1395, 0.2163] | 0.2833 | 0.1306 | 0.0603 |
| **same sentence (chosen)** | 2,991 | 0.212 | 0.493 | **0.2967** | [0.2501, 0.3497] | 0.4858 | 0.2108 | 0.0989 |

Same-sentence minus all-pairs: +0.1216, paired 95% CI [+0.0825, +0.1570]. None of the
10,000 resamples had a difference ≤ 0. The chosen variant is frozen in
`configs/baseline.yaml` (`same_sentence_only: true`). It is the floor every model must beat
and is scored on test once, alongside the final systems.

Reading the numbers:
- **Cross-sentence relations are common.** The same-sentence filter drops 61% of predictions
  but only 225 of 1,163 gold pairs: pair recall falls from 1.000 to 0.807. About 19% of dev
  gold relations therefore have no sentence where both entities appear (by this splitter).
  These are relations a sentence-level model cannot find.
- **Majority types add a little.** They add +0.020 pair+type F1 over labelling every pair
  Association (0.175 vs 0.155; 719 vs 635 true positives). All of the gain comes from the
  Chemical–Disease and Chemical–Chemical rules.
- **Macro-F1 is low by construction.** The baseline only ever predicts three of the eight
  types.
- **Novelty is constant.** The baseline predicts Novel everywhere, so its pair+novelty true
  positives are exactly the Novel gold pairs it reaches.

## Dev-set precision
A near-trivial predictor (every candidate pair = Association/Novel) gets dev pair+type F1 0.155,
95% CI [0.121, 0.193]. The baseline CIs are 0.077 and 0.100 wide. With 100 abstracts, dev
differences of a few points are not evidence; use dev for choosing, test for claims.

## Encoder (Phase 6)
`biored.models.encoder.DocRE` (`scripts/train_encoder.py`, `configs/encoder.yaml`): BiomedBERT-base
(`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`), typed entity markers, one pass
per abstract (max 512 tokens), pair vectors from logsumexp-pooled entity markers, a 9-way type head
and a novelty head. 10 epochs, batch 4 abstracts, learning rate 3e-5 (encoder) / 1e-4 (heads),
novelty loss weight 0.5, fp16 on a Kaggle T4. Trained on train only; all choices made on dev.

**neg_keep** (share of None pairs kept per epoch), seed 13, dev:

| neg_keep | Pair+type F1 | Pair F1 |
|---|---|---|
| **0.25 (chosen)** | **0.4647** | 0.6291 |
| 0.5 | 0.4542 | 0.6261 |
| 1.0 | 0.4545 | 0.6252 |

The three are within about 1 point, which is within noise on 100 abstracts; 0.25 is taken as the highest.

**Seeds**, neg_keep 0.25, dev. Each seed keeps its best epoch by pair+type F1 and its own
none_margin from a dev sweep over -0.8..0.4 (step 0.05):

| Seed | Best epoch | none_margin | Pair+type F1 | Pair F1 | Type+novelty F1 | Macro-F1 |
|---|---|---|---|---|---|---|
| 13 | 7 | 0.2 | 0.4647 | 0.6291 | 0.3936 | 0.3885 |
| **21 (headline)** | 9 | -0.2 | **0.4716** | 0.6389 | 0.3906 | 0.3777 |
| 42 | 10 | 0.25 | 0.4749 | 0.6534 | 0.4069 | 0.4548 |
| **Mean ± sd** | | | **0.4704 ± 0.0052** | 0.6404 ± 0.0122 | 0.3970 ± 0.0087 | 0.4070 ± 0.0417 |

The headline seed is the median seed by dev pair+type F1. Its none_margin (-0.2) is stored in
`configs/encoder.yaml`; Phase 10 serves this seed as int8.

**Truncation** (train + dev, 512 tokens after marking): 15.5% of abstracts are truncated and 1.4%
of reachable gold relations are lost. Test truncation is measured in Phase 8.

Reading the numbers:
- **Seeds agree.** The pair+type F1 spread is 1.0 point.
- **Macro-F1 is unstable** (spread ~0.08) because rare types have only 1–9 dev relations.
- **The margin barely matters.** For every seed, F1 varies by about 1 point anywhere between -0.2
  and 0.4. Seed 21's -0.2 is an interior peak: F1 falls steadily below it.
- **Finding pairs is the weaker part.** Type F1 is about 74% of pair F1, a ratio close to published
  pair-classifier models, so most of the gap is in pair detection. Truncation and the single pass per
  abstract are likely causes.
- **Against other systems on dev** (exploratory; dev CIs are about ±4–5 points): well above the
  baseline (0.2967) and below the frozen Claude prompt (Haiku 0.507–0.525, Sonnet 0.538–0.553,
  `PROMPT_LOG.md`). Test decides the headline comparisons.
- Seed 42's best epoch was the last (10). The plan fixes 10 epochs, so more training was not tried.
- Seed 21's dev metrics were recomputed on CPU in full precision during the margin re-sweep
  (`scripts/resweep_margin.py`): pair+type F1 0.4716, against 0.4712 in fp16 on GPU.
- The neg_keep 0.5 and 1.0 runs used the first margin sweep (-0.2..0.4) and were not re-swept.

## QLoRA decoder ablation (Phase 7)

**Model choice (smoke test, Kaggle T4, 3 Dec 2026).** Candidates in preference order, fixed before the
test: Qwen/Qwen3.5-2B, then Qwen/Qwen3-1.7B (reference and fallback), both Apache-2.0. A newer-model search
found nothing else in the 1–2B, Apache/MIT range worth adding. Rule: use the first candidate that loads in
4-bit, runs 20 training steps with finite loss, generates an answer, and is at most 2x slower than
Qwen3-1.7B per training step and per generated token. The 20 steps include the longest train example
(~3,960 tokens), so memory was tested.

| Model | Loads | Trains | Generates | s/step | Warm-up step | Skipped steps | Gen s/token | Peak GB | Slowdown | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3.5-2B | yes | yes | yes | 2.44 | 294 s | 7/20 | 0.111 | 4.3 | 0.89 | **chosen** |
| Qwen/Qwen3-1.7B | yes | yes | yes | 2.94 | 4 s | 1/20 | 0.125 | 5.8 | 1.00 | pass |

s/step excludes the first step; Qwen3.5's first step is a one-time ~5 min kernel compilation for its
linear-attention layers. Skipped steps are fp16 loss-scale overflows (the step is skipped and the scale
halved); Qwen3.5 settled after step 11. The first smoke run (commit b3b9394) counted that warm-up step and
compared generation per abstract with unequal answer lengths, which made Qwen3.5 look 6.3x slower. The
script was fixed and the test rerun (commit 55c1adb); the rule did not change. Records:
`results/runs/qlora_smoke_*.json`.

**Setup.** `biored.models.qlora`, `scripts/train_qlora.py`, `scripts/eval_qlora.py`, `configs/qlora.yaml`
(training commit 01a4885). Qwen3.5-2B in 4-bit NF4 (double quantization, float16 compute); LoRA r=16,
alpha 32, dropout 0.05 on all linear layers (16.8M trainable parameters); 3 epochs, 16 abstracts per
optimizer step (96 steps), learning rate 2e-4 with cosine decay and 5% warmup, fp16, seed 13, one Kaggle
T4. Trained on train only; the epoch was chosen on dev. Training took 51 min with 4.4 GB peak GPU memory;
loss went from 0.142 to 0.056 (averaged over 5-step logging windows).

Input: a short task card (`configs/qlora_system.md`) plus the abstract and entity table in the same format
Claude sees, with no worked examples. Target: the gold JSON, relations sorted by type then ID pair,
self-relations left out. Loss on the answer and its end-of-turn token only. The frozen Claude prompt was not
used: the fine-tune learns the labels from 500 answers, the encoder gets no guideline text either, and the
long guideline would be paid on every training pass and every generation.

Library versions: torch 2.11.0+cu130, transformers 5.25.1, peft 0.22.0, trl 1.19.0, bitsandbytes 0.50.2.

Lengths: 37 of 500 train examples exceed 2,048 tokens, so max_length = 4,096 (longest train example 3,965
tokens; none truncated). max_new_tokens = 6,400, which is 1.5x the longest gold answer in train or dev
(4,110 tokens, one dev abstract), fixed before any dev results.

Training and inference prompts were decoded and compared for train PMID 10491763 and dev PMID 15485686:
identical, both ending `<|im_start|>assistant\n<think>\n\n</think>\n\n`.

**Dev results.** Greedy decoding, adapter merged into a float16 copy of the base, batches of 8.

| Epoch | Pair+type F1 | Pair F1 | Failed docs | Dropped relations | Hit max_new_tokens | GPU-s/abstract |
|---|---|---|---|---|---|---|
| 1 | 0.240 | 0.393 | 30% | 13.1% | 30 | 41.3 |
| 2 | 0.274 | 0.496 | 14% | 11.3% | 14 | 31.7 |
| **3** | **0.294** | **0.522** | **4%** | **12.7%** | **4** | **15.0** |

Best epoch: 3 (checkpoint-96, by dev pair+type F1). At epoch 3: precision 0.318, recall 0.274;
pair+novelty F1 0.440; pair+type+novelty F1 0.241; macro type F1 0.238. Per type: Association 0.350,
Negative_Correlation 0.265, Positive_Correlation 0.170, Comparison 0.600, Conversion 0.400,
Cotreatment 0.118, Bind 0.000, Drug_Interaction 0.000. Predictions: `results/preds/qlora_dev_base_s13.jsonl`
(1,055 relations). Adapters: `artifacts/qlora/qlora_base_s13/` (not committed).

**Official scorer.** `scripts/check_scorers.py` agrees exactly with `biored.eval` on these predictions for
all four metrics (pair+type: 319 true positives, 685 false positives, 844 false negatives; the scorer counts
1,004 of the 1,055 predicted relations). Bootstrap 95% CI for dev pair+type F1: 0.241–0.358
(`results/runs/scorer_agreement.json`).

**Cost column.** 15.0 T4 GPU-seconds per abstract at epoch 3: generation wall time for the 100 dev abstracts
at batch 8, model loading excluded. A batch runs until its longest answer ends, so the three batches that
contained a generation reaching the 6,400-token cap took about 1,000 of the 1,495 s. Answers averaged 762
generated tokens. The model is not deployed, so this is GPU time, not dollars.

**Reading the numbers** (exploratory; dev has 100 abstracts):
- The fine-tuned 2B decoder is well below the other approaches on dev pair+type F1: 0.294 (95% CI
  0.241–0.358), against 0.470 for the encoder (3 seeds, ±0.005) and 0.507–0.553 for the Claude arms with
  the frozen prompt. Both are above the top of the QLoRA interval.
- It finds pairs better than it labels them: pair F1 is 0.522, but adding the type drops it to 0.294. Bind and
  Drug_Interaction are never right, and Positive_Correlation is weak.
- Most failed documents are runaway generations that hit the token cap (30 → 14 → 4 across epochs, the same
  pattern as the failed rate). About 13% of the relations it writes are dropped by the parser (unknown or
  ineligible IDs, repeated pairs, self-pairs).
- F1 was still rising at epoch 3. The epoch count was fixed at 3 before training, so whether more epochs help
  is left open. This is a single seed.

### QLoRA round 2 (fixed before running)

Dev diagnosis of round 1 (scripts/type_check.py): on gold pairs the model found, it gives the right
type to 20% of Positive_Correlation relations (encoder seed 21: 78%, Claude haiku-on: 77%). 151 are
labelled Association, 51 of them Chemical-Disease, where Association is 14% of train relations.
F1 was still rising at epoch 3, after 96 optimizer steps.

Two runs, seed 13, Qwen3.5-2B, everything else as in round 1:
- A (configs/qlora_r2a.yaml): epochs 6, grad_accum 8 (about 4x the optimizer steps).
- B (configs/qlora_r2b.yaml): as A, with each answer ordered by where its pair first appears in
  the abstract instead of by type.
Checkpoints for epochs 3-6 are scored on dev with the round-1 generation settings.
The QLoRA system is the checkpoint with the best dev pair+type F1 across rounds 1 and 2; ties go
to the earlier round, then the earlier epoch. No further rounds. Test is not touched.

| Run | Epochs | Optimizer steps | Answer order | Best epoch | Pair+type F1 | Pair F1 | Positive_Correlation typed right | Dropped | Failed docs | GPU-s/abstract |
|---|---|---|---|---|---|---|---|---|---|---|
| Round 1 | 3 | 96 | type | 3 | 0.294 | 0.522 | 20% | 12.7% | 4% | 15.0 |
| A | 6 | 378 | type | 5 | 0.333 | 0.531 | 40% | 3.7% | 1% | 7.8 |
| B | 6 | 378 | text | 3 | 0.432 | 0.555 | 61% | 12.6% | 2% | 14.0 |

Chosen by the rule: qlora_r2b_s13, checkpoint-189 (epoch 3), dev pair+type F1 0.432
(95% CI 0.387-0.479; round 1: 0.241-0.358). The official scorer agrees exactly on the dev
predictions of all three runs (scorer_agreement.json).

Text order made the difference: at the same epoch and step count, B beats A by 11 points with
similar pair F1, so the gain is in typing. Of found Positive_Correlation pairs, B types 61%
correctly (round 1: 20%; encoder seed 21: 78%), and Chemical-Disease pairs labelled Association
fell from 51 to 19. More steps alone (A) added 2-4 points and halved GPU time per abstract.
B peaked at epoch 3 (epochs 4-6: 0.403-0.424). Pair finding (0.555 against the encoder's 0.639)
is now most of the gap to the encoder; the encoder's 0.472 lies inside B's dev interval.
One seed; the chosen score is the best of 11 dev checkpoints, so it is likely slightly optimistic.

## Test protocol (fixed before any test run; tag test-protocol)

Systems (configs/test_systems.yaml): co-occurrence baseline; BiomedBERT int8 served on Cloud Run
(seed 21, none_margin -0.2); BiomedBERT fp32 seeds 13, 21, 42; Qwen3.5-2B QLoRA (qlora_r2b_s13, checkpoint-189 = epoch 3: QLoRA round 2);
six Claude arms with prompt_v4, k=3 (hashes in configs/frontier_frozen.yaml).

Headline comparisons, resolved: "best encoder" is the served int8 model; each Claude tier is its
arm with the best dev pair+type F1: haiku-on (0.525), sonnet-off (0.553), opus-med (0.550).
Paired bootstrap, 10,000 resamples, seed 0; 95% and 98.33% (Bonferroni, 3) intervals.

Claude runs: Message Batches API, 1-hour cache on the system prompt, a one-request priming batch
first. Items that error, expire or are canceled are resent at most twice. A completed answer is
final: refusals and max_tokens stops are failed documents with zero predictions; no fallback model.

Encoder fp32: each seed must reproduce its recorded dev F1 within 0.002 before it predicts test.
QLoRA: the run and checkpoint chosen by the round-2 rule, with the dev generation settings.

Scoring: every prediction file is written once (SHA-256 recorded). No runner prints a test score.
scripts/score_test.py scores all systems together, once, after every file exists.

Latency: Claude, 100 synchronous calls per arm on the first 100 test PMIDs, no retries, 5-minute
cache, one warm-up call. Encoder: 20 warm-up requests, then all 400 test abstracts, one at a time.
Cold start: 5 requests, each after 20 idle minutes. Place and UTC times are recorded.

Cost: batch + cache is the headline for each arm; sync and no-cache variants are reported too.
Prices checked 2026-12-04 on the Claude pricing page; Cloud Run request-based, Tier 1.

External checks: the official BC8 script on the test gold it can read; CodaLab post-task Test
phase submissions for the four headline systems.

## WIP: Document Phase 8
