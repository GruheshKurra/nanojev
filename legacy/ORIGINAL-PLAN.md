# nanoJev · original plan (historical)

Moved here from [PRD.md](../PRD.md) on 21 December 2026. Nothing in it is current.

<details>
<summary>Historical v0.1 · 26 October 2026 · 150M study and legacy gate definitions</summary>

The following snapshot preserves the earlier working document, including its local edits. It explains legacy references such as C5, E4, Gate C and section 13. Its targets, pricing, status, source notes and release assumptions are historical. Use v0.3 above for all current decisions.

# PRD: nanoJev, a from-scratch 150M System One decision model

Can a 150M-parameter encoder trained from scratch answer several questions at once and give probabilities that match how often it is right?

The [implementation](../README.md) covers pretraining, decision training and evaluation. Start by checking the reference scores in phase 0. The six to eight weeks below are a planning estimate.

**Evidence.** The README records no completed run. The tables below distinguish reference figures and targets from results to be measured. Paid compute and publication require separate approval.

| Decision | Original plan |
|---|---|
| Owner | Karthik |
| Draft | Draft v0.1, 26 Oct 2026 |
| Folder | `Code/NLP/nanoJev/` |
| Language | Python 3.12, PyTorch, Hugging Face `transformers`, uv |
| Compute | RunPod only (H100 for pretraining, L40S/4090 for decision training and evals); never the Mac |
| Length | About 6–8 weeks once started (Section 8); start date open (Section 15, Q1) |
| Milestones | Ship 1: pretrained 150M encoder + control results; Ship 2: decision model, JevBench entry, write-up |

## 1. Summary

**Jev** (TypeSafe AI, early access 15 Sep 2026) is a closed "System One" model. Input is a `state` (text, JSON or a list of strings) plus typed questions:

- `noul`: yes/no;
- `choice`: pick one of an unordered option list;
- `score`: pick a point on an ordered scale.

Output is one calibrated probability distribution per question, all questions answered in one parallel, non-autoregressive pass. TypeSafe says it is transformer-based, trained only on synthetic data with "Reinforcement Learning for Calibrated Decisions" (RLCD). Architecture, weights and paper are unpublished.

Open Jev-style models followed within weeks. These figures come from the authors or third parties. Verify them in phase 0. Accuracy measures correct decisions. Expected calibration error (ECE) measures the gap between confidence and observed accuracy. Lower ECE is better.

| Model | Size | Backbone | typed-decisions acc | ECE |
|---|---|---|---|---|
| Jev 1.13 | closed | unknown | 0.727 / 0.754 (sources disagree) | 0.144–0.164 |
| Laya (typed-decisions ckpt) | 421M | ModernBERT-large | 0.766 | 0.162–0.213 |
| OpenDecider-nano | ~400M | Ettin encoder | 0.796 | 0.092 |
| ProKope-421M-8K | 421M | – | 0.72 | – |
| MiniLM-L6 specialist | 22M | MiniLM | 0.61 | – |

On **JevBench v1.5.4** (904 open + 720 sealed decisions, harmonic composite of Intelligence, Calibration, Speed, Cost; read from the official results JSON on 26 Oct 2026), the Jev-style encoders collapse on the Intelligence axis while their Calibration, Speed and Cost are fine:

| System (v1.5.4) | Size | Intelligence | Calibration | Composite A | Rank |
|---|---|---|---|---|---|
| Jev 1.13.0 | closed | – | – | 72.1 | 3 |
| decider-2b (Mapika) | 2B decoder | 42.3 | 71.5 | 45.1 | 30 |
| GLiNER2 large (Fastino) | encoder | 22.5 | 42.4 | 8.4 | 66 |
| GLiNER2.5 small (Fastino) | 74M encoder | 9.2 | 55.9 | 0.89 | 80 |
| OpenDecision (ModernBERT-large) | 395M encoder | 2.1 | 72.5 | 0.01 | 87 |
| kev 0.5B | 0.5B decoder | 0 | 65.0 | 0 | 92 |
| Laya / Laya typed-decisions | 421M encoder | 0 / 0 | 73.7 / 83.3 | 0 | 93 / 106 |
| openJev Verdict | 151M ModernBERT-base | 0 | 52.2 | 0 | 101 |
| Von | 395M encoder | 0 | 83.5 | 0 | 105 |

The best sub-1B entry is GLiNER2 large (composite 8.4). Every Jev-style encoder trained on a few workflows has Intelligence 0: it is at chance on unseen decision families, and the harmonic composite then goes to 0.

This project builds a **~150M encoder pretrained from scratch**, trains it into a Jev-style decision model, and answers:

> Can a ≤150M encoder, pretrained from zero on an open-data budget, match the ~400M Jev-style models on typed-decisions and become the best sub-1B model on JevBench?

## 2. Why this project

- **It is genuinely from scratch.** Every open Jev-style model so far fine-tunes someone else's backbone. Here the tokenizer choice, the encoder, the pretraining run, the decision heads, the losses and the evals are all built in this repo.
- **It attacks the known gap, not just the leaderboard.** The open problem is generality: small encoders fail on unseen decision types. Phase B targets that directly with broad, teacher-calibrated decision data.
- **It is a third the size of the current small leaders.** Matching 0.796 at 150M instead of 400M cuts latency and memory, which is the whole point of a System One model.
- **It has a causal control.** The same pipeline runs on Ettin-150M (same shape, 2T tokens of pretraining). The gap between the two isolates what this project's own pretraining contributes.
- **It fills a robustness hole.** Renaming or reordering options still flips verdicts in Laya (Luni's probes). A consistency loss is a cheap, testable fix.

## 3. Goals and non-goals

### Goals

- **G1.** Pretrain a ModernBERT-style encoder of about 150M parameters from random initialisation with masked-language modelling on open data.
- **G2.** Build option-marker decision heads that serve `noul`, `choice` and `score` in one forward pass with no shared option budget.
- **G3.** Build a broad typed-decision training set: soft labels from calibrated open teachers plus permissively licensed public datasets.
- **G4.** Train with calibrated distillation, then an RLCD-style stage with proper scoring rules, plus an option-consistency loss.
- **G5.** Run the identical pipeline on Ettin-150M (control) and Ettin-68M (size ablation).
- **G6.** Evaluate on typed-decisions, JevBench, held-out general tasks, robustness probes, calibration and latency (Section 10), and submit to JevBench.
- **G7.** Publish weights (Apache-2.0), code, data recipe and a write-up.

### Non-goals

- Generating text, chain-of-thought or dependent multi-step questions (Jev answers questions independently too).
- Beating frontier LLMs or the 4B–27B Jev-style models on raw accuracy.
- Multilingual or Indic support (possible follow-up, Section 15).
- Custom CUDA kernels; FlashAttention/SDPA and unpadding from existing libraries are enough.
- Training a new tokenizer (Section 6.6, D2).

## 4. Constraints

- **C1, compute location.** All training, tests, smoke runs, data generation and evals run on RunPod. The Mac is for editing and git only.
- **C2, job hygiene.** Every pod job runs in a named tmux session with tqdm/Trainer progress bars on. Checkpoints at least every 2 hours to a network volume, so a pod loss costs little.
- **C3, cost.** Hourly price is read live from RunPod and written to `CHANGELOG.md` before any pod is created. Pods are stopped as soon as a job ends. Hard budget cap: Section 15, Q4.
- **C4, licences.** Only training data with licences that allow commercial use of the weights. No CC-BY-NC sources (ANLI, `Tobi-Bueck/customer-support-tickets` and similar); including them forced Laya's fine-tuned checkpoint to non-commercial.
- **C5, contamination.** Evaluation datasets and their source families are excluded from training. A 13-gram overlap check between every training source and every eval set must report 0 hits before Phase B starts.
- **C6, fair control.** The from-scratch model and the Ettin-150M control share tokenizer, architecture shape, decision data, heads, losses, hyperparameters and seeds. Only the pretrained weights differ.
- **C7, gates.** Each phase starts only after the previous gate passes (Section 8).
- **C8, reproducibility.** Every run has a config and a seed, logs to W&B and writes JSON metrics to `results/`. Figures come from those files only.
- **C9, honest numbers.** Every competitor number is labelled "reported" unless re-measured here. Comparisons are only made on the same items, split and metric definition.
- **C10, writing.** Markdown maths must render on GitHub: `\mathrm` (never `\operatorname`), no `#` in maths, money written as "N USD". Write-up prose is Karthik's own; citations checked by hand.
- **C11, versioning.** Private GitHub repo with a CHANGELOG; each phase gate gets a tag and a release.

## 5. Background

### 5.1 What a Jev-style model does

```
input : state + [q1, q2, ..., qn]      each q = (type, text, options)
output: [p1, p2, ..., pn]              each p = distribution over q's options
```

- `choice` returns the argmax option; `score` returns the probability-weighted position on the ordinal scale; confidence is derived from how concentrated `p` is. These derived fields are fixed formulas, not model outputs.
- Questions are independent, so they can be batched in one forward pass.

### 5.2 How the open models are built

- **Laya** (Nandakishor M, ConvAI Innovations): ModernBERT-large, 1024 context. `choice` options share a fixed 256-token head budget (keep options under ~20). Trained with RLCD as the authors describe it:
  - the policy outputs a distribution;
  - exploration adds zero-mean Gaussian noise to logits;
  - reward is a strictly proper scoring rule (log, spherical, and ranked probability score for ordinal questions);
  - REINFORCE with a group-mean baseline plus soft cross-entropy to teacher distributions.
- **OpenDecider-nano**: Ettin encoder, ~400M. One `[MASK]` position per option ("option markers"), so large label sets keep every option (0.645 on 77-label BANKING77 vs Laya's 0.425). Distilled from two temperature-scaled open teachers (Qwen3-235B-A22B, DeepSeek V4.1 Flash) on ~190K questions, then a short typed-decisions fine-tune.
- **Ettin** (JHU CLSP, arXiv 2507.11412): open-data reproduction of the ModernBERT recipe; encoders from 17M to 1B trained on up to 2T tokens; every intermediate checkpoint and its batch-level data are public. Ettin-150M reports GLUE 88.9 vs ModernBERT-base 88.4.

### 5.3 Why small encoders score zero on JevBench

- Intelligence per tier = `(accuracy − chance) / (1 − chance)`, clipped at 0 (formula as documented for v1.2; v1.5 weights sealed items at half of the axis).
- The composite is a weighted harmonic mean of the four axes, with extra squared penalties below 50 (for Intelligence: times `(I/50)^2`).
- The v1.5.4 per-axis numbers confirm the cause: Laya, Von and openJev Verdict have Calibration 52–84 and Speed 64–92 but Intelligence exactly 0.
- Because of the penalty, even Intelligence 25 leaves the composite low; a sub-1B model needs Intelligence well above 22.5 to lead its class.
- So for this project, generality across decision families matters more than any single benchmark score.

### 5.4 Benchmark caveats

- **typed-decisions** (`LocalLLaMA/typed-decisions`, Apache-2.0): four synthetic workflows, 1,200 train / 400 test cases, 5 questions per case (2,000 test decisions). Teacher self-agreement is 0.735. Scores far above that likely memorise label noise. 400 cases means roughly ±2 points.
- **JevBench** versions are not comparable (v1.2 vs v1.5). Sealed items are scored only by the maintainer.

## 6. The model

### 6.1 Encoder (Phase A)

ModernBERT-base shape, copied exactly from Ettin-150M's `config.json` so the control matches (to confirm in Phase 0):

- about 22 layers, hidden 768, GeGLU MLP, pre-norm;
- RoPE; alternating attention (global every third layer, 128-token sliding window otherwise);
- unpadding and FlashAttention;
- Ettin/ModernBERT tokenizer (~50K vocab).

### 6.2 Pretraining

- **Objective:** MLM with 30% masking (ModernBERT setting).
- **Data:** open, permissively licensed mix following Ettin's published recipe, e.g. FineWeb-Edu, DCLM-style web, code, Wikipedia, arXiv. Exact mix frozen in `configs/pretrain_mix.yaml` in Phase 0.
- **Budget:** 100B tokens at 1024 context, then about 10B tokens of context extension to 8192.
- **Optimiser:** AdamW (or StableAdamW as in ModernBERT), warmup–stable–decay schedule.
- **Compute estimate (to replace with a measured number in Phase 0):**
  - FLOPs ≈ 6 · N · D = 6 × 1.5e8 × 1.1e11 ≈ 1.0e20;
  - at 30–40% MFU on one H100 (~3–4e14 FLOP/s effective) that is about 70–95 H100-hours;
  - a 200B-token stretch run doubles it.
  - At RunPod H100 prices this is roughly 170–550 USD depending on budget and price; the live price is read before launch (C3).

### 6.3 Input format and decision heads (Phase B)

```
[CLS] state [SEP] question text [SEP] [OPT] option 1 [OPT] option 2 ... [SEP]
```

- One `[OPT]` marker per option, so there is no shared option budget.
- Each marker's final hidden state goes through a shared linear layer to one logit; softmax over the question's markers gives `p`.
- `noul` is a two-option question (yes, no); `score` is an ordered option list.
- A per-type temperature is fitted on a held-out split (never on training data, which was Laya issue #186).
- Several questions for one state are packed into one sequence with question-local attention masks, or run as a batch; Phase 0 picks the faster one.

### 6.4 Losses (Phases B and C)

- **Distillation:** soft cross-entropy to calibrated teacher distributions, plus hard cross-entropy where gold labels exist.
- **Ordinal:** ranked probability score (RPS) on `score` questions.
- **RLCD-style stage:** Gaussian logit noise for exploration, reward = proper scoring rule (log + Brier, RPS for ordinal), REINFORCE with a group-mean baseline, mixed with the distillation loss.
- **Consistency:** each training question also appears with options renamed and reordered. A symmetric KL term between the two distributions, mapped back to the original options, penalises any mismatch. Optional complement term for `noul`: P(yes | q) + P(yes | not-q) ≈ 1.

### 6.5 Decision training data (Phase B)

- **Teacher labels:** open teachers (candidates: Qwen3-30B-A3B or Qwen3-235B-A22B, DeepSeek V4.1 Flash) read option probabilities from next-token log-probs over lettered options, run with vLLM on RunPod. Each teacher is temperature-scaled on held-out gold labels before averaging.
- **Sources:**
  - permissive public classification, NLI, QA, intent, toxicity, spam, sentiment and paraphrase datasets recast as typed questions (licence checked per dataset, C4);
  - synthetic states (tickets, emails, invoices, logs, agent traces, JSON records) with generated questions spanning all three types and many decision families.
- **Target size:** 0.5–1M questions, so the model sees many decision families rather than four workflows.
- **Two output variants:**
  - `nanojev-general`: no typed-decisions data at all;
  - `nanojev-td`: plus a short fine-tune on the typed-decisions train split only.

### 6.6 Decisions and deviations

- **D1.** Option markers (OpenDecider-style) instead of a shared option budget (Laya-style), so large label sets do not truncate.
- **D2.** The Ettin tokenizer is reused instead of training one, so the control comparison changes only the weights. The tokenizer is the one non-from-scratch component and is stated as such.
- **D3.** RLCD details are unpublished by TypeSafe; this project follows Laya's public description and says so.
- **D4.** Teacher probabilities come from open models only, so the data and weights stay redistributable.

## 7. Experiments

| ID | Experiment | Purpose |
|---|---|---|
| E0 | Reproduce Laya-td and OpenDecider-nano on typed-decisions with this repo's eval code | Validate the eval harness against published numbers |
| E1 | Pretrain nanoJev-150M (100B tokens + context extension) | The from-scratch backbone |
| E2 | Probe E1 checkpoints vs Ettin-150M checkpoints at matched token counts (GLUE subset, MLM loss) | Check the pretraining run is healthy |
| E3 | Phase B + C on nanoJev-150M, Ettin-150M, Ettin-68M | Main result and control |
| E4 | Ablations on Ettin-150M: no consistency loss; no RLCD stage; hard labels only; shared option budget instead of markers | What each component contributes |
| E5 | Full evaluation suite (Section 10) on all E3 models and baselines | Headline tables |
| E6 | JevBench public run locally; submit `nanojev-general` for the sealed run | Generality claim |
| E7 (stretch) | 200B-token pretraining run | How much the backbone gap shrinks with tokens |

## 8. Phases and gates

| Phase | Length | Work | Exit gate |
|---|---|---|---|
| 0 Setup | 1 week | Repo, RunPod/tmux scripts, data download, model + heads + unit tests, eval harness, E0, throughput test | **Gate 0:** E0 within ±1 point of Laya-td's reported 0.766; measured MFU and cost replace the Section 6.2 estimate |
| A Pretrain | 2–3 weeks | E1, E2 | **Gate A:** MLM loss and GLUE subset within 2 points of the Ettin-150M checkpoint at the same token count |
| B-data (parallel with A) | 2 weeks | Teacher calibration, data generation, licence and contamination checks | **Gate B-data:** teacher ECE ≤ 0.10 on held-out gold; 0 contamination hits (C5) |
| B+C Decision training | 2 weeks | E3, E4 | **Gate C:** Ettin-150M control reaches ≥ 0.766 on typed-decisions (pipeline works) before the from-scratch result is judged |
| Ship 1 | end of A | Release pretrained encoder, E2 curves, blog post | – |
| D Evaluate and write | 1–2 weeks | E5, E6, write-up, Hugging Face release | – |
| Ship 2 | end of D | Weights, code, data recipe, JevBench submission, write-up | – |

## 9. Hypotheses (frozen in `docs/prereg/` before E3)

- **H1, size.** `nanojev-td` (from scratch, ≤150M) reaches ≥ 0.796 accuracy on the typed-decisions test split with ECE ≤ 0.09.
- **H2, generality.** `nanojev-general` gets JevBench v1.5.x Intelligence > 22.5 and composite > 8.4, beating every encoder and every sub-1B entry on the pinned board (current best: GLiNER2 large). Intelligence is reported separately for open and sealed items.
- **H3, robustness.** The consistency loss cuts the option-rename/reorder verdict-flip rate by at least 50% against the no-consistency ablation, costing at most 1 point of accuracy.
- **H4, pretraining gap.** The from-scratch backbone ends within 3 points of the Ettin-150M control on typed-decisions and the general set. No direction is predicted beyond that; the gap is reported as measured.

A failure of H1 or H4 is still reported. It would quantify how much a 100B-token from-scratch encoder lags a 2T-token one on decision tasks.

## 10. Evaluation

### 10.1 Benchmarks

| Benchmark | Items | Metrics |
|---|---|---|
| typed-decisions test | 400 cases, 2,000 decisions | accuracy, soft accuracy, Brier, ECE, score MAE; per workflow and per question type |
| JevBench v1.5.x | 904 open locally + 720 sealed by maintainer | Intelligence, Calibration, Speed, Cost, composite with 95% intervals |
| Held-out general | BANKING77, PhishNChips (2,000 emails), Laya's evaluation battery, OpenDecider's general set if released | accuracy, ECE, AUROC where binary |
| Robustness | Luni's 11 probes + own suite of renamed/reordered/negated questions | probe failures, verdict-flip rate, complement error |
| Latency | batch 1 with 1, 10, 50 questions; T4, L40S, CPU | p50, p95 ms; memory |

### 10.2 Baselines (re-run where weights are open)

Laya, Laya-td, OpenDecider-nano, Von 1.2, open-jev-deberta-v3-large, openJev Verdict (151M, same size class), GLiNER2.5 small and GLiNER2 large, MiniLM-L6 specialist, Ettin-150M and Ettin-68M controls (E3). Jev, OpenDecider-small and larger models are quoted as reported and marked as such.

### 10.3 Metric definitions

- ECE: top-label confidence, 10 equal-width bins, empty bins dropped (JevBench definition). Also report ECE against soft targets, since argmax-correctness ECE is inflated on soft-label data.
- Brier: multi-class sum of squared errors over the exact option set.
- Confidence intervals: bootstrap over cases (not decisions), 1,000 resamples.

### 10.4 Success tiers

| Tier | Claim |
|---|---|
| Must | Beat Laya-td on typed-decisions accuracy, Brier and robustness at ≤150M |
| Target | Beat OpenDecider-nano (0.796, ECE 0.092) at ≤150M |
| Target | Best sub-1B model on JevBench v1.5.x: composite > 8.4, Intelligence > 22.5 (beats GLiNER2 large) |
| Stretch | JevBench composite ≥ 29.9 (Malkuth-2B), i.e. a 150M encoder matching a 2B decoder |
| Moonshot | JevBench composite ≥ 45.1 (decider-2b) |

## 11. Risks and mitigations

| Risk | Effect | Mitigation |
|---|---|---|
| 100B tokens is too few (Ettin saw 2T) | From-scratch model lags | Ettin-150M control separates backbone from pipeline; E7 stretch run; H4 reports the gap honestly |
| Small encoder still fails on unseen decision families | JevBench stays at 0 | Broad Phase B data across many families; check generality on a held-out family split before submitting |
| Teacher labels are miscalibrated or noisy | Student learns the noise | Temperature-scale each teacher on gold; average teachers; Gate B-data |
| Overfitting typed-decisions label noise (ceiling 0.735) | Inflated, fragile score | Report both `-general` and `-td`; never train on test; report soft accuracy and the general set |
| Contamination or licence problems | Invalid or unshareable results | C4 and C5 checks before training; per-source licence table in `docs/data-licences.md` |
| Pretraining cost overruns | Budget exceeded | Measured throughput at Gate 0; checkpoints every 2 hours; budget cap (Q4) |
| JevBench changes version mid-project | Numbers not comparable | Pin the version and commit; quote only same-version comparisons |
| Competitor numbers are self-reported and inconsistent | Unfair claims | Re-run open models on identical items (C9) |

## 12. Deliverables

1. Public repo: encoder, heads, losses, pretraining and decision-training scripts, eval harness, configs.
2. Hugging Face: `nanojev-150m-base` (pretrained encoder), `nanojev-general`, `nanojev-td`, all Apache-2.0.
3. Data recipe and licence table for both phases (data released where licences allow).
4. JevBench submission and pinned results.
5. Blog post at Ship 1; write-up (blog or arXiv) at Ship 2.

## 13. Fallback

If Gate A fails badly (more than 5 points behind the matched Ettin checkpoint), the decision-model work continues on the Ettin-150M backbone, so G2–G6 still ship. The from-scratch run is then reported as a negative result with its curves.

## 14. Proposed repo layout

| Path | Contents |
|---|---|
| `PRD.md` | This document |
| `CHANGELOG.md` | Versions, tags, compute and cost log |
| `docs/research/` | Landscape notes (Jev, Laya, OpenDecider, JevBench), source links |
| `docs/prereg/` | Pre-registration |
| `docs/data-licences.md` | Licence of every training source |
| `nanojev/model.py` | Encoder |
| `nanojev/heads.py` | Option-marker decision heads, temperatures |
| `nanojev/losses.py` | Distillation, RPS, RLCD-style, consistency |
| `nanojev/format.py` | State/question/option serialisation |
| `pretrain/` | MLM data pipeline and training loop |
| `data/` | Teacher labelling, dataset recasting, synthetic generation, contamination check |
| `evals/` | typed-decisions, JevBench adapter, general set, probes, latency |
| `tests/` | Unit tests (run on the pod) |
| `configs/` | One file per run |
| `scripts/` | RunPod tmux runners, figure generation |
| `results/` | Raw outputs (gitignored), metrics JSON |

## 15. Open questions

1. **Timing.** Run alongside nanoV4 (27 Oct – 14 Dec 2026) or start after it? Both need RunPod time and attention.
2. **Teacher choice and cost.** Qwen3-235B gives better labels but needs multi-GPU pods; Qwen3-30B-A3B fits one H100. Decide after a 1K-question calibration pilot.
3. **Tokenizer.** Keep the Ettin tokenizer (fair control, D2) or train an own tokenizer for a fully from-scratch claim at the cost of the control?
4. **Budget cap.** Total RunPod spend allowed for the project.
5. **JevBench sealed run.** Check `CONTRIBUTING.md` for how the maintainer runs sealed items on local weights.
6. **Follow-up.** Telugu/Indic typed decisions as a second paper once the English model works.

## 16. References

Retrieved 26 Oct 2026, mostly through search and page summaries; numbers are as reported by each source and are re-checked against primary pages in Phase 0 (C9). JevBench v1.5.4 numbers in Section 1 were read directly from the official results JSON (benchmarkheaven.com/api/jevbench/v1.5.4).

- Jev: en.wikipedia.org/wiki/Jev_(AI_model); The Register, 16 Sep 2026; TechCrunch, 18 Sep 2026.
- Laya: huggingface.co/convaiinnovations/laya, huggingface.co/convaiinnovations/laya-typed-decisions, github.com/NandhaKishorM/laya.
- Luni, Laya vs Jev benchmark: huggingface.co/datasets/Luni/laya-jev-benchmark.
- typed-decisions dataset and leaderboard: huggingface.co/datasets/LocalLLaMA/typed-decisions.
- OpenDecider: huggingface.co/blog/manjunathshiva/opendecider-beats-laya-and-jev.
- Other open Jev-style models: huggingface.co/AlexWortega/openjev; huggingface.co/com-kotobalabs/open-jev-deberta-v3-large; github.com/wfzyx/von; github.com/nokia-applied-research/AnyJev.
- JevBench: github.com/fstandhartinger/jevbench; benchlm.ai/benchmarks/jevbench.
- Weller et al., *Seq vs Seq: An Open Suite of Paired Encoders and Decoders* (Ettin), arXiv 2507.11412; huggingface.co/blog/ettin.
- Warner et al., *ModernBERT*, arXiv 2412.13663.

</details>
