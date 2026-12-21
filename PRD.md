# nanoJev v2 · Reproduce Jev from scratch and test it

**Product requirements · v1.0 draft · 20 December 2026 · Karthik**

Build a Jev-style typed-decision model in which every trained weight is produced here, then measure it on public benchmarks beside published reference rows. This replaces the v1 study (its PRD is in git history before commit 5a82719), which stopped at its feasibility gate before any nanoJev model was scored.

**Status** — Superseded on 22 December 2026. Only the first run below was done; its results are in [README.md](README.md). The staged plan was not carried out. Nothing here authorises spending, a pod, an account, a repository, a submission or publication. Each paid stage needs its own approval.

**First run, decided 20 December 2026** — Before the staged plan below, one straight run: a 17M encoder pretrained on 1B tokens, fine-tuned on Typed Decisions and tried on one example case. Ceiling 5 USD, on a fresh pod disk. The record is [BUILD.md](BUILD.md). This run answers the budget question in section 10 for now. It skips the gates in section 5, so its score is a first reading and not a tier result.

[Goal](#1-goal) · [Lessons](#2-what-v1-taught) · [Evidence](#3-reference-evidence) · [Model](#4-the-model) · [Stages](#5-stages-and-gates) · [Tests](#6-tests) · [Success](#7-hypotheses-and-success-tiers) · [Cost](#8-compute-and-stop-rules) · [Code](#9-code-plan) · [Decisions](#10-open-decisions) · [Sources](#11-sources)

## 1. Goal

Jev is TypeSafe AI's closed "System One" model. It takes a `state` and typed questions and returns one probability distribution per question, with no generated text.

| Type | Question | Output |
|---|---|---|
| `noul` | A yes/no statement | Probability that it is true |
| `choice` | Pick one of $N$ described options | Distribution over the options |
| `score` | An ordered rubric | Distribution over levels and an expected level |

**What is public.** The interface (`POST /v1/systemone`), the three text primitives and the claim that a pretrained language model is post-trained with "reinforcement learning for calibrated decisions" (RLCD). TypeSafe's documentation gives no architecture, size, training data or algorithm. Jev also reads images and has a `box` primitive.

**What "reproduce" means here.**

1. **Same contract.** The model accepts the Typed Decisions request body unchanged and returns a valid distribution for every question.
2. **Same recipe shape.** Pretrain a language encoder from random weights, post-train it for decisions with proper scoring rules, then calibrate.
3. **Measured against Jev's public numbers.** Use the same test items and the benchmark's own scoring formulas.

**From scratch** means random initialisation for the encoder and the decision head. The tokenizer is reused from Ettin so that a pretrained control differs only in its weights. State that exception wherever the claim appears.

**Out of scope.** Images and `box`, text generation, multilingual input, a hosted API, training a tokenizer, a large teacher model and any leaderboard submission.

## 2. What v1 taught

| What happened in v1 | Rule for v2 |
|---|---|
| The goal changed from building the model to a narrow study. No model was ever scored. | The first deliverable is a scored model. Research questions ride on it. |
| A 17M encoder was assumed. Its pretrained control then failed the only gate. | The pretrained control chooses the size from a ladder before any pretraining. |
| The gate needed rule transfer to unseen domains, the hardest behaviour, as a precondition. | Gates use the product metric. The rule suite becomes a diagnostic. |
| Accuracy on the training rules was not recorded, so the failure cannot be read as underfitting or as failed transfer. | Log training-set fit beside every validation number. |
| Budget, supervisor and protocol code outgrew the model code. | One PRD, one ledger table and RunPod's `stopAt`. Add machinery only after a real failure. |

Two further changes are design choices. v1 produced no evidence for or against them.

- **Context.** v1 planned 256-token pretraining windows with 640-token decision inputs. v2 pretrains at a context at least as long as the decision inputs.
- **Token budget.** v1 planned 25M positions. v2 plans in billions of tokens, measured rung by rung.

**What v1's result does show.** The v1 PRD reports 51% original accuracy, 51% edited accuracy and a pair score of 0.025. The correct action differs between the two sides of a pair, so

$$ P(\text{same action on both sides}) = 0.51 + 0.51 - 2 \cdot 0.025 = 0.97 $$

The control ignored the policy edit in about 97% of groups. That is what the scorer should report for such a model, and nothing here points to a scorer fault. Only v1's sentence "the same answer to both in 51% of groups" looks mislabelled. It probably quotes the `same_pair` column, which belongs to a different view. Correct it when the saved report is next open. Add a coin-flip fixture to the scorer tests, which today cover a perfect and a constant predictor.

## 3. Reference evidence

Read from the primary pages on 20 December 2026. Scores belong to their authors unless the card says the maintainers rescored them.

### Typed Decisions

The `test` split has 400 cases and 2,000 decisions. Gold is the mean of three samples from one teacher, so a score measures agreement with that teacher.

| Reference | Accuracy | Meaning |
|---|---:|---|
| Uniform | 0.308 | Same probability on every option |
| Prior | 0.470 | Label frequencies, input ignored |
| Perfect factor recovery | 0.704 | A model fitted to the latent factors |
| Teacher self-agreement | 0.735 | A fresh teacher sample against the rest |

The card states that scores well above 0.735 mean a model is learning the teacher's quirks. It also states that zero-shot and fitted rows are not comparable.

| Model | Mode | Size | Accuracy | KL | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| TypeSafe Jev 1.13.0 | Zero-shot | closed | 0.727 | 1.442 | 0.148 | 0.144 |
| sysone-typed-decisions-0.4B (Ettin) | Fitted on `train` | 400M | 0.8025 | 0.080 | 0.0438 | 0.174 |
| Oko-Erabu-400M-v0.1 (ModernBERT-large) | Fitted on `train` and other data | 400M | 0.7835 | 0.0951 | 0.0523 | 0.148 |
| SafeDecide-140M (mmBERT-small) | Fitted on `train` | 140M | 0.754 | 0.126 | 0.069 | 0.147 |
| ModernBERT-base, maintainers' baseline | Fitted per workflow | 149M | 0.646 | 0.223 | 0.119 | 0.179 |
| Speed-2-Max, from scratch, four-model ensemble | Fitted on `train` | 0.9B | 0.6315 | 0.2489 | 0.1371 | 0.0947 |
| Speed-2-Decider, from scratch | Fitted on `train` | 740M | 0.5955 | 0.2859 | 0.1558 | 0.0843 |
| MiniLM-L6, maintainers' baseline | Fitted per workflow | 22M | 0.587 | 0.262 | 0.143 | 0.108 |
| Bekko System One v0 17M (Ettin reranker) | Trained on `train` and other data | 17M | 0.483 | 0.344 | 0.203 | 0.136 |

**Consequences.**

- **The recipe matters as much as the size.** Fitted rows from pretrained encoders of 140M to 400M run from 0.646 (the maintainers' per-workflow baseline) to 0.8025. The tuned full fine-tunes sit between 0.75 and 0.80.
- **Only the 400M Ettin row gives an exact anchor.** No fitted Ettin row below 400M was found on the card, so smaller controls have no published number to hit.
- **The three rows the card labels from-scratch (the Speed-2 family) sit near 0.60.** Beating 0.6315 with one small model is a concrete target. Their training budgets are not on the cards read here, so the comparison says nothing about method quality. nanoGentzen-v3 (4.93M, 0.7585) pairs small trained weights with rules built for these workflows. It is a different kind of system and its card was not opened.
- **17M is unproven.** The one public 17M row sits at the Prior under a different recipe. v1's own Ettin-17M reached 65% validation teacher agreement at step 1,150 of a run that mixed in rule training. That is above the Prior and below the tuned larger encoders. v1's gate failed on rule pairs, not on Typed Decisions.
- **Jev's 0.727 is zero-shot.** A fitted specialist that matches it has not matched Jev. Only the general variant in stage 5 is like for like.

### JevBench

The published release is v1.6.1 (6 October 2026, amended to 8 October). The open-weights board leads with a Capability Score, the mean of Intelligence and Calibration, under cost and latency caps. Scores are not comparable across method versions. Sealed items are scored only by the maintainer, and training on the public split must be disclosed. The v1 adapter targets v1.5.4 and needs updating.

## 4. The model

Keep v1's design where it was already implemented and tested.

| Part | Choice |
|---|---|
| Encoder | ModernBERT-style, copied from the Ettin configuration of the chosen size. Rotary positions, global attention every third layer and a 128-token local window elsewhere. |
| Tokenizer | Ettin's, with `[unused0]` as the option marker |
| Input | `[CLS] state [SEP] question [SEP] [OPT] option 1 [OPT] option 2 ... [SEP]`, one sequence per question |
| Head | One shared linear layer scores each option marker. Softmax runs over that question's options only. |
| Pretraining | Masked language modelling with 30% masking on FineWeb-Edu and English Wikipedia, at a 1,024-token context |
| Decision loss | Soft cross-entropy to the gold distribution, plus ranked probability score for `score` questions |
| RLCD-style stage | Gaussian noise on logits, a proper scoring reward and REINFORCE with a leave-one-out baseline. This follows public descriptions of open models. It is not TypeSafe's algorithm. |
| Calibration | One temperature per question type, fitted on held-out cases after the weights are frozen |

**Variants.**

- `nanojev-td` is a specialist fitted on the Typed Decisions `train` split. It is the main deliverable.
- `nanojev-general` is trained on broad public decision data with no Typed Decisions rows and tested zero-shot. It is optional and comes last.

## 5. Stages and gates

Run the stages in order. A failed gate stops the work and is recorded as a result. The cheapest possible failure comes first.

| Stage | Work | Gate |
|---|---|---|
| 0 · Scorer parity | Rescore public prediction files with the local scorer. Run the unit tests. | Exact match to the card for two files |
| 1 · Pretrained control | Fine-tune Ettin encoders on the fit split, smallest first | A size passes on validation |
| 2 · Pretraining | Pretrain that size from random weights, rung by rung | Loss falls and decisions improve |
| 3 · Decision training | Train `nanojev-td` with the control's exact recipe. Calibrate. | Locked models and manifests |
| 4 · Tests and report | Score every locked model once on `test`. Run section 6. | Report complete |
| 5 · General variant | Optional. Needs a separate decision. | — |

### Stage 0 · Scorer parity

No GPU is needed. This stage reads the `test` gold labels, but only to rescore predictions that other people published. No model of ours sees them.

- Rescore the pinned prediction files of [Speed-2-Decider](https://huggingface.co/sKT-Ai-Labs/Speed-2-Decider/blob/e2801430d4b3502cb87def0d328acb44c678a6db/eval/typed-decisions/predictions.jsonl) and [Oko-Erabu-400M-v0.1](https://huggingface.co/okonomi-inc/Oko-Erabu-400M-v0.1/blob/809bcd7fc81153dd114aec0167815fd5ed03d643/eval/typed-decisions/predictions.jsonl). The card says both rescore identically.
- Recompute the Prior and Uniform rows from the data.
- Push an oracle, a coin and a constant predictor through the real scoring path.

**Gate 0.** For both files, accuracy, KL, Brier and ECE match the card to the printed precision. Uniform gives 0.308. All unit tests pass. A mismatch means the scorer or the split is wrong, so stop. The card does not spell out how the Prior is built, so a Prior near 0.470 is a sanity check and a small difference is worth a note, not a stop.

### Stage 1 · Pretrained control

Freeze v1's split of the 1,200 `train` cases: 960 fit, 120 validation and 120 calibration, stratified by workflow, seed 1234. The `test` split stays closed.

- **Anchor first.** Run Ettin-400M once with the sysone card's recipe: learning rate 0.00003, batch 32 and up to 10 epochs. That card reports 0.8025 on `test` after 59 minutes on a Colab L4. The anchor is not a candidate size. It separates a pipeline fault from a size limit if the ladder fails.
- **Ladder.** Ettin-17M, 32M, 68M, then 150M. All four exist on the Hub. Stop at the first size that passes.
- **Recipe.** Train all weights. Try peak learning rates 0.00003, 0.00005 and 0.0001, up to 10 epochs, with early stopping on validation KL. Record the grid before the first run and add nothing afterwards. Then freeze the winning learning rate and epoch count. Every later run uses those two numbers with no early stopping.
- **Baselines.** The Prior and a TF-IDF logistic scorer, fitted on the same fit split.
- **Log every epoch.** Fit-split accuracy and loss beside validation accuracy and KL.

**Gate 1.** The anchor reaches validation accuracy of at least 0.75. Some ladder size reaches at least 0.70 and beats both baselines. Validation holds 600 decisions from 120 cases. One standard error is about 2 points if decisions were independent and up to about 4 if decisions within a case move together, so report a case-level bootstrap interval. The 0.70 line is a selection target chosen across twelve size and learning-rate runs. Confirm the winning setting with the other two seeds, and treat 0.66 to 0.74 as borderline until that is done. If the anchor fails, the pipeline is at fault, so debug before spending more. If the anchor passes and no ladder size reaches 0.70, pause for a decision: continue with the largest affordable size that clearly beats both baselines, or stop and report a size limit.

The anchor and the chosen control are each scored once on `test` in stage 4. The anchor should land near 0.8025.

### Stage 2 · Pretraining from scratch

Use the size that passed gate 1, with random initialisation, one seed and the Ettin tokenizer.

- **Before training.** Pin the dataset revisions. Deduplicate documents. Hold out validation windows from separate documents. Check 13-word overlap between the pretraining text and the Typed Decisions `test` states.
- **Smoke test.** Overfit one batch. Check finite gradients. Resume from a checkpoint and confirm the next steps match an uninterrupted run.
- **Rungs.** Save a checkpoint at 0, 100M, 300M, 1B and 3B tokens. Go to 10B only with a new approval.
- **Probe.** At each rung run one decision fine-tune with the frozen stage 1 recipe and one seed. Record validation accuracy and KL.

**Gate 2.** Fixed-window validation loss falls between rungs. The last rung's probe beats the step-zero probe in validation KL, with a positive lower 95% bound from a paired resample of the same 120 cases. Stop climbing after two rungs in a row show no paired improvement in validation KL, or when the ceiling in section 8 is reached. A single-seed accuracy difference of a point or two is inside the noise and decides nothing, so repeat a borderline probe with a second seed. Stopping the climb does not stop the study. Stage 3 continues from the best checkpoint reached.

### Stage 3 · Decision training

- Train `nanojev-td` from the final checkpoint and from step zero, three seeds each (1234, 2345, 3456), with the control's recipe unchanged.
- Train the control with the same three seeds.
- Fit the per-type temperatures on the calibration cases only.
- **One method comparison.** From a saved supervised checkpoint, continue with supervision alone and with the RLCD-style term at matched updates. Run one seed first. Run three only if the first shows a Brier gain on validation.

Lock model hashes, prediction rules and the comparison list before stage 4.

### Stage 4 · Tests and report

Score each locked model once on `test`. Save per-decision predictions in the benchmark's `predictions.jsonl` format. Record every `test` scoring in the changelog, including any that had to be repeated and why.

### Stage 5 · General variant

Train on public typed-decision data that contains no Typed Decisions rows. The cards read for this plan name two candidates: `hotchpotch/bekko-system-one-dataset-v0` and `kroonen-ai/kai-decider-data`. Their licences and contents are unverified. Test zero-shot on Typed Decisions `test` and on the JevBench v1.6.1 public items. This is the only like-for-like comparison with Jev's 0.727. Say in the report that the architecture and recipe were chosen on Typed Decisions first, so the zero-shot number is not blind to the benchmark.

## 6. Tests

| Test | What it checks | Report |
|---|---|---|
| Contract | The request body from the dataset works unchanged. Invalid schemas, empty questions, duplicate labels and over-long inputs fail clearly. Every output sums to one over exactly the given options. | Pass or fail per case |
| Typed Decisions | Agreement with the teacher under the benchmark's formulas | Accuracy, KL, Brier and ECE, by workflow and type. Bootstrap the 400 cases with their five decisions kept together. |
| Reference comparison | Position beside the rows in section 3 | One table with mode and size on every row |
| Calibration | Whether probabilities can be trusted | Raw and calibrated reliability plots, ECE and Brier |
| Option order and names | Reordered options, neutral names and misleading names | Flip rate and accuracy after each change |
| Rule suite (diagnostic) | v1's paired policies: changed rule, changed fact and withheld inputs | Pair score and all-six score beside accuracy on the training rules |
| Latency | One request with 1, 10 and 50 questions on pod CPU and GPU | Median, p95 and peak memory. The card lists Jev at 710 ms p50 end to end. |
| JevBench public items | Stage 5 only | Capability axes on public items, labelled as not a board score |
| Direct Jev comparison | Optional. Agreement with Jev's own answers on the 2,000 decisions. | Needs a TypeSafe account and approval |

## 7. Hypotheses and success tiers

Record these before stage 1. Date any amendment.

- **H1, pipeline.** The Ettin control at the chosen size reaches validation accuracy of at least 0.70. This restates gate 1 and is an operational check, not a finding.
- **H2, pretraining helps.** On `test`, `nanojev-td` from the final checkpoint beats the step-zero model by at least 5 points, averaged over three matched seeds, with a positive lower 95% bound from 10,000 paired case resamples.
- **H3, RLCD.** The RLCD-style continuation lowers validation Brier against supervised continuation at matched updates. This is exploratory at one seed.

| Tier | Claim for `nanojev-td` on `test`, mean of three seeds |
|---|---|
| Must | A complete report. The lower 95% bound of accuracy is above the Prior (0.470) and above the TF-IDF baseline. |
| Target | Accuracy of at least 0.632 with one model, above the three Speed-2 rows that the card labelled from-scratch on 20 December 2026. KL below 0.2489. |
| Stretch | Accuracy of at least 0.727, and within 5 points of the Ettin control at the same size |

Report the gap to the control whatever its size. A model that misses every tier is still a result: it measures what this token budget buys.

**Limits to state in the report.** One pretraining seed. Teacher agreement is not correctness. Specialist scores say nothing about unseen question schemas. Matching 0.727 as a specialist does not match Jev.

## 8. Compute and stop rules

All ceilings are proposals. The amount actually approved takes precedence. v1 spent about 1.19 USD, which is separate.

| Stage | Proposed cumulative ceiling |
|---|---:|
| 0 | 0 USD |
| 1 | 4 USD |
| 2 | 15 USD |
| 3 and 4 | 25 USD |
| 5 | Separate decision |

**Planning arithmetic, not a measurement.** Training compute is roughly

$$ \text{FLOPs} \approx 6 \cdot N \cdot D $$

where $N$ counts parameters outside the embedding table and $D$ counts tokens. Assume 20 trillion useful operations per second on a 24 GB card and the 0.27 USD per hour that v1 noted for an RTX A5000 on 19 December 2026. Both are assumptions.

| Size | $N$ | Encoder only, cost to 3B | With MLM head and attention, cost to 3B |
|---|---:|---:|---:|
| 17M | 4M | 0.3 USD | 0.7 to 0.8 USD |
| 68M | 42M | 2.8 USD | 4.0 to 4.7 USD |
| 150M | about 110M | 7.4 USD | 9.4 to 10.5 USD |

The 4M and 42M counts come from the Bekko card. The 110M figure subtracts a 50,368 by 768 embedding table from 149M. The last column adds two costs the formula leaves out: the vocabulary projection on the 30% of positions that are masked, and attention over 1,024 tokens. Its upper end is the independent reviewer's estimate. At 150M the 3B rung with 20% contingency does not fit under the stage 2 ceiling, so that size stops at 1B without a new approval.

Decision training at batch 32 is 150 updates per epoch. Ten epochs give up to 18,000 updates for the ladder, 7,500 for the five probes and 13,500 for the nine final runs. Time per update is unmeasured. Measure it on the anchor run.

Replace all of this with measured tokens per second after the first 200 updates. Tokenisation, downloads, storage and idle time are extra.

1. **Location.** Training, data processing, model evaluation and inference run on RunPod in a named tmux session. The Mac is for editing, Git, CPU-only unit tests and stage 0.
2. **Hard stop.** Create every pod with `stopAt` already set to a time the approval covers. v1's test on 19 December 2026 showed that it stops a pod on time.
3. **Measure, then forecast.** Before each rung, compare the actual bill plus the forecast, with 20% contingency, against the approved ceiling. If it does not fit, save state and stop.
4. **Ledger.** One table in `CHANGELOG.md`: date, pod, hourly rate, hours, cost, purpose and outcome. Read the live rate before each launch.
5. **Checkpoints.** Save atomically at least every 15 minutes with optimiser, scheduler, random states and data position.
6. **After each run.** Confirm in the console that the pod stopped. Note the residual storage charge. Delete nothing without approval.

**Experiment record.** Each run keeps its ID, code revision, config, seed, data and model revisions, hardware, duration, metrics and raw logs. Every figure in the report links to a saved file. Failed and negative runs stay in the record.

## 9. Code plan

Start a new repository from a copy of selected v1 files at commit `0f1b84b` and record that origin.

| Carry over from v1 | Leave behind |
|---|---|
| `nanojev/`: encoder, head, losses, format, metrics, scoring and predict (about 1,180 lines) | `mini/budget.py`, `mini/supervisor.py`, `mini/protocol.py` and the staged runner |
| `pretrain/`: shard tokenisation, dataset and MLM loop | `data/`: teacher labelling, synthetic generation and recasting |
| `mini/benchmark.py` as the rule diagnostic, with its tests | `scripts/run_all.sh`, `scripts/pod_setup.sh` and the POC and full configs |
| The unit tests for all of the above | The v1.5.4 JevBench adapter, until stage 5 |

**Fix while carrying over.** The independent review found these in v1's code on 20 December 2026. The first three were confirmed here by reading the files. The last two are the reviewer's reading.

- `nanojev/predict.py` defaults to 512 tokens, and `nanojev/format.py` truncates quietly unless `strict` is set. Use strict 640-token decision inputs everywhere.
- `pretrain/tokenize_shards.py` pins no dataset revision and removes no duplicate documents.
- `pretrain/train.py` saves no step-zero checkpoint and snapshots at even intervals only. Stage 2 needs a step-zero save and the uneven rungs.
- v1's mini path handled pinning, duplicates and step-zero saves in `mini/data.py`, `mini/corpus.py` and `mini/train.py`. Port from there.
- The 128-token local attention window works with a 1,024-token context. Only the legacy GLUE probe hard-codes 256.

**New code.** A stage 0 parity script. A plain training entry point for stages 1 and 3. Rung checkpoints and the probe for stage 2. A report builder that reads saved predictions only.

**Environment.** On the Mac use the conda environment `nanojev` (torch 2.8.0, pytest 9.2.0). On the pod, v1's locked `uv` environment already worked. Reusing it is the recommendation and needs a decision, because the default is conda.

**Records.** `PRD.md`, `README.md` and `CHANGELOG.md` only. Amend this file with dated notes instead of adding documents.

## 10. Open decisions

1. **Budget.** Is 25 USD the total cap through stage 4?
2. **Who writes the code.** Build it yourself step by step, or have it built and explained?
3. **Pod environment.** Reuse v1's `uv` lock, or set up conda on the pod?
4. **Size.** If only 150M passes gate 1, pretraining costs more than twice as much per token as 68M. Accept that, or stop at the control?
5. **Jev API.** Open a TypeSafe account for the direct comparison? Check the live price first.
6. **General variant.** Decide after the stage 4 report.
7. **Repository.** Name, visibility and whether v1 is archived. v1's README, `EXPLANATION.md` and the NLP project table still say that nothing has run.
8. **Start date.**

## 11. Sources

All opened on 20 December 2026.

- [Typed Decisions dataset card](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) and its [scorer](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/blob/main/bench/score_with_jobs.py): leaderboard rows, reference ceilings, build method and scoring formulas.
- [TypeSafe documentation, System One](https://docs.typesafe.ai/concepts/system-one) and [AI primer](https://docs.typesafe.ai/introduction/machine-learning-primer): interface, primitives and the RLCD description.
- [JevBench README](https://github.com/fstandhartinger/jevbench): release v1.6.1, score definitions and limits.
- Model cards: [sysone-typed-decisions-0.4B](https://huggingface.co/forward-metric/sysone-typed-decisions-0.4B), [Bekko System One v0 17M](https://huggingface.co/hotchpotch/bekko-system-one-v0-17m) and [Speed-2-Decider](https://huggingface.co/sKT-Ai-Labs/Speed-2-Decider).
- [Ettin encoders on the Hub](https://huggingface.co/jhu-clsp/ettin-encoder-68m): sizes 17M, 32M, 68M, 150M, 400M and 1B are listed.
- v1 PRD and changelog (git history before commit 5a82719): feasibility result, split sizes, the 640-token audit and the `stopAt` test.

**Not verified here.** The papers cited in v1's prior-work table, the current RunPod price, and the Bekko and kai-decider dataset licences. Check each before relying on it.
