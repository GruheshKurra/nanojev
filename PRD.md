# nanoJev · When do small encoders learn to follow rules?

**Product requirements · v0.3 · 19 December 2026 · Karthik**

A controlled study of decision reliability during pretraining

Can a 17M-parameter encoder follow a changed policy, use the facts in the request and ignore irrelevant changes to the wording? Compare checkpoints from the same pretraining run after identical specialist training. Measure which behaviours improve, which remain fragile and which simple baselines can explain.

**First milestone.** Start with a proposed 5 USD feasibility stage. Aim to finish the core study within **10 USD cumulative and 30 active hours**. Compare the initial encoder with its 5M, 10M and 25M checkpoints, pretrained Ettin-17M and inexpensive non-neural controls. Prioritise independent replication before adding training objectives or product features. See [stop rules](#8-compute-and-stop-rules) for later stages.

**Status** — **Stopped at feasibility, 20 December 2026.** The pretrained Ettin control stayed below chance on development rule pairs before and after the second amendment, so core never ran and no final item was scored. See [the result](#feasibility-result-20-december-2026). No nanoJev score is on record. Follow the [mini runbook](README.md#before-any-paid-work) for the first study. The original 68M and 150M experiments are separate. The [original plan](legacy/ORIGINAL-PLAN.md) is preserved for reference. Nothing here authorises spending, deployment, publication, submission or a change to repository visibility.

[Research](#1-research-question) · [Evidence](#2-prior-work) · [Data](#3-data-and-splits) · [Benchmark](#4-paired-benchmark) · [Training](#5-training-recipe) · [Comparisons](#6-experiment-budget) · [Evaluation](#7-evaluation) · [Cost](#8-compute-and-stop-rules) · [Build plan](#9-implementation-plan) · [Release](#10-deliverables)

## 1. Research question

A customer requests a £75 refund. A policy states that a refund below the limit qualifies for automatic approval. The two actions are **approve** and **review**.

| Change to the request | Correct action | Behaviour being tested |
|---|---|---|
| The limit is £100 | Approve | Read the rule and the amount |
| Put review first | Approve | Ignore order |
| Call the actions A and B, retaining both definitions | Approve, mapped to its new name | Follow the definitions |
| Change the limit from £100 to £50 | Review | Change the answer when required |
| Change the limit from £100 to £90 instead | Approve | Avoid flipping just because the wording changed |
| Remove the amount | Abstain and request the missing fact | Detect missing evidence |

The first and fourth rows test whether the model responds to a meaningful edit. A constant predictor fails this pair. But a model could still choose “approve” whenever it sees £100 and “review” whenever it sees £50, ignoring the amount. Test the same two policies against several amounts to expose that shortcut.

| Refund requested | Strictly below £50 | Strictly below £100 |
|---|---|---|
| £25 | Approve | Approve |
| £50 | Review | Approve |
| £75 | Review | Approve |
| £100 | Review | Review |
| £125 | Review | Review |

For the £75 example, £25 and £125 are the two controls. The £50 and £100 rows illustrate boundary cases to distribute across other groups. A full group tests three amounts under both rules.

**Primary hypothesis.** Under a fixed decision-training budget, pretraining for 25M token positions improves the fraction of changed-rule pairs answered correctly on **both** sides relative to the same encoder at step zero. The planned minimum useful improvement is **5 percentage points**, equivalent to 20 additional fully correct pairs out of 400 for a single seed. This is a proposed practical threshold. A separate six-decision check in §7 tests whether any improvement also depends on the evidence.

| Secondary question | What would support the idea? | What would weaken it? |
|---|---|---|
| Does consistency training help? | Fewer reorder flips than identical augmented training without the penalty, with clean accuracy within 1 point | Lower flip rate alongside worse rule following, or no advantage over augmentation |
| Does RLCD-style training help? | Better held-out Brier score than both matched alternatives at comparable cost | Direct optimisation matches or wins, or gains disappear after calibration |
| Can the system defer uncertain decisions? | Lower error among answered cases at useful coverage, including under noise | It rejects most valid cases, misses absent answers or loses the benefit under shift |

**Scope.** Build an English specialist for yes/no (`noul`), unordered selection (`choice`) and ordered ratings (`score`). Return a distribution per question, the selected answer or expected level, and a separate `abstain` flag. Selecting the policy action “review” is a valid decision. Only the flag denotes deferral. One batched forward pass encodes one sequence per question, repeating the state. Measure the cost of that repetition. The core covers pretraining, decision learning, calibration, evaluation and a reproducible inference example. The deferral policy, API, interactive demo and quantisation come later. It excludes large-teacher generation, training a tokenizer, open-ended generation and official leaderboard submissions.

## 2. Prior work

The following findings are from external studies and dataset documentation checked on 19 December 2026. They motivate the design. Their scores belong to different tasks and protocols.

| Prior evidence | Consequence for nanoJev |
|---|---|
| [Ettin](https://arxiv.org/abs/2507.11412) releases paired encoders and decoders with training checkpoints. Its [17M configuration](https://huggingface.co/jhu-clsp/ettin-encoder-17m/blob/main/config.json) matches the small shape here. | Reuse the tokenizer and shape. Keep a step-zero control and use pretrained Ettin as an external reference with a different training history. |
| [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) already lists a from-scratch specialist, Speed-2-Decider. Its gold distributions average three teacher samples. | Drop the priority claim. Report teacher agreement separately from correctness under known rules. Compare specialists with specialists. |
| [Azizi et al., PolicyBench-XF, Table 2](https://arxiv.org/html/2610.02586v1) report 74.2% for Laya-td with aligned option labels and 89.3% with A/B. Hiding names makes renaming invisible by construction. | Test the current name-plus-definition format against definitions alone. Require correct decisions when the rule changes. |
| [Option-order sensitivity](https://aclanthology.org/2024.findings-naacl.130/) is established. [AudioJev](https://arxiv.org/abs/2610.01293) aligns reordered distributions during training. [Narrow Decision Models](https://arxiv.org/abs/2610.25553) enforce order invariance architecturally. | Compare paired training with and without the consistency term. A small observed flip rate offers no architectural guarantee. |
| [Laya](https://huggingface.co/convaiinnovations/laya-typed-decisions) describes Gaussian exploration and a log plus spherical reward. [When Can You Trust a Jev Probability?](https://arxiv.org/html/2612.07552v1) separates calibration from the ability to distinguish mistakes. | Document the different Brier-based reward used here. Compare estimators on the same noisy objective and measure both properties. |
| [Confidence Is Not a Promise](https://arxiv.org/abs/2610.36311) reports failures under ordinary typos. [Lu and Wu](https://arxiv.org/abs/2610.03387) found 99% out-of-scope detection alongside 48.8% false rejection of covered inputs in one Laya retrieval setting. | Freeze the threshold before testing noise. Report false rejection and missed omissions together. |

**Proposed contribution.** Trace rule following, evidence use, presentation sensitivity and calibration across pretraining checkpoints under matched downstream training. [PolicyBench §4.3](https://arxiv.org/html/2610.02586v1) already covers conjunction, disjunction and negation. Use those as diagnostic controls. The question here is how the behaviours develop with training. Release a reproducible paired evaluation if approved. The components have precedents. The literature search establishes no claim of priority. One trajectory cannot establish a scaling law or predict a 150M model's performance.

## 3. Data and splits

### Pretraining

Stream [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.en`) using the existing 90/10 **document** sampling weights. Pin source revisions, shuffle seed and tokenizer revision. Log actual token fractions. Reserve 200,000 validation tokens from disjoint documents by stable content hash. Deduplicate normalised text before sharding. Keep validation windows, masks and context fixed across checkpoints.

Record unique documents, tokenised positions on disk, positions processed and sampling strategy. [ShardWindows](pretrain/dataset.py) samples with replacement, so 25M processed positions can include repeats and special tokens. Avoid a second corpus pass solely for timing.

### Specialist decision training

Use the existing [Typed Decisions loader](nanojev/typed_decisions.py) and the full soft probability targets. No additional teacher inference is needed. Freeze a split manifest with seed 1234 **independent of training seeds**. Stratify by workflow and keep all five questions from each case together.

| Partition | Cases per workflow | Total cases | Questions | Permitted use |
|---|---:|---:|---:|---|
| Fit | 240 | 960 | 4,800 | Optimiser updates |
| Validation | 30 | 120 | 600 | Pilot, diagnostics and predeclared selection |
| Calibration | 30 | 120 | 600 | Fit per-type temperatures after weights are frozen |
| Official test | 100 | 400 | 2,000 | Final evaluation of locked models only |

The first three rows exhaust the 1,200 training cases across customer service, agent traces, invoices and security incidents. The official test stays intact. Verify counts, types, unique IDs, gold mass, case disjointness and duplicate states. Quarantine conflicts and resolve the manifest before training. Never silently move official test cases. This route retains ordinal supervision even without the synthetic generator. The general recast route holds out toxicity, its only recast source of `score` questions.

### Leakage and release eligibility

- Check canonical state hashes including short inputs. Compare normalised 13-word spans across accessible pretraining documents, decision inputs and held-out content before training. Separate shared schema text from copied states. Exclude confirmed training duplicates and log counts by source. Never inspect final labels to decide exclusions.
- Audit generated templates, rule families and near-duplicates separately. Missing files or empty expected partitions fail the audit. Publish the coverage and unresolved risks. Pretraining overlap in third-party weights and sealed benchmark items cannot be ruled out.
- Keep a source manifest with revisions, attribution, terms, intended use and redistribution status. Follow the existing commercial-use constraint. Check the [licence inventory](README.md#licence) against upstream terms before use and again before release. If eligibility is unclear, exclude the source or defer the affected release. Use fictitious records for demos.

## 4. Paired benchmark

Build a deterministic English `choice` suite inspired by PolicyBench-XF. Give each case a structured state, a natural-language rendering, two explicit mutually exclusive definitions and stable action IDs. A rule evaluator computes the answer from the structured state. Keep that evaluator, IDs and hidden factors out of the model input.

**Proposed inventory.** Use 80 development cases for debugging and reserve 80 separate calibration cases for the optional deferral study. Reserve 400 final base cases, 100 in each of four rule families whose domains, action names and wording never appear in training. Example families are refund thresholds, dispatch deadlines, stock replenishment and document completeness. Use distinct domains and templates for development and calibration. Freeze the generator, partitions, random seeds, wording and hashes before any model sees final items. Since the second amendment of 20 December 2026, a separate training suite of 400 groups in its own domains and wording joins decision training. No development, calibration or final case enters training.

For each final case construct the following views. Keep all variants in the same partition and bootstrap group. Change one factor at a time.

| View | Intervention | Required check |
|---|---|---|
| Original | Explicit action names and definitions | Correct under the original rule |
| Reorder | Swap positions only | Same action after mapping back |
| Neutral names | Replace names with A/B, keeping order | Same action |
| Misleading names | Exchange suggestive names, keeping definitions authoritative | Follow the definition |
| Typo | Perturb a non-critical word without changing facts | Same action and measured confidence drift |
| Rule reversal | Edit the policy so the correct action changes | Both original and edited answers correct |
| Rule edit with same outcome | Match the size and style of the reversal edit | Both answers correct without an unnecessary flip |
| Evidence removed | Hide the deciding fact so two completions yield different actions | Record confidence drift. Evaluate deferral separately if enabled. |

### Required controls for evidence use

For each case, reuse the exact two policies from the original and reversal views. Hold option names, wording and order fixed. Add one state where both policies choose the first action and one where both choose the other. Change only the decisive fact. For document completeness, for example, use a record satisfying both requirements, one satisfying just one and one satisfying neither.

Each group now contains **six decisions** in the crossed comparison. Two already appear in the eight views above. Four extra decisions per group bring the total to **4,800 inputs across 400 groups**. Model calls must be independent. Shuffle the inputs and hide group IDs, view types and correct answers. Keep the whole group together for splitting and statistical analysis.

Balance reversal directions, original answers, positions and label mappings within families. Reuse facts under different policies and policies across different facts. Vary threshold values so the same number can appear in both correct and incorrect conditions. Include equality, strict versus inclusive comparisons and irrelevant numbers. Preserve relevant evidence through tokenisation. Never reorder an ordinal scale.

### Baselines before model scoring

- **Simple controls.** Score a constant predictor, training-label priors where applicable and lexical overlap. Report the response of a rule-only predictor on the refund fixture. It can pass the reversal while failing the group.
- **TF-IDF logistic regression.** Use the same specialist fit partition. Weight words and word pairs by how informative they are across the training corpus. For each candidate, combine the state, question and option text with explicit state–option and question–option overlap features. Train a shared logistic scorer against each option’s soft target using fractional positive and negative weights that sum to one per question across candidates. Rank options within a question. Resolve ties consistently and report hit rates, with no probability calibration claim.
- **Fair comparison.** Fit vocabulary, document frequencies and weights only on fit questions. Select regularisation using validation cases only. Freeze before the generated benchmark. A result close to the encoder weakens claims about the need for contextual representations. A gap alone does not establish rule understanding.
- **Input ablations.** Rescore the six decisions with names hidden, definitions hidden and the state withheld, one at a time. Retain stable action IDs for scoring. Removing names makes rename invariance automatic.

**Acceptance before model scoring.** A second implementation must agree with the rule evaluator on every generated answer and boundary fixture. Verify the three required answer patterns in every group. Manually inspect at least ten groups per family, including ambiguous and counterbalanced edits. Audit wording without using model outputs. Reject broken templates, regenerate and freeze the suite again before scoring. Publish the generator and anonymised examples only after review.

### Additional diagnostics after replication

Test negation, conjunction, disjunction, exceptions, distracting values, strict versus inclusive boundaries and meaning-preserving paraphrases. Extend the core boundary and distractor checks to compound policies. Keep each edit paired with its control, validate answers independently and report results by category. Freeze new templates before testing. Keep these separate from the primary 400 groups.

**Candidate omission.** For the optional deferral study, generate 80 calibration and 200 final clean cases with at least three options, each paired with a missing-answer version. Use distinct templates across partitions. Replace the sole correct candidate with a plausible distractor of comparable length, keeping the count fixed. Verify that no answer remains valid. Artificial omission, retrieval failures and out-of-domain queries are separate problems.

## 5. Training recipe

All values below are proposed starting settings. Record any pilot changes before the comparison runs. The `mini` path must bypass large-teacher setup, external competitor installations, full-corpus tokenisation and unrelated benchmark jobs.

### Encoder and pretraining

| Setting | First experiment |
|---|---|
| Shape | 7 layers, width 256, 4 heads, feed-forward width 384, vocabulary 50,368 |
| Parameters | 16,913,600 expected with tied masked language modelling (MLM) head. Verify the deployed decision model count separately |
| Encoder | [Current PyTorch model](nanojev/model.py), rotary positions, global attention every third layer, 128-token local window elsewhere |
| Input | Reuse the Ettin-17M tokenizer. Verify special IDs and the existing `[unused0]` option marker |
| Budget | One seed (1234), 3,052 updates of 32 sequences × 256 positions, 25,001,984 total positions |
| Objective | Select 30% of eligible tokens, mask 80% of those, replace 10% randomly and leave 10% unchanged |
| Optimisation | AdamW, peak learning rate 0.0003, weight decay 0.1, clip norm 1, 2% warm-up, final 20% cosine decay to 2% of peak |
| Runtime | BF16 where supported with FP32 loss computation. Reduce microbatch and accumulate gradients if necessary, keeping effective batch fixed |

Save the **actual initial weights**, then the first completed updates crossing each target. Validate every 500 updates and at every saved checkpoint. Keep the 256-token context constant so a length change cannot explain a loss jump.

| Checkpoint | Update | Processed positions |
|---|---:|---:|
| Initial | 0 | 0 |
| 5M | 611 | 5,005,312 |
| 10M | 1,221 | 10,002,432 |
| 25M | 3,052 | 25,001,984 |

**Interpretation.** The 25M run processes about 1.48 positions per MLM parameter. Only 30% of eligible positions become prediction targets. Log the actual target count. A weak result at this budget leaves open whether more pretraining would help. The ratio alone cannot diagnose undertraining.

### Decision training

1. Replace the MLM head with the [shared option scorer](nanojev/heads.py). Give each option a marker, score its final hidden state and normalise over valid options only. Serialise the state and one question per sequence. Audit 512-token decision inputs for lost evidence before freezing a common limit. Use a longer common limit if the audit requires it and reprofile.
2. Train all encoder weights and the decision head for three epochs at effective batch 16. With 4,800 Typed Decisions questions and 4,400 labelled training rules this is 575 updates per epoch and **1,725 per run** (900 before the second amendment of 20 December 2026). Start with AdamW, peak learning rate 0.00005, weight decay 0.01, 5% warm-up, cosine decay and clip norm 1. Use the same 1,725-step endpoint for the main comparison. Log validation curves each epoch.
3. Use soft cross-entropy against the published distributions, adding ranked probability score (RPS) for ordered questions with weight 1. The main comparison uses original examples only. Keep the data order, head initialisation, optimisation and tuning budget matched within each seed. Do not inherit fitted temperatures.
4. Fit one positive [temperature per question type](https://proceedings.mlr.press/v70/guo17a.html) on calibration cases only, minimising soft cross-entropy. Report raw and calibrated metrics. A missing type, non-finite temperature or invalid distribution blocks a calibrated release.

### Optional consistency experiment after replication

At 25M compare original-only training, supervised training on both original and reordered views, and the **same two views** with symmetric KL divergence weighted 0.5. Align option probabilities by action ID first. Average the supervised loss over views **within each question**, then over questions so ordinal examples retain their weight. Reuse permutations and batches across the two paired runs. Exclude renaming here and evaluate it separately. Count the extra encoder work.

### Optional RLCD-style experiment on the supervised checkpoint

The [current reward](nanojev/losses.py) uses log score minus Brier for unordered decisions and negative RPS for ordered scores. This follows a public description of reinforcement learning for calibrated decisions (RLCD) with a different reward from Laya. Full targets are available, so the comparison tests **how to estimate the gradient** of the same noisy objective. It cannot establish that learning from partial feedback beats supervision.

Fork the 25M decision run after update 600, restoring identical model, optimiser, scheduler, batch sequence and random state. Retain a complete update-600 checkpoint for each of the first trajectory’s three 25M decision runs during the core stage. The ordinary last 300 updates are the supervised control. Compare two additional 300-update continuations.

| Continuation | Training signal |
|---|---|
| Supervised | Continue the base objective unchanged |
| Direct gradient | Add the negative mean reward and backpropagate through the noisy logits |
| Gaussian REINFORCE | Add a score-function estimate of the gradient of the same negative expected reward |

Match the auxiliary weight (0.2), Gaussian standard deviation (1), eight draws, noise tensors, batch order and learning rates for the latter two. Reuse encoder logits for all draws. Keep padded options masked. For REINFORCE, subtract the mean reward of the **other seven** draws from each reward. Including the draw itself scales the expected gradient by 7/8 under independent sampling.

Before training, compare repeated toy estimates with a high-sample direct reference. Check direction, variance, finite values and zero padded gradients. Log actual reward, gradient variance, wall time and downstream quality. The surrogate loss value is not a reward measurement. See the [gradient estimation review](https://www.jmlr.org/papers/v21/19-346.html).

## 6. Experiment budget

Run the comparisons in order. The first trajectory supplies all four scratch checkpoints. Use fine-tuning seeds 1234, 2345 and 3456, with identical data order and head initialisation within each matched comparison. Keep the split manifest fixed throughout.

| Stage | Comparison | Extra decision updates | Running total |
|---|---|---:|---:|
| Feasibility | Verify fixtures, baselines and timing on development inputs | Diagnostic only | 0 |
| Core endpoints | Initial, 25M and pretrained Ettin-17M, first fine-tuning seed | 5,175 | 5,175 |
| Core repeats | Initial and 25M, two additional fine-tuning seeds each | 6,900 | 12,075 |
| Core learning curve | 5M and 10M, first fine-tuning seed only | 3,450 | 15,525 |
| Replication | Second trajectory’s own initial and 25M weights, three paired fine-tuning seeds | 10,350 | 25,875 |
| Additional diagnostics | Complex rules, paraphrases and candidate omission on frozen models | 0 | 25,875 |
| Consistency | Two new 25M runs per seed on the first trajectory | 10,350 | 36,225 |
| RLCD | Two extra 575-step continuations per seed from step 1,150 on the first trajectory | 3,450 | 39,675 |

The table counts neural decision-training updates only. Charge for diagnostics, baseline fitting, pretraining, evaluation and retries separately. Each pretraining trajectory costs 3,052 MLM updates. Paired-view updates can take more time than ordinary ones.

**Core report.** Report the paired endpoint comparison across three seeds and the four-point curve for the first seed. Plot that seed at all four checkpoints, including the endpoints, so changing the number of seeds cannot explain the shape. Show the three-seed endpoint summaries separately. Treat the curve as exploratory. If the checkpoints or repeats do not fit, report exactly which comparisons finished and label the study partial.

**Independent replication.** Freeze the repeat protocol before inspecting final results. Use pretraining seed 5678 for a fresh initialisation, window order and masking stream. Hold the training corpus, validation windows, tokenizer, architecture, schedules, downstream seeds and evaluation groups fixed. Reuse the first run’s token shards. Compare the new 25M checkpoint to its own step zero. Report each trajectory’s effect and interval separately, including disagreement. Two runs provide a replication check with limited information about pretraining variance.

**Later experiments.** Decide which extensions fit using diagnostic timing and the research question. Run the additional rule checks first, then consistency training. Reserve the RLCD comparison for a separate optimisation question. Preserve the original supervised parent when testing RLCD. Select no experiments on the basis of a favourable test score. A single-seed secondary result remains exploratory.

**Scaling decision.** If fixed-window MLM validation loss continues to decrease over the final two intervals and validation decisions still improve, consider 50M positions at the same context. Consider 100M only after repeating that check at 50M. Specify any continuation schedule before running it and report it separately from the original curve. A flat or deteriorating curve warrants checking data, masking, optimisation and evidence truncation first. An optional data-quality check can compare the mix with FineWeb-Edu alone at matched 10M positions. Longer contexts, larger models and a 30B teacher remain outside the initial study.

## 7. Evaluation

Freeze model choices, prediction rules, metrics, split hashes and comparisons before opening any final set. Record the protocol for any later replication before the first final evaluation. Score each locked model once per final suite, save per-case probabilities and derive tables from those records. Document any invalidated evaluation and its reason. Use a fresh untouched set for claims following test-informed changes.

**Primary result.** For each fine-tuning seed on the first trajectory, subtract step-zero paired accuracy from 25M paired accuracy on the same 400 rule reversals. A success requires both actions to match the independent rule evaluator. Score forced choices for every pair. Missing or invalid answers count as failures. The optional abstention policy cannot remove difficult pairs from the denominator.

Average the three paired differences. Form a 95% interval with 10,000 paired bootstrap resamples of the 400 complete groups within family, keeping all variants and models together and averaging over the same seeds. Show each seed, its range, family counts and the two marginal accuracies. This interval captures case variability conditional on these runs and fixed rule templates. Also resample by template group when there are enough independent templates. Report seed spread separately. Do not infer population-wide certainty from three fine-tuning seeds and one pretraining trajectory.

- **Support** requires an observed gain of at least 5 points and a lower interval bound above zero. Claim a gain of at least 5 points with interval support only if the lower bound also reaches 5. If the upper bound is below 5 points, the useful effect is unsupported. If it is below zero, report a regression. Otherwise label the result inconclusive.
- **Evidence use.** Report the fraction of groups with all six decisions correct, the two fixed-outcome pair scores, accuracy after the edit conditional on a correct original and the same-outcome edit score. For independent uniform binary guesses, the reference rates are 25% for the reversal pair and 1.5625% for all six. Correlated predictions need not follow those rates.
- **Limit the claim.** To conclude that pretraining improved the use of both facts and rules, require a gain on the primary comparison and on the fraction of groups answered perfectly. Compare the full model with the state-withheld and definition-withheld controls and show paired intervals. If shortcuts explain the gain or uncertainty remains large, report the observed scores without claiming rule understanding.
- **Reporting safeguard (20 December 2026).** Keep the primary test unchanged. Only describe results as consistent with improved evidence use after a complete study with valid crossed responses in both endpoints and required controls. Require primary support and positive lower 95% bounds for the all-six gain and both 25M scores against each withheld-input control. This is a conservative descriptive check. Inspect shortcut baselines and template sensitivity separately.
- **Secondary comparisons** are descriptive. Show effect sizes, uncertainty and all attempted comparisons. Pre-register any additional confirmatory tests and their multiple-comparison correction separately.

| Evaluation | Required report |
|---|---|
| Typed Decisions | Accuracy against the teacher's most probable option, KL from gold, multiclass Brier, ten-bin top-label expected calibration error (ECE) and expected-level mean absolute error for scores. Break down by workflow and type. Bootstrap the 400 cases, keeping their five decisions together. |
| Presentation | Separate reorder, rename, misleading-name and typo results. Report action flips, clean and perturbed accuracy, and mean total variation distance after aligning action IDs. |
| Probability quality | Raw and calibrated reliability plots, Brier, KL, ECE and area under the ROC curve for separating correct from incorrect answers. Report undefined metrics and counts for empty or single-class groups. Use maximum probability for top-label confidence. The API's chance-adjusted confidence is a different number. |
| Optional deferral | On each diagnostic suite choose a maximum-probability threshold targeting 80% coverage on its clean calibration cases. Freeze it, include ties and report actual coverage, error among accepted cases, rejection of valid inputs and detection of missing evidence or answers. Show risk versus coverage and the effect of typos. No accuracy guarantee. |
| Optional performance study | Warm up, then time identical requests with 1, 10 and 50 questions on pod CPU and GPU. Include tokenisation, synchronise GPU timing, and log median, p95, throughput, peak memory, model size, lengths, threads and hardware. Separate cold start and cached requests. |

Before reporting benchmark numbers, compare identical stored predictions with the [reference scorer](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/blob/main/bench/score_with_jobs.py), including ties, label order and `true/false` mapping. Require exact case and decision counts. Label custom metrics separately. Optional [JevBench](https://github.com/fstandhartinger/jevbench) evaluation uses a pinned public split, its own versioned method and explicit item counts. Only the maintainer can supply a sealed result. No comparison across versions.

## 8. Compute and stop rules

**Proposed cumulative ceilings, pending approval.** The first study stops at the core report. These are spending limits for planning, not forecasts. The amount actually authorised takes precedence. Count GPU rental, storage, setup, idle time, diagnostics, retries and all other billable usage.

| Stage | Total ceiling | Decision at the end of the stage |
|---|---:|---|
| Feasibility | 5 USD | Verify the pipeline, establish throughput and estimate the cost of the core study |
| Core | 10 USD | Finish the baselines, checkpoint comparisons, paired evaluation and short report. Stop here for review. |
| Replication | 15 USD | If approved and affordable, repeat the endpoint study with independent pretraining |
| Extensions | 20 USD | If approved, run only the highest-priority additions that fit the remaining budget |

**Time budget.** Aim for 30 hours of active work through the core report. Allocate 5 hours to the runner, 8 to benchmark construction and audit, 6 to correctness checks, 3 to monitoring, 4 to analysis and 4 to writing. Track hands-on time separately from unattended GPU time. At the limit, record results, gaps and remaining effort before expanding scope. Keep the time for analysis and reporting even if experiments must be reduced.

[Runpod's public price list](https://www.runpod.io/pricing) showed an RTX A5000 with 24 GB at 0.27 USD/hour on 19 December 2026. At that illustrative rate, five hours of GPU rental cost 1.35 USD. Neither completion time nor peak memory has been measured. Check the live rate, capacity and storage price and record them in [CHANGELOG.md](CHANGELOG.md) before an approved launch. Seek fresh approval for a cost increase.

1. **Keep the original location constraint.** All project tests, dataset processing, training, evaluation and inference run on Runpod. Use named tmux jobs, progress bars and persistent checkpoints. The Mac is for editing and Git. Avoid paid always-on demos.
2. **Measure before scaling.** Time setup and tokenisation separately. Measure the first 200 pretraining updates (1,638,400 positions), distinguishing warm-up and sustained throughput. Resume those exact training states or account for discarded diagnostic work explicitly. Time original-view training and evaluation separately. Profile paired and RLCD updates only if the corresponding extensions are approved. Measure peak memory at the longest intended sequence.
3. **Forecast each stage.** Divide remaining positions by measured positions/second. Add each remaining update count times its measured seconds/update, evaluation, checkpoint and setup time. Convert seconds to billed hours. Add storage and a 20% contingency on remaining costs. For example, 23,363,584 positions remain after 200 updates. At a hypothetical 10,000 positions/second, that portion alone takes about 39 minutes.
4. **Stop early.** Before each stage, compare actual spend plus forecast with the authorised ceiling. Cut extensions first. If the next stage no longer fits, save state and stop. Include the separate cost of the second pretraining run in the replication forecast. Set a time limit with shutdown margin, check costs at checkpoints, stop the pod on success or failure and verify its state. Track residual storage charges. Do not delete resources or results without approval.
5. **Recover safely.** Save atomically at least every 15 minutes and at stage boundaries. Preserve optimiser, scheduler, all random states, data position, config and revision. Verify a resumed diagnostic against uninterrupted steps. If exact replay is unavailable, label the restarted run and measure any repeated work.

**Amendment, 20 December 2026, before any paid run.** Made before any outcome was seen.

- **Chance floor.** A paired gain counts as rule following only when the 25M pair score's lower 95% bound is above chance, 0.25 for two independent guesses. Otherwise the verdict reads "gain without above-chance rule following" and evidence use is withheld. The primary gain criterion is unchanged.
- **Ettin control in feasibility.** Feasibility trains the Ettin control for the full 900 updates and scores it on development rules. Core starts only if its development pair score is above chance on the same test. Core reuses that verified run instead of training it again, so core trains 7,200 updates.
- **Provider stop time.** The off-pod watcher is replaced by RunPod's `stopAt`, set with the account key when the pod is created or started. The worker confirms it is within the budget before any work and stops its own pod when work ends. A test pod on 19 December 2026 showed that `stopAt` stops a pod on time and that a pod's own key can stop it but cannot change `stopAt`. The 20% contingency now applies to GPU time as well as fees. Billable hours and a worst-case spend floor come from the ledger, not from the operator.
- **Study identity.** The study directory depends only on code that can change a result, plus the lock file and config. Documents, tests and scripts no longer move it.
- **Meaning changes.** The 30-hour limit is now enforced as billable pod-hours from the ledger, not hands-on time; track hands-on time separately as before. `--spent` includes setup, and the ledger also charges each attempt from the pod's start, so setup can be counted twice. That errs on the safe side, and the ledger floor cannot be lowered.
- **Decision length, 640 tokens.** The first prepare attempt audited every decision input before any training or scoring. At 512 tokens, 103 of 15,616 inputs would have lost evidence: 62 in fit, 2 in val, 5 in calibration and 34 in test, with the longest at 632. Rule and routing suites peak at 89. The common limit is now 640, the smallest multiple of 64 that keeps every input whole. No rows were dropped. Only the timing profile changes.
- **Template balance.** With three threshold families and five final templates in blocks of four cases, the inclusive comparison splits 32/28 per template. That is the smallest possible imbalance, so it stays.

**Second amendment, 20 December 2026, after development feasibility and before any final scoring.** It was made after seeing development results. No final item had been scored.

- **Why.** Trained only on Typed Decisions, the pretrained Ettin control scored 0.00 on development rule pairs, against 0.25 for random guessing. It followed action names, not definitions: 95% of its answers flipped under misleading names, and removing the state changed nothing. Zero-shot transfer gave a floored primary outcome, so core could not answer the research question. The development suite also asked for bit positions that the tokenizer merges, for example `00001010` becomes `0000`, `101`, `0`, which the final suite never needs.
- **Training rules.** A training suite of 400 groups with the same twelve views uses the four final operators (amount limit, time window, difference limit and two required items) in twelve new domains, with new action names, prompts and wording. Its hidden-value views have no answer and are excluded, leaving 4,400 labelled questions with one-hot targets. It uses its own random stream, so the final, calibration, routing and Typed Decisions files are byte-identical to before. Prepare refuses to continue if any domain, action name, prompt, masked policy wording or 13-word span is shared with the development, calibration or final suites. Every suite shares by design the two option definitions, the closing sentence "Follow the definitions even if names conflict.", the "Reference N. Recorded" state prefix and the four typo spellings. Training reuses the operators, so 10 of the 395 distinct final numeric designs (operator, fact, limit) also occur in training. Report the primary pair score again on the final groups whose design never occurs in training, as a sensitivity check.
- **Training schedule.** Every arm trains on the 4,800 Typed Decisions fit questions and the 4,400 training rules, shuffled together. Three epochs at batch 16 give 1,725 updates per run. Everything else stays matched across arms. RLCD branches at step 1,150 and continues 575 steps.
- **Development gate.** The flag suite is replaced by the four final operators in four development-only domains, with a third wording shared with neither training nor final. Calibration is unchanged and stays out of the gate.
- **Question.** Given fixed decision training that includes rule supervision in other domains and wordings, does 25M-position MLM pretraining improve paired rule-reversal accuracy on unseen-domain final rules? The 5-point threshold, chance floor and analysis are unchanged.
- **One attempt.** This configuration is fixed in advance, with no tuning. Feasibility reruns once. If the Ettin control's development pair lower bound is still not above 0.25, the study stops and reports the negative result. Every pilot is recorded.

### Feasibility result, 20 December 2026

The single attempt under the second amendment failed the gate, so the study stops here. Core, replication and every later stage stay off. No final, calibration or held-out Typed Decisions test item was scored.

| Run | Prepare manifest | Feasibility manifest | Ettin dev pair accuracy | 95% interval | Chance |
|---|---|---|---:|---|---:|
| Before the second amendment | `c03c0a85…` | `491a10e5…` | 0.000 | 0.000 to 0.000 | 0.25 |
| After the second amendment | `8291145f…` | `00343076…` | 0.025 | 0.000 to 0.062 | 0.25 |

- **No rule reading.** After 1,725 updates with rule supervision, the Ettin control answered 51% of original and 51% of edited development questions correctly and gave the same answer to both in 51% of groups. Removing the state or the definitions barely changed this. It got all six views right in no group.
- **Typed Decisions did train.** Validation teacher agreement reached 65% at step 1,150, against 32% for the 20-step pilot of the initial encoder.
- **Not measured.** Accuracy on the training rules themselves was not recorded. The result cannot separate a failure to fit rule supervision from a failure to transfer it to new domains and wording.
- **Reading.** Under this recipe, a 17M encoder, even one pretrained on 2T tokens, does not learn to apply threshold, window, difference and document rules from their wording. Whether MLM pretraining helps rule following therefore cannot be measured at this scale. A future study would need a model that clears the development gate first, for example a larger encoder or more rule supervision, under a new pre-registration.
- **Cost.** Prepare and feasibility across both attempts cost about 1.19 USD of the 5 USD ceiling.

## 9. Implementation plan

**Implementation status.** The [mini configuration](configs/mini.yaml), [runner](mini/run.py) and [lockfile](uv.lock) are in the study handoff. Acceptance checks that require execution are pending. The legacy [smoke configuration](legacy/configs/smoke.yaml) still loads a 30B teacher via the [full runner](legacy/scripts/run_all.sh). Running it as written would spend compute outside this design.

| Milestone | Required changes and acceptance check |
|---|---|
| 0 · Freeze the study | Record hypotheses, effect threshold, data manifest, exclusions, seed list, budget and analysis plan before training. Date amendments. Prepare a minimal locked environment, proposed `configs/mini.yaml` and dedicated runner. A dry run must list only requested stages and costs. Replace the [exactly-three-config assertion](tests/test_pipeline.py) with schema and capability checks. |
| 1 · Verify correctness | On approved compute, run the existing suite first. Verify real tokenizer IDs, transformer parity, padding, finite gradients, option remapping, temperature fitting, reference metrics and a tiny overfit. Add end-to-end fixtures from raw rows to saved and reloaded predictions. No training beyond diagnostics until these pass. |
| 2 · Isolate data and runs | Validate the core generator and both scorers, freeze the splits, run the §4 baselines on development data and check overlap before pretraining. Extend [decision training](decision/train.py) for fixed manifests, calibration-only data and controlled continuations. Change [Gate C](legacy/scripts/check_gates.py) to validation only. Remove test calls from the pretraining decision path. Fail closed on missing data, mismatched hashes, empty batches and non-finite scores. |
| 3 · Pretrain the core encoder | Add a step-zero snapshot and fixed validation protocol to [pretraining](pretrain/train.py). Separate timing artefacts from production checkpoints. Record masked loss, gradient norms, learning rate, positions/second and memory. Confirm checkpoint reload and falling validation loss before extensions. |
| 4 · Run matched comparisons | Implement isolated perturbations in [formatting](nanojev/format.py) and [probes](legacy/evals/probes.py). The current flag removes augmented supervision together with KL. The current `td` route runs only one stage with zero RLCD weight. Complete the core rows in §6 first. Implement the optional training branches only after replication and approval. |
| 5 · Evaluate and report | Lock the calibrated models and any enabled abstention rules. Score the frozen suites, save predictions and produce cost-aware reports. Generate all figures from logged records. Verify inference from a clean environment, including invalid schemas, empty questions, duplicate labels, unsupported lengths and deterministic option mapping. |
| 6 · Harden older paths before reuse | [Teacher calibration](legacy/data/calibrate.py) must require sufficient accepted gold rows in both halves and finite metrics. Empty ECE must fail. [Contamination checks](legacy/data/contamination.py) need required-file assertions and documented coverage. These legacy tasks do not justify running a teacher for the mini study. |

**Run identity.** Create a unique directory from the run name, seed, code revision and dirty diff hash, resolved configuration, split and data hashes, model revision and parent checkpoint. Verify output hashes before reusing a completed stage. A marker file alone is insufficient. Record dependencies, device, driver, timestamps, actual cost, failures and exclusions. Keep logs local to the approved run environment by default.

## 10. Deliverables

**Core completion.** Deliver a reproducible training and evaluation command, checked split manifests, generator and baseline tests, a minimal inference example, saved predictions, cost ledger and short research report. Include the learning curve, the primary and six-decision results with intervals, per-family failures and a comparison with simple baselines. Negative and inconclusive findings are valid outcomes.

**After research validation.** Review the core report and replication status before investing in an API, INT8 quantisation, interactive demo or public release. The following portfolio goals and release checklist apply to later work. Document deferred experiments explicitly.

| Area | Evidence a reader should be able to inspect |
|---|---|
| NLP research engineering | Paired generator, deterministic answers, shortcut controls, executable evaluation and concrete failures grouped by cause |
| ML engineering | Locked dependencies, one-command reproduction, test reports, validated inference API, interactive demo and measured CPU/GPU performance |
| Pretraining | Model and tokenizer provenance, fixed-context MLM curves, checkpoint comparisons, actual throughput and a profiled bottleneck with a matched before/after measurement |
| RL and post-training | Reward derivation, gradient checks, matched continuations and a comparison of calibration, variance, runtime and outcome quality |
| PhD preparation | Dated protocol, closest-work comparison, uncertainty, limitations, negative findings and a short research report explaining what the evidence changes |

### Release checklist

- [ ] **Repository.** Update the README around the measured small run, add an architecture diagram, show a minimal inference example and link the configuration, environment lock, data recipe, licence file and attribution. Include a clean reproduction command and expected outputs. Verify from a fresh checkout.
- [ ] **Automated checks.** Provide a lightweight test job and a pod-only integration job. Use an approved Runpod runner for project execution. CI configuration, additional permissions and spending require separate approval.
- [ ] **Inference.** Provide a local-to-the-pod demo where a reader can edit the refund rule, reorder or rename options, hide evidence and inspect raw and calibrated probabilities. Include a view of how option markers become answers and show abstention separately. Publish a recorded example if hosting would incur cost.
- [ ] **Efficiency.** Profile training and inference before optimising. Compare FP32 and CPU INT8 linear layers on the same requests and hardware. Report package size, memory, p50/p95 latency, accuracy, Brier and action disagreements. Keep FP32 as the reference. Release INT8 only if it offers a measured benefit with documented trade-offs.
- [ ] **Results.** Include a learning curve, paired rule accuracy by family, probability drift by perturbation, calibration plots, risk–coverage curves, ablation table and total compute ledger. Provide per-seed results and a private-to-public review of prediction records before sharing.
- [ ] **Research report.** Cover the question, related work, methods, primary result, failure cases, uncertainty, compute and limitations. Use the [NeurIPS reproducibility checklist](https://neurips.cc/public/guides/PaperChecklist). Prepare a shorter technical article and a profile summary using measured claims only.
- [ ] **Release review.** Verify redistribution rights, remove private material from the release candidate, document intended use, restricted scope and known failures in a model card. Prepare separate base and specialist checkpoints with checksums. Obtain independent review before any public claim. GitHub, Hugging Face, deployments and submissions each require explicit approval.

**Decision after the study.** If name removal explains most gains, prefer the simpler input format. If the model stays consistent but fails changed rules, investigate evidence use before increasing size. If direct optimisation matches RLCD, report the simpler method and its cost. If calibration fails under shift, restrict the demo's claims to the evaluated conditions. Scale only when a documented failure or uncertainty makes the next run informative.
