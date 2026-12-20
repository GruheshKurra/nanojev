# nanoJev

**When does a small encoder learn to follow a changed rule?**

A £75 refund qualifies under a £100 limit. Change the limit to £50 and the answer changes. Now ask both questions again with £25, then £125. A model that ignores the amount can get the first pair right and still fail the six-question check.

[Study protocol](PRD.md) · [Mini config](configs/mini.yaml) · [Runner](mini/run.py) · [Locked dependencies](uv.lock) · [Licence](LICENSE)

**Implementation status** — The v0.3 runner and checks are written. No training, measured cost, GPU timing, accuracy or release is claimed. See the dated implementation notes in [CHANGELOG.md](CHANGELOG.md). All tests, data work and model execution belong on a separately approved RunPod machine. Shutdown supervision runs independently.

## Study design

```mermaid
flowchart LR
  D[Pinned document mix] --> M[17M masked encoder]
  M --> S[Initial · 5M · 10M · 25M]
  E[Pretrained Ettin] --> H[Shared option scorer]
  S --> H
  T[Typed Decisions fit cases] --> H
  H --> C[Per-type calibration]
  C --> L[Locked models]
  L --> R[Paired policies]
  L --> A[Teacher agreement]
  R --> P[Private report]
  A --> P
```

- [Data](mini/data.py) pins the tokenizer, weights and three datasets. FineWeb-Edu and English Wikipedia are sampled 90/10 by document. The manifest records actual token fractions, document hashes, 200,000 held-out positions, exclusions and the 25M training positions on disk. Windows are sampled with replacement. The [private corpus cache](mini/corpus.py) supports interrupted preparation. It retains compressed source text and tokens on the study volume. Exclude it from every public export.
- [Training](mini/train.py) processes 25,001,984 positions in 3,052 updates at length 256. The decision model encodes one state and question per sequence and scores a marker at each option. Each of 960 fit cases contributes five questions. Validation, calibration and official test contain 120, 120 and 400 separate cases.
- [Policies](mini/benchmark.py) cross two rules with three facts. The four final families cover refund thresholds, dispatch windows, reserved stock and document sets. Separate code checks the rendered text. Development and calibration use different operations and templates. The final suite contains 400 groups, each with 12 inputs. The primary outcome requires both decisions in the reversal pair. The six-way check, name, definition and state ablations and [non-neural controls](mini/baselines.py) test shortcuts.
- [Evaluation](mini/evaluate.py) freezes the comparison before scoring. The endpoint effect averages within-seed differences across three seeds. [Inference statistics](mini/metrics.py) use 10,000 paired resamples within family, with a separate shared-template sensitivity check. A useful observed gain requires at least five percentage points and a positive lower interval bound. Interpret the four-point curve for seed 1234 separately. This interval describes variation over cases for the fixed trajectory. Replication reports a separate result for the second pretraining seed.
- **Chance floor.** A gain counts as rule following only when the 25M pair score's lower 95% bound is above chance (0.25 for two independent guesses). Otherwise the verdict is "gain without above-chance rule following". Feasibility applies the same test to the trained Ettin control on development rules before core may start.
- **Evidence use** has its own descriptive verdict. It requires a complete study, valid answers for the six crossed questions, primary support, a 25M pair score above chance and positive lower 95% bounds for the all-six gain and for both endpoint scores against each of the state-withheld and definition-withheld controls at 25M. A paired gain alone supports no claim about using evidence. Inspect shortcuts and template sensitivity before interpreting these synthetic results.
- The Typed Decisions score measures agreement with teacher labels. The local named-label implementation checks stored predictions against the scoring and ECE kernels from the [published scorer](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/blob/46f05ba64c502a7b9a12ce44be2c9053ab52d62f/bench/score_with_jobs.py). It preserves gold key order for ties. The upstream service is never launched.

## Before any paid work

**Stopped, 20 December 2026.** The feasibility gate failed twice and the study ended with a negative result; see the [PRD result](PRD.md#feasibility-result-20-december-2026). The steps below are kept for reference. Prepare and feasibility share the proposed **$5 cumulative ceiling**. They require explicit approval. The later $10 ceiling includes everything already spent. Neither figure is a runtime estimate. Keep all later stages off.

1. Verify the exact revision and file set. A fresh clone of the old base lacks the mini study. For an uncommitted handoff use a matching clean base, verify the supplied patch digest, then use `git apply --check --index "$PATCH"` and `git apply --index "$PATCH"`. Check `git ls-files --error-unmatch uv.lock configs/mini.yaml mini/run.py mini/supervisor.py tests/test_ops.py tests/test_hardening.py tests/test_scoring.py`. Keep the same checkout across stages.
2. The pinned public metadata for [Ettin](https://huggingface.co/jhu-clsp/ettin-encoder-17m/tree/987607455c61e7a5bbc85f7758e0512ea6d0ae4c), [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/46f05ba64c502a7b9a12ce44be2c9053ab52d62f), [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9) and [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa) was reachable at review. Downloads, tokenizer parity, data lengths, CUDA compatibility and actual throughput still require the approved pod.
3. The stop pathway was proved on 19 December 2026 on a community RTX 3070 pod for about 0.01 USD. A `stopAt` set with the account key stopped the pod on time. The pod's own key could read the pod and stop it, but RunPod refused it a `stopAt` change (403).

## Reproduction on approved compute

Use a Git checkout on persistent storage, Linux x86-64, one CUDA GPU, Python 3.12, uv and a named tmux session. The mini path has no large teacher, W&B login, competitor installation, hosted job or public endpoint. The existing `scripts/pod_setup.sh`, `scripts/run_all.sh` and `configs/smoke.yaml` belong to the older, expensive experiments. Keep them separate.

Check source eligibility, the live GPU rate, storage, available credit, capacity and authorised limit first. Record them in [CHANGELOG.md](CHANGELOG.md). **Create the pod with `stopAt` already set** to a time the approval covers, so setup and a failed preflight are bounded too. RunPod stops the pod within about 90 seconds of that time, whatever happens on the pod. Verify actual shutdown and track residual storage.

```bash
uv sync --locked --python 3.12 --group dev
.venv/bin/python -m mini.run prepare
.venv/bin/python -m mini.run feasibility
```

Without `--execute`, the two runner commands print only their selected plans. Missing timings give an unknown forecast. `bash scripts/mini_checks.sh unit` runs anywhere; set `PYTHON` to use another interpreter, such as a local conda env. `bash scripts/mini_checks.sh integration` runs on the pod. The prepare stage already runs the suite and records JUnit output. Keep any standalone pod charges in cumulative spend.

| Stage | Work | Proposed cumulative ceiling |
|---|---|---|
| prepare | Tests, token audit, split manifests, generated cases, deduplication and tokenisation | $5 |
| feasibility | Fit controls, time 200 MLM steps, replay step 200, discard a 20-step decision pilot, train the Ettin control for 1,725 updates and check it is above chance on development rules | $5 |
| core | Resume at 200, reuse the Ettin control, run eight specialists for 13,800 updates, score and report | $10 |
| replication | Fresh MLM seed 5678 with the same corpus and six endpoint runs | $15 |
| diagnostics | Frozen model, compound policies, omission and threshold evaluation | $20 |
| consistency | Reordered supervision with and without a symmetric KL penalty | $20 |
| rlcd | Direct and leave-one-out Gaussian estimates from each saved supervised step 1,150 | $20 |

**Stop after each stage.** The ceilings are proposals. Each invocation requires a current approval and the actual bill so far. Work through the table in order. The ledger counts billable hours; prepare, feasibility and core must finish within 30. Later stages stay inactive until the preceding results have been reviewed and the stage is approved.

### Shutdown and billing

RunPod's `stopAt` is the hard deadline. **Set it with your account key whenever you create or start the pod**, for example `{"action": "start", "stopAt": ...}`. A pod's own key cannot change it. The [guard](mini/supervisor.py) uses the pod's own `RUNPOD_API_KEY`, which RunPod sets inside every pod, and never writes it anywhere. Before any work it:

1. reads the pod's live hourly cost and refuses if it exceeds `--rate`, or if the pod is locked;
2. reads `stopAt` and refuses unless it is set, at least five minutes away and no later than the budget deadline. The error names the latest allowed time.

The worker's own alarm stops work a minute before `stopAt`. When work ends, or fails, the worker stops its own pod at once. If that call fails, `stopAt` still applies. Review the results from the persistent volume afterwards.

The deadline already includes a 20% contingency on GPU time and fees plus 90 seconds of provider lag. Each attempt is recorded in the shared `ledger.jsonl` with its rate, start and final stop time. That gives a worst-case charge per attempt. At the next launch, `--spent` is the actual cumulative bill from the RunPod console, including storage. It is recorded against the last attempt but never accepted below the ledger's worst case. `python -m mini.supervisor` prints the ledger's spend floor and billable hours.

An attempt that went over its approval blocks every stage until you review it and launch with `--reviewed-overrun "$ATTEMPT" "$NOTE"`. The note is stored in the ledger.

[Storage can still accrue after shutdown](https://docs.runpod.io/pods/manage-pods). A low balance also stops the pod, which the checkpoints survive.

### Stage command

On the pod, use the named tmux session and the matching budget. Set `SPENT` to the actual cumulative bill at launch, including setup. Avoid counting past costs again as future fees.

```bash
.venv/bin/python -m mini.run "$STAGE" --execute \
  --approved-usd "$APPROVED" --spent "$SPENT" --rate "$HOURLY" \
  --storage "$REMAINING_FEES" \
  --overhead-s "$OVERHEAD" --positions-s "$POSITIONS_PER_SECOND" \
  --update-s "$SECONDS_PER_DECISION_UPDATE" --evaluation-s "$TOTAL_EVAL_SECONDS" \
  "${STAGE_FLAGS[@]}"
```

1. For prepare, use an empty Bash array `STAGE_FLAGS=()`. Put setup, tests, downloads, tokenisation, baseline costs, checkpoint I/O, retries, idle time and at least 120 seconds of shutdown margin in the overhead estimate as applicable. Enter zero for unused throughput, update and evaluation fields. Funding checks add 20% to GPU time and remaining costs.
2. Review `prepare/audit.json`, `split.json`, `templates.json`, `sources.json`, `corpus.json` and every `review-*.jsonl` sample. Inspect ten complete groups per family, boundary cases and every cross-split overlap. Exclude confirmed copies, resolve ambiguity and record any protocol amendment before regenerating. Never choose exclusions using final outcomes. If 512 tokens would truncate evidence, amend the common length and reprofile before proceeding. The common limit cannot exceed the [Ettin configuration](https://huggingface.co/jhu-clsp/ettin-encoder-17m/blob/main/config.json) of 7,999 positions.
3. For feasibility and every subsequent stage, set `STAGE_FLAGS=(--audit "$PREPARE_SHA256")` using the printed prepare completion hash only after that review. Supply conservative pilot estimates for feasibility. Stop and inspect `feasibility/timing.json`, `replay.json`, `floor.json`, the development report and `core-forecast.json`. Core refuses to start unless the lower 95% bound of the Ettin control's development pair accuracy is above chance (0.25). The provisional forecast uses 23,363,584 remaining positions and 13,800 updates. It scales one 80-group development evaluation to 400 groups per model, uses validation time as a calibration proxy and carries forward the pilot rates, fees and overhead. Replace estimates with the reconciled bill, current fees and conservative overhead before any core decision. For core and replication, include final evaluation, MLM validation, calibration, ablations and analysis in `TOTAL_EVAL_SECONDS`. The execution check adds remaining specialist validation passes separately and reserves at least the scaled pilot estimate for full runs. Re-estimate paired and noisy updates separately.
4. From core onwards append `STAGE_FLAGS+=(--open-final)` only after freezing choices, the replication plan and prediction rules. The runner locks the actual model hashes before accessing final scores. Audit access to held-out text for leakage and lengths is separate from model scoring.
5. The persistent study directory is under `/workspace/nanojev-results/mini/`. Source, revision, config, parent manifests and checkpoint identities protect stage reuse. Preserve the checkout, data and runtime across retries. Reconcile spend before resuming. The initial plan quotes the full stage. Execution credits verified checkpoint progress and forecasts remaining work again at checkpoints, including measured slowdowns. A broken prediction seal or an opened suite without a seal requires review and a recorded invalidation reason. Never silently repeat a final evaluation.
6. To finish an interrupted core or replication study early, add `--close-partial` with final scoring approval. This permanently closes the study, scores every completed run in order and blocks extensions. At least the first matched endpoint pair must exist. Unmatched seeds stay out of the paired estimate. The report lists missing runs.
7. After each attempt, confirm in the RunPod console that the pod stopped, and note the bill for the next launch. Keep the stopped pod off during review. The pod stops itself when work ends, so keep the checkout and results on the persistent volume and review them after a fresh start with a short `stopAt`. The study directory depends only on code that can change a result (`mini`, `nanojev`, `decision`, `pretrain`, the lock file and config), so editing documents, tests or scripts never strands paid outputs. The corpus cache is shared under `/workspace/nanojev-results/mini/cache/` and keyed by its sources, seed and tokenizer.

**Feasibility exit criteria.** Review the test report, token and overlap audit, exact replay of weights, optimiser and random state, peak memory at the longest input, development controls and scoring, costs, verified shutdown and remaining active time. Keep final evaluation closed. Any failure, uncertainty about shutdown or unaffordable forecast means stop. Even a clean pilot needs a new decision before core.

## Outputs and inference

Each stage records inputs, runtime and completion checksums. Training files include optimiser and random state, schedules and absolute batch positions. `ledger.jsonl` tracks each attempt's rate and provider stop time, actual spend to date, failures, partial arms and forecasts. Reconcile the actual final bill separately. [Reports](mini/report.py) derive from the saved records. Inspect `core/report.md`, `effects.json`, `baselines.json`, `curve.png`, `mlm.png` and each arm's metrics, predictions and plots. All remain private by default.

After core, obtain separate approval and use the verified study directory. Planning is the default. For execution include a positive evaluation allowance for the entire interactive or profiling session. The example returns marker positions, raw and calibrated probabilities, a selected action and a separate abstention flag.

```bash
.venv/bin/python -m mini.demo "$STUDY"
.venv/bin/python -m mini.demo "$STUDY" --interactive --execute \
  --approved-usd "$APPROVED" --spent "$SPENT" --rate "$HOURLY" \
  --storage "$REMAINING_FEES" \
  --overhead-s "$OVERHEAD" --evaluation-s "$TOTAL_EVAL_SECONDS"
```

Enter `{"limit":50,"amount":75,"reorder":true,"neutral":true}` or use `"amount":null` to withhold evidence. The [Python API](nanojev/predict.py) defaults to forced decisions. Add `--deferral` after diagnostics for a frozen confidence threshold. This heuristic can miss missing evidence. After replication and separate approval, `--profile "$NEW_PRIVATE_REPORT"` compares CPU FP32, CPU dynamic INT8 and GPU autocast on the same requests and validation split. Replace `--interactive` with the profile flag and choose a fresh JSON file directly under `/workspace/nanojev-results/mini/profiles/`. The profile records an uncached request, warmed timings, token lengths and forward counts. CPU memory high-water marks are process-wide.

Longer pretraining, bigger models, new datasets, a hosted API, automated CI activation and publication need separate decisions. Before sharing anything, verify licences and attribution, inspect private examples, document limitations and negative results, independently review claims and prepare a model card based on actual evidence.

## Licence

[Apache-2.0](LICENSE) for the code. Training data keeps each source's own licence.

The mini study uses JHU CLSP's Ettin-17M tokenizer and control (MIT), the two pretraining sources and Typed Decisions. See the pinned revisions in [mini.yaml](configs/mini.yaml). Verify eligibility before use and again before any release. The other sources below belong to the older pipelines.

### Decision training data

| Source | Used for | Licence |
|---|---|---|
| `tau/commonsense_qa` | `choice`, commonsense | MIT |
| `stanfordnlp/snli` | `choice` and `noul`, NLI | CC-BY-SA-4.0 |
| `google/boolq` | `noul`, reading | CC-BY-SA-3.0 |
| `clinc/clinc_oos` | `choice`, intent | CC-BY-3.0 |
| `google-research-datasets/go_emotions` | `choice`, emotion | Apache-2.0 |
| `google/civil_comments` | `noul` and `score`, toxicity | CC0-1.0 |
| Synthetic states and questions | all three types | Generated by the teacher below |
| `RedHatAI/Qwen3-30B-A3B-quantized.w4a16` (teacher, POC) | soft labels | Apache-2.0 |
| `Qwen/Qwen3-30B-A3B` (teacher, full) | soft labels | Apache-2.0 |

The two CC-BY-SA sets need a decision before weights are released. The plan allows licences that permit commercial use, and share-alike does. Whether share-alike reaches model weights isn't settled, so this needs a proper read at release time.

### Pretraining data

| Source | Licence |
|---|---|
| `HuggingFaceFW/fineweb-edu` | ODC-By |
| `wikimedia/wikipedia` (`20231101.en`) | CC-BY-SA-3.0, GFDL |

### Mini and the legacy TD variant

| Source | Licence |
|---|---|
| `LocalLLaMA/typed-decisions`, train split | Apache-2.0 |

### Evaluation sources

| Source | Licence |
|---|---|
| `LocalLLaMA/typed-decisions`, test split | Apache-2.0 |
| JevBench public split | MIT per each item's provenance field |
| `PolyAI/banking77` | CC-BY-4.0 |
| `AreLit/PhishNChips` | listed as "other"; read the terms before publishing numbers |
| `nyu-mll/glue` (probe only) | listed as "other" |

### Left out on purpose

- `SetFit/sst5`: no licence in its metadata.
- `stanfordnlp/imdb`: licence listed as "other".
- ANLI and `Tobi-Bueck/customer-support-tickets`: CC-BY-NC, which the plan excludes.
