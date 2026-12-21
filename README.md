# nanoJev

**When does a small encoder learn to follow a changed rule?**

A £75 refund qualifies under a £100 limit. Change the limit to £50 and the answer changes. Now ask both questions again with £25, then £125. A model that ignores the amount can get the first pair right and still fail the six-question check.

[Study protocol](PRD.md) · [Changelog](CHANGELOG.md) · [Mini config](configs/mini.yaml) · [Licence](LICENSE)

## Status

**Stopped at the feasibility gate on 20 December 2026, with a negative result.**

Before comparing my own checkpoints, the gate trains a pretrained Ettin-17M control and checks that it can follow rules on development cases. It failed twice, so the main study never ran.

| Attempt | Ettin pair accuracy | 95% interval | Chance |
|---|---:|---|---:|
| Typed Decisions training only | 0.000 | 0.000 to 0.000 | 0.25 |
| With rule training added | 0.025 | 0.000 to 0.062 | 0.25 |

- **What ran.** Prepare and feasibility, twice. Feasibility times 200 pretraining steps, runs a 20-step decision pilot and trains the Ettin control for 1,725 updates.
- **What never ran.** The 25M-position pretraining run and the checkpoint comparison. No final, calibration or Typed Decisions test item was scored. No nanoJev model has a score.
- **What the control did.** After rule training it got 51% of original and 51% of edited questions right, and all six views right in no group. Removing the state or the definitions barely changed its answers.
- **Typed Decisions did train.** Validation agreement with the teacher reached 65% at step 1,150, against 32% for the 20-step pilot of the untrained encoder.
- **Not measured.** Accuracy on the training rules. The result can't separate failing to fit the rule data from failing to transfer it.
- **Cost.** About 1.19 USD of the 5 USD ceiling.

The full record is in the [PRD result](PRD.md#feasibility-result-20-december-2026).

## The question

1. Take one encoder of about 17M parameters (7 layers, width 256) with the Ettin tokenizer.
2. Pretrain it from random weights with masked language modelling on FineWeb-Edu and English Wikipedia.
3. Save it at 0, 5M, 10M and 25M token positions.
4. Give every checkpoint identical decision training: 4,800 Typed Decisions questions and 4,400 training rules, 1,725 updates.
5. Test each one on rules in domains and wording it has never seen.

Does more pretraining make the model better at following a rule that changes? The planned threshold was a gain of 5 points at 25M over step zero, across three fine-tuning seeds, with a 95% lower bound above zero.

## How a rule group is scored

The final suite has 400 groups in four families: refund limits, dispatch windows, reserved stock and document sets. Each group crosses two rules with three facts, which gives six decisions.

- **Pair score.** Both the original decision and the decision under the reversed rule are right. Two independent guesses give 0.25.
- **All-six score.** All six crossed decisions are right. Guessing gives 1 in 64.
- **Other views.** Reordered options, neutral names, misleading names, a typo, a rule edit that keeps the outcome and a hidden fact. Each group has 12 inputs.

The gate needs the control's pair score to have a 95% lower bound above 0.25. A gain only counts as rule following under the same test.

## What is in the repo

| Path | Contents |
|---|---|
| `nanojev/` | Encoder, option-scoring head, losses, input format, metrics and inference |
| `pretrain/` | Masked language modelling data and training loop |
| `mini/` | The study: data, rule benchmark, training, evaluation, report, budget and pod guard |
| `configs/mini.yaml` | Pinned models, datasets, seeds and settings |
| `decision/` | Decision training code, shared with the older pipeline |
| `tests/` | Unit and integration tests |
| `scripts/mini_checks.sh` | Lint and test runner |
| `legacy/` | The older 68M and 150M pipeline and its original plan. See the note below. |

`mini/demo.py` and `nanojev/predict.py` need a finished core study, which doesn't exist yet.

## Run the checks

```bash
PYTHON=/path/to/python bash scripts/mini_checks.sh unit
```

This runs lint and the format, metric and loss tests on any machine. `bash scripts/mini_checks.sh integration` runs the full suite and belongs on the pod, inside tmux.

## Before any paid work

The study is stopped. This section stays for reference. Every paid stage needs explicit approval and the actual bill so far.

Use a Git checkout on persistent storage, Linux x86-64, one CUDA GPU, Python 3.12, uv and a named tmux session.

```bash
uv sync --locked --python 3.12 --group dev
.venv/bin/python -m mini.run prepare
.venv/bin/python -m mini.run feasibility
```

Without `--execute`, the runner only prints its plan. To run a stage:

```bash
.venv/bin/python -m mini.run "$STAGE" --execute \
  --approved-usd "$APPROVED" --spent "$SPENT" --rate "$HOURLY" \
  --storage "$REMAINING_FEES" \
  --overhead-s "$OVERHEAD" --positions-s "$POSITIONS_PER_SECOND" \
  --update-s "$SECONDS_PER_DECISION_UPDATE" --evaluation-s "$TOTAL_EVAL_SECONDS" \
  "${STAGE_FLAGS[@]}"
```

| Stage | Work | Proposed cumulative ceiling |
|---|---|---:|
| prepare | Tests, token audit, split manifests, generated cases and tokenisation | 5 USD |
| feasibility | Timing, replay check and the Ettin control gate | 5 USD |
| core | Pretraining, eight specialist runs, scoring and report | 10 USD |
| replication | A second pretraining seed with six endpoint runs | 15 USD |
| diagnostics, consistency, rlcd | Optional extensions | 20 USD |

**Rules that held up in practice.**

1. **Set `stopAt` when you create or start the pod**, using the account key. RunPod stops the pod within about 90 seconds of that time. A test on 19 December 2026 confirmed it. A pod's own key can stop the pod but can't change `stopAt`.
2. **The worker checks before it works.** It refuses to start if the live rate is above `--rate`, or if `stopAt` is missing or later than the budget allows. It stops its own pod when the work ends or fails.
3. **`--spent` is the real bill** from the RunPod console, storage included. `ledger.jsonl` records every attempt, and spend is never accepted below the ledger's worst case.
4. **Review prepare before feasibility.** Read the audit files, then pass `--audit "$PREPARE_SHA256"` to every later stage. Add `--open-final` only after freezing the models and prediction rules.
5. **An attempt that overran blocks every stage** until you launch with `--reviewed-overrun "$ATTEMPT" "$NOTE"`.
6. **Confirm the stop in the console** after each attempt. Storage still costs money after shutdown.

Results go to `/workspace/nanojev-results/mini/`. The full protocol is in [PRD section 8](PRD.md#8-compute-and-stop-rules).

**Older pipeline.** Everything in `legacy/` (`data/`, `evals/`, `scripts/`, the `smoke`, `poc` and `full` configs and [the original plan](legacy/ORIGINAL-PLAN.md)) belongs to the earlier 68M and 150M plan. They load a 30B teacher and would spend compute outside this study. The changelog records no run of them.

## Licence

[Apache-2.0](LICENSE) for the code. Each data source keeps its own licence. Revisions are pinned in [mini.yaml](configs/mini.yaml). Check the terms again before any release.

| Source | Used for | Licence |
|---|---|---|
| `jhu-clsp/ettin-encoder-17m` | Tokenizer and control | MIT |
| `LocalLLaMA/typed-decisions` | Decision training and test | Apache-2.0 |
| `HuggingFaceFW/fineweb-edu` | Pretraining | ODC-By |
| `wikimedia/wikipedia` (`20231101.en`) | Pretraining | CC-BY-SA-3.0, GFDL |

The older pipeline also names these sources.

| Source | Used for | Licence |
|---|---|---|
| `tau/commonsense_qa` | `choice` training | MIT |
| `stanfordnlp/snli` | `choice` and `noul` training | CC-BY-SA-4.0 |
| `google/boolq` | `noul` training | CC-BY-SA-3.0 |
| `clinc/clinc_oos` | `choice` training | CC-BY-3.0 |
| `google-research-datasets/go_emotions` | `choice` training | Apache-2.0 |
| `google/civil_comments` | `noul` and `score` training | CC0-1.0 |
| `Qwen/Qwen3-30B-A3B` and its `RedHatAI` quantised copy | Teacher labels | Apache-2.0 |
| JevBench public split | Evaluation | MIT per item |
| `PolyAI/banking77` | Evaluation | CC-BY-4.0 |
| `AreLit/PhishNChips` | Evaluation | Listed as "other". Read the terms before publishing numbers. |
| `nyu-mll/glue` | Encoder probe | Listed as "other" |

- **Share-alike.** The two CC-BY-SA training sets need a decision before any weights are released.
- **Left out on purpose.** `SetFit/sst5` has no licence in its metadata. `stanfordnlp/imdb` is listed as "other". ANLI and `Tobi-Bueck/customer-support-tickets` are CC-BY-NC.
