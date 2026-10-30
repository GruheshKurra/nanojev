# nanoJev

I'm building a small typed-decision model from scratch, in the style of Jev. You give it a state and some typed questions, and it returns one calibrated probability distribution per question in a single forward pass. There are three question types: `noul` (yes/no), `choice` (one of a list) and `score` (a point on an ordered scale).

The encoder starts from random weights. Every open Jev-style model I found fine-tunes someone else's backbone, and I want to see how far my own pretraining gets.

## Status

Nothing has been run yet. The code is written and every number under "Results" will come from a logged run. There are no results to report today.

The POC comes first. It is the same code as the full run with a smaller config. If everything goes well, I'll ask for GPU access for the complete run.

## POC and full run

Only the config changes between these two.

| | POC (`configs/poc.yaml`) | Full (`configs/full.yaml`) |
|---|---|---|
| GPU | one A40, 48 GB VRAM | one H100 or better |
| Encoder | 68,457,664 parameters, Ettin-68M shape | 149,655,232 parameters, Ettin-150M shape |
| Pretraining | 5B tokens | 110B tokens |
| Context | 512, extended to 1024 | 1024, extended to 8192 |
| Teacher | Qwen3-30B-A3B, 4-bit quantised | Qwen3-30B-A3B (second teacher to be decided) |
| Decision data | about 90K questions | 0.5M to 1M questions |

`configs/smoke.yaml` is a tiny third config. It goes through every stage quickly to catch crashes, and its scores mean nothing.

## Running it on the pod

All compute runs on the pod and never on my Mac. Everything assumes `/workspace` is a persistent volume. Give the POC at least 150 GB there. The full run needs at least 400 GB, because its token shards alone take 220 GB.

Copy the repo to the pod, then run these from the repo root:

```bash
bash scripts/pod_setup.sh
```

This makes four environments, because vLLM and the baseline packages pin their own dependencies. It also clones JevBench at a pinned commit and runs the unit tests.

Run the smoke config first:

```bash
bash scripts/tmux_job.sh smoke bash scripts/run_all.sh configs/smoke.yaml
```

If that finishes, run the POC:

```bash
bash scripts/tmux_job.sh poc bash scripts/run_all.sh configs/poc.yaml
```

Watch it with `tmux attach -t poc`. Every stage prints its number and has a progress bar.

`run_all.sh` skips stages that already finished, so running the same command again continues from where it stopped. Pretraining and decision training also resume from their latest checkpoint. Set `WANDB_API_KEY` first if you want W&B logging. The JSONL logs are written either way.

Stop the pod as soon as the job ends.

## What the POC has to show

The gates run in this order. A failed gate stops the run, so it doesn't spend more GPU time on a broken pipeline. Gate A is the exception: it only reports.

| Gate | Check | POC threshold | If it fails |
|---|---|---|---|
| 0 | My scoring code reproduces Laya's reported typed-decisions accuracy | 0.766, within 1 point | stops |
| B | Teacher ECE on held-out gold, and 13-gram overlap with every eval set | ECE at most 0.10, 0 hits | stops |
| C | The Ettin-68M control through my whole pipeline | at least 0.60 | stops |
| A | GLUE probe gap between my encoder and Ettin-68M | at most 5 points | reports and continues |

Gate C runs before pretraining. The control needs no pretraining, so a broken pipeline shows up before I spend hours on the A40. If the control fails, my backbone's score would mean nothing anyway.

Gate A doesn't stop the run because the gap is what the POC is measuring. PRD section 13 also says the decision work continues if it fails.

The 5 point and 0.60 thresholds are my own choices for this POC. They are not from a paper. Gate A here also compares against the final Ettin-68M, which saw far more tokens than my 5B. So that gap isn't token-matched yet, and the POC's number is an upper bound on what my pretraining loses.

The main thing the POC has to show is this: the whole pipeline works, the throughput is measured, and the gap between my backbone and the control is measured.

## Results

No results yet. After a run, the table is written to `results/poc/summary.md` and the pretraining curve to `results/poc/pretrain_curve.png`.

## How the repo is laid out

| Path | What it holds |
|---|---|
| `nanojev/` | Encoder, decision head, losses, input format, metrics, inference |
| `pretrain/` | Tokenizing to shards, MLM training, the GLUE probe |
| `data/` | Recasting public datasets, synthetic generation, teacher labels, calibration, contamination check |
| `decision/` | Decision training for both backbones and all ablations |
| `evals/` | typed-decisions, JevBench adapter, BANKING77, PhishNChips, probes, latency, baselines |
| `scripts/` | Pod setup, tmux runner, the full pipeline, gates, figures |
| `configs/` | One file per run |
| `tests/` | Unit tests, run on the pod |
| `docs/CODEBASE.md` | A walk through the whole codebase, with the maths |
| `PRD.md` | The original plan |

To understand the code, read `docs/CODEBASE.md`.

## Calling the model

```python
from transformers import AutoTokenizer
from nanojev.heads import load_decision_model
from nanojev.predict import decide

model = load_decision_model("/workspace/nanojev/poc/decision/general/final.pt").eval()
tokenizer = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-68m")

answers = decide(model, tokenizer, "We were billed twice for March.", {
    "department": {"type": "choice", "instructions": "Who should handle this?",
                   "criteria": {"billing": "payments and refunds", "technical": "bugs and outages"}},
    "urgency": {"type": "score", "instructions": "How urgent is this?",
                "criteria": ["can wait", "this week", "today"]},
    "refund": {"type": "noul", "instructions": "The customer is owed money."},
})
```

## What I'm not claiming

- The tokenizer is Ettin's. I reused it so the control comparison changes only the weights.
- RLCD is unpublished by TypeSafe. My version follows Laya's public description.
- A local JevBench run covers the public split only. Only the maintainer can score the sealed items, so my local numbers are not official scores.
- Competitor numbers are "reported" unless I re-measured them here.

## Licence

Apache-2.0 for the code. Training data licences are in `docs/data-licences.md`.
