# POC pre-registration (draft)

Freeze this before running `train_general`. Edit it now if I disagree with anything. After the POC runs, changes go in a dated note at the bottom and the original text stays.

## Question

Does the full pipeline work on a 68M encoder, and how big is the gap between my 5B-token backbone and the Ettin-68M control?

## Runs

| Name | Backbone | Training |
|---|---|---|
| `control` | Ettin-68M | full pipeline |
| `general` | mine, from random weights | full pipeline |
| `td` | `general` | plus a short fine-tune on the typed-decisions train split |
| `control_no_consistency`, `control_no_rlcd`, `control_hard_only`, `control_shared_budget` | Ettin-68M | one component removed |

All runs use seed 1234. One seed cannot give a variance estimate, so the POC reports intervals over cases only.

## Primary numbers

1. Gap in typed-decisions accuracy: `control` minus `general`, in points.
2. Gap in KL from gold: `general` minus `control`.
3. Option-rename flip rate: `control_no_consistency` against `control`.

## What I expect

- `general` will be behind `control`. Ettin-68M saw about 2T tokens and mine sees 5B, 400 times fewer. I'm not predicting the size of the gap.
- Neither will reach the PRD's 0.796 on the POC. It isn't a POC target.
- The zero-shot prior on typed-decisions is 0.470 (reported). A result near that means the model learned nothing general.

## What would stop me asking for GPU access

- Gate 0 fails and I cannot find the scoring bug.
- `control` stays below 0.60. Then the pipeline is the problem, and more compute won't fix it.

## What would still count as a good POC

`general` loses badly but `control` works. That still shows the pipeline is sound and gives a measured starting gap, which is the reason to ask for more tokens.

## Strongest objection

5B tokens may be so few that the gap says nothing about 100B tokens. I can't fix that on one A40. `pretrain_metrics.jsonl` and the 1B-token snapshots give me a learning curve, and `decision.train --backbone <snapshot path>` can run any snapshot through the same pipeline if I want more points on it.
