# Changelog

## Unreleased

### Mini study under PRD v0.3

- Added a dedicated dry-run planner, staged budget checks, environment lock, source pins and local manifests.
- Added paired benchmark generation, independent rule checks, leakage screening, inexpensive baselines, fixed MLM snapshots, matched specialist runs, calibration and optional post-replication comparisons.
- Added final-set locks, grouped intervals, private reports, a pod-local inference example and regression fixtures.
- Changed legacy Gate C to use validation and delayed benchmark scoring. Hardened teacher calibration, required-file checks and metric validation.
- Implementation only. No pod, training, performance measurement or approval to spend is recorded here.

### 20 December 2026 · Study stopped at feasibility

- The single attempt under the rule training amendment failed the gate: Ettin development pair accuracy 0.025, 95% interval 0.000 to 0.062, against chance 0.25. As pre-registered, the study stops with a negative result. Core never ran and no final item was scored. Total spend about 1.19 USD. Recorded in the PRD.

### 20 December 2026 · Rule training amendment

- Feasibility blocked core: the Ettin control scored 0.00 on development rule pairs. Added a separate training rule suite (400 groups, twelve new domains, own wording) to every decision run, now 1,725 updates. Prepare checks it shares no domain, action name, prompt or 13-word span with any evaluated suite.
- Replaced the flag-position development suite with the final operators in development-only domains and wording. Final, calibration, routing and Typed Decisions files are unchanged. See the second PRD amendment.

### 20 December 2026 · Second review fixes

- Added an absolute chance floor to the verdict and evidence-use check. Feasibility now trains the Ettin control in full and blocks core unless it is above chance on development rules. Core reuses that run. See the PRD amendment.
- Replaced the off-pod watcher (`scripts/mini_watch.py`, removed) with a pod-side guard on RunPod's `stopAt`. The operator sets `stopAt` at create or start. The worker checks it before work and stops its own pod at the end. Removed `--watchdog`, `--active-hours` and `--recover-request`. `--reviewed-overrun` now needs a note, which goes into the ledger.
- The deadline now carries 20% contingency on GPU time and 90 seconds of provider lag. Spend can never be reconciled below the ledger's worst case. Forecasts use the slowest of the last three windows instead of a permanent maximum.
- Ledger writes and publications are fsynced. A torn last ledger line is skipped. A checkpoint cursor is published only after its durations validate.
- The study hash covers only result-affecting code, lock file and config. The corpus cache moved to a shared, content-keyed folder.
- Raised the mini decision length from 512 to 640 tokens after the prepare audit found 103 inputs up to 632 tokens long. See the PRD amendment.
- Typo views rotate through four misspellings. Declared scipy. `mini_checks.sh unit` runs locally with `PYTHON`. `tmux_job.sh` checks session names.
- Legacy: stages resume, Gate 0 checks Laya first, Gate C uses a held-out quarter of validation, renaming is back, `--no_consistency` uses no views, the scorer revision is pinned throughout, and SNLI premises stay in one split.
- 144 local CPU tests pass. Stop test on 19 December 2026: community RTX 3070 pod `25c8eiyelqorvs` at 0.13 USD/h, about 0.01 USD, deleted afterwards. `stopAt` stopped it on time, and its own key stopped it but got 403 on a `stopAt` change.

### 20 December 2026 · Review corrections before execution

- Separated four rule mechanisms, checked rendered policies and matched edit positions and token lengths. Added cross-field leakage checks, a validation-first corpus filter and a private restart cache.
- Kept the original gold order for the pinned reference scorer. Locked the development pilot separately. Missing rule responses count as failures. Partial reports use all completed runs and matched seeds only.
- Added checkpoint forecasts, cross-revision cost accounting, external shutdown acknowledgement and billing reconciliation. The original watcher relied on an operator-supplied controller. Neither the provider connection nor the deadline has been tested.
- Added deterministic loss formulations, opposing-target overfit and replay fixtures, sampled auxiliary gradient variance, measured request shapes and verified model, data and threshold lineage.
- Isolated legacy throughput measurements, kept ordinal labels ordered and separated calibration from checkpoint selection. The legacy runner accepts only a verified completed prefix. Unsealed legacy outputs require separate fresh directories.
- These corrections preserve the v0.3 hypotheses and proposed ceilings. No measured outcomes, rental approval or release are recorded.

### 20 December 2026 · Feasibility handoff

- Kept v0.3 objectives and budgets fixed. Separated the paired verdict from evidence use, protected exact threshold arithmetic and withheld claims for incomplete or invalid comparisons.
- Added an opt-in stop-only Linux supervisor backend, independent timer, recovery and bill reconciliation. The external controller remains supported. A live stop check, shared storage and explicit approval are still required.
- Added a provisional core forecast based on the pilot. Specialist validation time is reserved separately and overruns require review.
- Checked the lock offline and inspected public metadata at all four pinned revisions. No installation on a pod, model or dataset download, project test run, training, live provider operation or cost measurement is claimed.

### Earlier experiments

Full codebase for the POC and the full run. Nothing has been run on a GPU yet.

Fixes from a full review, all before any run:

- Gate C scores `control_td`, the control fine-tuned on typed-decisions. It used to score the zero-shot control against a fine-tuned model's number.
- Synthetic prompts vary in situation, setting and form, each request has its own seed, and duplicate states are dropped.
- Each decision-training stage has its own warmup and cosine, and `best.pt` always comes from the last stage.
- Malformed criteria from the teacher no longer crash generation, and raw answers are saved first (`--from_raw` parses them again).

Compute and cost log: empty. The hourly price is read from RunPod and added here before any pod starts.
