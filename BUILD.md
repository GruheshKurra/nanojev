# nanoJev · build record

Started 20 December 2026. The code was written largely with Claude. Commit ids below refer to a private history with every step; this repository has the final code.

## Goal
Pretrain a small encoder from scratch, fine-tune it into a typed-decision model, then test it with an example case.

## The real thing and what we are building
| | The real system | Our version |
|---|---|---|
| Size | Jev: not published. Ettin-17M reference encoder: 7 layers, width 256, feed-forward 384, 4 heads | Same 17M shape: 12.9M embedding weights, 4.0M in the layers and head |
| Data | Jev: not published. Ettin: open web data, far more tokens than ours | 1B tokens of FineWeb-Edu and English Wikipedia, then 1,200 Typed Decisions training cases |
| What is the same | Input is a state and typed questions. Output is one probability distribution per question, no text | Same interface for `noul`, `choice` and `score` |
| What is simplified | RLCD post-training, images and `box` questions | Plain distillation on teacher probabilities. No RLCD, no images |
| What needs rented compute | | Nothing strictly. The 1B-token run takes about 13 hours on the Mac, so a rented GPU is chosen for speed. Everything else runs on the Mac |

## Sources
- Ettin repository README, https://github.com/JHU-CLSP/ettin-encoder-vs-decoder: layer, width and head counts per size. Architecture table read.
- `jhu-clsp/ettin-encoder-17m` `config.json` on the Hub: ModernBERT settings (RoPE, local attention 128, global every 3 layers, tied embeddings, vocabulary 50,368). Read in full.
- Typed Decisions card and scorer, `LocalLLaMA/typed-decisions`: data format, metrics and reference rows. Read 20 December 2026.
- TypeSafe "System One" docs: the Jev interface. Read 20 December 2026.
- [v1 library](nanojev/): the reference implementation for the input format, option head, losses and loader.
- [PRD.md](PRD.md): reference scores and the longer staged plan.

- Ettin paper, arXiv 2507.11412: "trained on up to 2 trillion tokens". Abstract only.

Not confirmed: Jev's architecture and training data, GPU speed for this model (only the Mac is timed), how the card builds its Prior row, the reviewer's note that Ettin drops to 15% masking in its last phase.

## Environment
- Machine: Apple M4 Pro, 24 GB.
- Conda env: `nanojev` (exists). Python 3.12.16, torch 2.8.0 with the Apple GPU backend, transformers 4.57.6, datasets 4.8.5, numpy 2.5.5.
- Measured on the Mac, 20 December 2026: a random 17M encoder trains at about 21,000 tokens a second (context 256 and 512). 10M tokens take about 8 minutes. 1B tokens would take about 13 hours.
- Pod, when we get there: uv with v1's lockfile, fresh pod disk, ceiling 5 USD.
- How to run: `conda activate nanojev`, then `python <file>.py` from the project folder.

## Map
Status: done / in progress / to do.

| Milestone | What runs at the end | Status |
|---|---|---|
| 1. Setup | Tokenizer splits a sentence and the Apple GPU is found | done |
| 2. Data and masking | A text slice saved as token ids in non-overlapping windows, with separate validation documents, and a masked sentence printed | done |
| 3. The encoder | Ettin-17M's published weights load into the encoder and its outputs match the `transformers` model. 16.9M parameters counted | done |
| 4. Pretraining on the Mac | Overfits one batch, loss falls from about 10.8 on 10M tokens, and a killed run resumes from its checkpoint | done |
| 5. Decision format and head | One case becomes an input, the head scores its options, a tiny set is overfitted | done |
| 6. Dress rehearsal on the Mac | The whole chain on validation cases for free: baselines, a no-pretraining arm and an Ettin-17M arm, scored with the benchmark's own scorer | done (diagnostic) |
| 7. Pretraining on a rented GPU | 200 steps timed and compared with the Mac's losses, then 1B tokens with checkpoints at 0, 100M, 300M and 1B copied back | done |
| 8. Fine-tune, score and example | A results table from one look at the test split, then a customer-service refund case answered with probabilities | done on validation; the test split was not read |

### Settings fixed before any code (20 December 2026)
Starting values from v1's config and the reviewers. None is tuned.

- **Pretraining.** Context 1,024 (inputs measured at 311 tokens median, 652 maximum). Batch 32 windows. AdamW, peak learning rate 3e-4, weight decay 0.1, gradient clip 1.0. Warm up over the first 2%, hold, cosine decay over the last 20% to 2% of peak. About 30,500 updates for 1B tokens.
- **Masking.** Pick 30% of ordinary tokens afresh each batch. Of those, 80% become the mask token, 10% a random token, 10% stay. Loss on picked positions only. Validation masks are fixed.
- **Split.** 960 training, 120 validation and 120 calibration cases, split by case and workflow with a fixed seed. The 400 test cases are read once, at the end.
- **Fine-tuning.** All weights train. Batch 32, weight decay 0.01, 5% warm-up, at most 10 epochs, stop on validation KL. Learning rate chosen per arm on validation from 3e-5, 5e-5 and 1e-4, plus 3e-4 for the no-pretraining arm. Three seeds.
- **Bars to beat, measured on the training split by 5-fold cross-validation.** Commonest answer per question 0.506. Word-count (TF-IDF) classifier 0.590. Both must be re-scored on test with the final table.
- **Results table.** Commonest answer, TF-IDF, no pretraining, own 1B tokens, Ettin-17M (2T tokens). Accuracy, KL and Brier with a paired case bootstrap between arms.
- **Pod.** Code and data on `/workspace`. `stopAt` set at creation. On-demand, not spot. No account tokens on the pod.
- **Kept out of this run.** RLCD, option renaming, temperature fitting beyond one scalar per type, document de-duplication.

### Milestone 1. Setup (done 20 December 2026)
Steps: `check.py` (Apple GPU 19.9 ms, CPU 47.2 ms), `tokens.py` (14 tokens, exact round trip), own repository.

### Milestone 2. Data and masking (done 21 December 2026)
Steps: `prepare.py` (10M training and 0.28M validation tokens), `windows.py` (9,804 windows of 1,024), `masking.py` (30% picked, 80/10/10).

## Decisions
- 20 December 2026: 17M model and 1B tokens, ceiling 5 USD.
- 20 December 2026: fresh pod disk.
- 20 December 2026: uv with v1's lockfile on the pod. The Mac uses conda.

## Problems hit
- 20 December 2026: a streamed Hugging Face dataset left the script hanging at exit. Cause: pyarrow 26.0.1 waits forever on its thread pool during process shutdown (seen in a stack sample). Fix: end `prepare.py` with `os._exit(0)` after the files are written. Re-check on the pod.
- 20 December 2026: the first summary called the 0.483 row (Bekko 17M) a from-scratch model. It starts from a pretrained Ettin reranker. The card has no small from-scratch row.

### Milestones 3–6 (done 21 December 2026)
- `parity.py`: `nanojev/model.py` loaded with Ettin-17M (revision 9876074) gives the same logits as `transformers` at every real token (largest difference 0.0), 16,913,600 parameters, fills "The capital of France is [MASK]" with "Paris".
- `pretrain.py`: initial loss 10.88 (ln 50,368 = 10.83). One batch of 8 overfits to 0.41 in 300 steps. 10M tokens on the Mac: validation loss 6.76 at step 200, stopped, resumed, 6.35 at step 305. About 23,000 tokens a second with micro-batches of 8 (batch 32 at once ran out of memory).
- `prepare.py` now mixes FineWeb-Edu 0.9 and English Wikipedia 0.1. `data/1b/` holds 1,000,002,289 training tokens, tokenised on the Mac in 14 minutes.
- `finetune.py`: soft cross-entropy on teacher probabilities, all weights, batch 32 (micro-batches of 8), lr 1e-4, stop when validation KL fails to improve twice, one temperature per type fitted on the 120 calibration cases.
- Rehearsal on the 120 validation cases (600 decisions), one seed, lr 1e-4 for every arm, so **diagnostic**. Validation also chose the stopping epoch.

| Arm | Accuracy | KL | Brier | ECE |
|---|---:|---:|---:|---:|
| Uniform (`baselines.py`) | 0.227 | 0.480 | 0.260 | |
| Prior per workflow and question | 0.530 | 0.343 | 0.191 | |
| No pretraining | 0.575 | 0.301 | 0.172 | 0.088 |
| Own, 10M tokens | 0.615 | 0.277 | 0.158 | 0.109 |
| Ettin-17M (2T tokens) | 0.753 | 0.138 | 0.079 | 0.156 |

- `example.py`: the refund case (a £75 faulty item under a £100 no-review policy). Own 10M model: refund yes 0.26, approve_refund 0.70. Ettin arm: refund yes 0.36, approve_refund 0.38. Neither applies the policy to the yes/no question.
- Not done: TF-IDF bar, learning-rate choice per arm, three seeds, the test split.

### Plan to 75%, decided 21 December 2026
Keep the 17M model and the ModernBERT shape. Stages, in order:
1. **Scale pretraining.** Learning curve at 0, 10M, 100M, 300M and 1B tokens. Fine-tuning settings frozen at the rehearsal's (lr 1e-4, batch 32, patience 2) so only pretraining changes. Three fine-tuning seeds per point. 3B only after looking at the 1B curve.
2. **Fine-tuning.** Learning rate 1e-5, 3e-5, 1e-4; epochs 5, 10, 20; batch 16, 32; frozen or full encoder; soft cross-entropy with or without RPS on score questions. Chosen on validation KL and accuracy.
3. **Decision-focused training.** Try a corpus mix of 50% FineWeb-Edu, 10% Wikipedia, 20% policy and procedural text, 20% synthetic conditional reasoning (an experiment, not a known ratio). Add counterfactual pairs where only the policy changes and the answer flips. v1's rule-group generator (`mini/benchmark.py`, git history before 5a82719) is a starting point. Nothing generated from held-out cases.
4. **RLCD-style post-training**, only after a strong supervised baseline.

Avoid for now: more parameters, architecture changes, RL before stage 2, billions more tokens before the 1B curve, repeated test-split reads.

### Stage 1 pretraining (done 21 December 2026)

- GPU: secure RTX 4090 on RunPod, $0.89/h, pod terminated after the copy-back. Two community RTX 5090 pods failed first (the host could not resolve Docker Hub) and were terminated within minutes.
- Data: `prepare.py --tokens 1e9 --wiki 0.1` rebuilt on the pod gave the same sha256 as the Mac copy (train 26b20940…, val 5f7aa297…).
- Check against the Mac: same 10M run, 200 steps. Val loss 7.449 vs 7.443 at step 100, 6.762 vs 6.763 at step 200 (`gpu10m`). About 345k tok/s against about 21k on the Mac.
- `pt1b`: 30,517 steps, 999,981,056 tokens, 2,815 s. Val loss 4.151 at step 3,100 (about 100M tokens), 3.323 at step 9,200 (about 300M), 2.817 at the end.
- Checkpoints in `runs/pt1b/`: `step_0.pt`, `step_3051.pt` (100M), `step_9155.pt` (300M), `final.pt` (1B). Pod logs and its Trackio database are in `runs/`.
- Next: fine-tune each of the four checkpoints with seeds 0, 1, 2 under the frozen config on the Mac.

### Stage 1 learning curve (done 22 December 2026)

- Question: how does Typed Decisions accuracy change along one 1B-token pretraining trajectory? One pretraining seed, three fine-tuning seeds, frozen fine-tuning config (lr 1e-4, batch 32, patience 2, at most 10 epochs).
- 18 runs on a secure RTX 4090 (bf16), three seeds in parallel, code at 2fea0a0, no failures. The `mac-ft1-*` runs (one complete, one cut short at epoch 4) came from the Mac and are not used.
- Added after a ChatGPT review of the design: matched 10M arm from the 1B schedule (`pt1b-10m`), three Ettin seeds, TF-IDF baseline, per-question predictions, full validation scoring (`evalval.py`) and the comparisons below, fixed before the results (`compare.py`).
- The bootstrap intervals cover which cases were sampled, not fine-tuning seed variation or a new pretraining run.

Validation picks the best epoch and is also reported, so these are not unbiased estimates. Test split unread.

| Arm | Probabilities | Accuracy | KL | Brier | ECE | Accuracy per seed |
|---|---|---|---|---|---|---|
| 0 tokens | raw | 0.596 ± 0.014 | 0.299 ± 0.004 | 0.171 ± 0.003 | 0.084 ± 0.016 | 0.592 / 0.585 / 0.612 |
| 0 tokens | calibrated | 0.596 ± 0.014 | 0.299 ± 0.003 | 0.170 ± 0.003 | 0.106 ± 0.013 | 0.592 / 0.585 / 0.612 |
| 10M | raw | 0.603 ± 0.036 | 0.289 ± 0.017 | 0.165 ± 0.011 | 0.087 ± 0.026 | 0.562 / 0.618 / 0.628 |
| 10M | calibrated | 0.603 ± 0.036 | 0.290 ± 0.013 | 0.165 ± 0.009 | 0.115 ± 0.028 | 0.562 / 0.618 / 0.628 |
| 100M | raw | 0.644 ± 0.022 | 0.279 ± 0.006 | 0.160 ± 0.003 | 0.112 ± 0.014 | 0.632 / 0.632 / 0.670 |
| 100M | calibrated | 0.644 ± 0.022 | 0.279 ± 0.008 | 0.159 ± 0.004 | 0.134 ± 0.018 | 0.632 / 0.632 / 0.670 |
| 300M | raw | 0.679 ± 0.019 | 0.236 ± 0.028 | 0.136 ± 0.019 | 0.095 ± 0.002 | 0.690 / 0.657 / 0.690 |
| 300M | calibrated | 0.679 ± 0.019 | 0.232 ± 0.027 | 0.133 ± 0.017 | 0.140 ± 0.016 | 0.690 / 0.657 / 0.690 |
| 1B | raw | 0.703 ± 0.032 | 0.203 ± 0.015 | 0.118 ± 0.009 | 0.114 ± 0.011 | 0.720 / 0.723 / 0.667 |
| 1B | calibrated | 0.703 ± 0.032 | 0.202 ± 0.016 | 0.117 ± 0.010 | 0.150 ± 0.023 | 0.720 / 0.723 / 0.667 |
| Ettin-17M | raw | 0.769 ± 0.005 | 0.137 ± 0.014 | 0.077 ± 0.008 | 0.139 ± 0.012 | 0.768 / 0.775 / 0.765 |
| Ettin-17M | calibrated | 0.769 ± 0.005 | 0.137 ± 0.013 | 0.077 ± 0.008 | 0.178 ± 0.013 | 0.768 / 0.775 / 0.765 |
| uniform | - | 0.227 | 0.480 | 0.260 | 0.091 |  |
| prior | - | 0.530 | 0.343 | 0.191 | 0.084 |  |
| TF-IDF | - | 0.592 | 0.305 | 0.169 | 0.121 |  |

Paired differences, first minus second, 95% workflow-stratified case bootstrap (2000 resamples):

| Comparison | Accuracy | KL | Brier |
|---|---|---|---|
| 1B vs 0 tokens | +0.107 [+0.071, +0.143] | -0.097 [-0.116, -0.077] | -0.053 [-0.066, -0.041] |
| 1B vs 300M | +0.024 [+0.001, +0.047] | -0.030 [-0.042, -0.017] | -0.016 [-0.024, -0.009] |
| 1B vs Ettin-17M | -0.066 [-0.093, -0.040] | +0.065 [+0.048, +0.084] | +0.040 [+0.029, +0.052] |
| 1B vs TF-IDF | +0.112 [+0.070, +0.153] | -0.102 [-0.133, -0.074] | -0.052 [-0.069, -0.036] |

### Policy-pair test (22 December 2026)

- Question: does a fine-tuned model follow a rule written in the case? `policytest.py` builds 240 groups (four workflows, three rule kinds: a limit, "only X", "all except X"). In each group the rule or the fact changes and the correct route flips, so neither alone predicts the answer. Two questions per case: the training question word for word, and a direct yes/no question. A control states the route outright, so no rule has to be applied.
- Evaluation only. Never train on these cases, wordings or categories.
- Pass lines, committed in 781621d before scoring: follows at 0.80 or more of policy pairs both right, does not follow below 0.50. Ignoring the rule scores 0, guessing 0.25.
- Checks: labels match an independent reader of the visible text (`tests/test_policytest.py`); perfect answers score 1.000 and a constant answer scores 0.
- Limit on the claim: no Typed Decisions case contains a written policy and the training set has only 20 fixed questions. The result shows that following a rule does not come for free from this fine-tuning. It does not show that a 17M encoder cannot learn it.

Policy pairs with both answers right, mean of three seeds [95% group bootstrap]:

| Arm | rule, training question | rule, direct question | route stated, training question | route stated, direct question |
|---|---|---|---|---|
| 0tok | 0.008 [0.003, 0.015] | 0.043 [0.028, 0.058] | 0.000 [0.000, 0.000] | 0.108 [0.092, 0.124] |
| 10m | 0.010 [0.004, 0.016] | 0.000 [0.000, 0.000] | 0.010 [0.006, 0.015] | 0.008 [0.003, 0.014] |
| 100m | 0.022 [0.015, 0.031] | 0.046 [0.036, 0.056] | 0.052 [0.047, 0.058] | 0.182 [0.160, 0.204] |
| 300m | 0.017 [0.012, 0.024] | 0.022 [0.015, 0.029] | 0.004 [0.000, 0.008] | 0.001 [0.000, 0.004] |
| 1b | 0.011 [0.004, 0.018] | 0.019 [0.008, 0.031] | 0.131 [0.117, 0.144] | 0.017 [0.010, 0.025] |
| ettin | 0.021 [0.014, 0.028] | 0.001 [0.000, 0.004] | 0.079 [0.069, 0.090] | 0.000 [0.000, 0.000] |

Every arm fails, including the control. Full table: `runs/policytest/summary.md`.

### Literature check on rule-following (22 December 2026)

Read in full or in large part: 2609.37832, 2610.30045, 2610.18326, 2205.11502. Abstract only: 2610.12313, 2609.26758, 2610.02586, 2610.30970, 2610.34826.

- Models ignoring the supplied rule is already reported. 2610.12313 deletes, swaps or negates the rule with the case fixed (five LLMs, 20 domains). 2610.30045 crosses two rules with two states and scores all four, the same design as `policytest.py`.
- Training on counterfactual pairs is already tried. 2609.37832 (Qwen3-4B) goes from 30% to 98.7% of pairs right on held-out synthetic rules, with no established gain on real rules. Its pairs change the case, not the rule. It names the rule-only swap as the control still to run.
- BERT trained on synthetic rules reaches near-perfect accuracy in distribution and fails on other distributions of the same problem (2205.11502).
- 2610.30970 covers decision encoders from 17M to 1B parameters. By its abstract it does not test rules.
- Not found: whether an encoder of about 17M parameters can learn to use a written rule, and how that depends on the amount of pretraining. A few searches on arXiv and alphaXiv, so this is weak evidence that it is open.
- Blind check of the policy test: a separate Claude model answered 60 of 60 unlabelled questions correctly.

### Final experiment: can policy pairs teach rule-following? (planned 22 December 2026)

- Question: after training on policy pairs, does a 17M encoder follow rules in wordings, fields and categories it has not seen, and does that depend on pretraining?
- Training: the 4,800 Typed Decisions questions plus 4,800 policy questions (`policytrain.py`, 600 four-cell groups). The rest of the fine-tuning config is unchanged (lr 1e-4, batch 32, at most 10 epochs, patience 2). The epoch is picked on Typed Decisions validation KL plus cross-entropy on 120 separate policy groups in the training style.
- Arms: 0, 10M, 100M, 300M and 1B tokens, and Ettin-17M, seeds 0, 1, 2. Runs are named `ft2-*`. The control `ft2rep-1b` (three seeds) repeats the Typed Decisions questions twice, so it gets the same number of updates per epoch without policy pairs. The `ft1-*` models had half as many and are a reference only. 21 runs in all.
- Exam: `policytest.py`, unchanged since 781621d, scored once after all 18 runs. Tests check that it shares no rule wording, direct question, fact field or category with training. The four workflows, the three rule kinds and the training questions are shared.
- Primary measure: policy pairs both right, for the training question and the direct question. Pass at 0.80, fail below 0.50, as before.
- Declared comparisons (paired bootstrap in `policyscore.py`): 1B with policy pairs against the step-matched control, and against `ft1`; with policy pairs, 1B against 0 tokens and against Ettin.
- Also reported: pairs right on the training-style dev groups, and Typed Decisions validation accuracy against `ft1`.
- What each outcome means: high dev and low exam means the wording was learned, not the rule. Low dev means this recipe did not teach it.

Pilot result (22 December 2026): **stopped before the 21 runs.** One seed (9) each of 1B and Ettin with policy pairs, on a RunPod 4090, code at de37060. Neither learned the policy pairs, even in the training style. Cross-entropy on the policy dev groups stayed at about 0.693, which is ln 2, a coin flip, and accuracy stayed at about 0.50. Ettin's pairs-right peaked at 0.165, below the 0.25 of random guessing. Typed Decisions validation accuracy was not hurt. The policy exam was not scored with these models. Both backbones memorise 16 policy questions (loss below 0.005), so the training path works; this recipe does not find the rule.

Last check, approved 22 December 2026: a diagnostic, with the setup changed on purpose. Policy pairs alone (`--policy-only --policy-groups 500`, about 6,000 groups instead of 600), 20 epochs with no early stop, lr 1e-4 and batch 32 as before, seed 9, for 1B and Ettin. The dev groups are the same as in the pilot, and training groups that share a case with them are dropped. Read-out, set in advance: learned if dev pairs right reach 0.80, not learned below 0.50. The policy exam stays unscored.

Diagnostic result (22 December 2026): **not learned**, by the read-out set in advance. RunPod 4090, code at f8900d0, seed 9, 47,872 policy questions, 29,920 steps, about 17 minutes each. The policy exam was not scored.

| Run | Dev pairs right, last epoch | Dev accuracy, last epoch | Training loss, last epoch |
|---|---:|---:|---:|
| 1B | 0.098 | 0.550 | 0.643 |
| Ettin-17M | 0.015 | 0.495 | 0.693 |
| Control, 1B, outcome stated in the policy (705 steps) | 1.000 | 1.000 | - |

- Ettin stayed at ln 2 (0.693) for all 20 epochs, on training questions too.
- 1B sat at ln 2 for 15 epochs, then its loss began to fall from epoch 16 while the learning rate was decaying to zero. The gain was on limits only: 0.325 of pairs on the training question at its best epoch, against at most 0.06 on both category rules (`runs/diag-bykind.txt`). It may have learned more with more steps. One seed.
- The control learned the same questions within two epochs, so reading the policy field and answering from it works in this pipeline. What fails is combining the rule with the case.
- Design flaw found: for limits the fact alone predicts the route better than chance, up to about 0.75, in both the training pairs and the exam. Pairs right, the main measure, is not affected. Accuracy on limits is.
