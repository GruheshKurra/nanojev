# nanoJev

A 17M-parameter text encoder pretrained from scratch on 1 billion tokens, then fine-tuned to answer typed questions (yes/no, multiple choice, score) with a probability for each option.

**Status:** experiments ended December 2026. The code was written largely with Claude.

## Results

### 1. Pretraining helps

Accuracy on [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions), mean ± standard deviation over three fine-tuning seeds:

| Model | Accuracy | KL after calibration (lower is better) |
|---|---:|---:|
| TF-IDF baseline | 0.592 | 0.305 |
| nanoJev, no pretraining | 0.596 ± 0.014 | 0.299 |
| nanoJev, 10M tokens | 0.603 ± 0.036 | 0.290 |
| nanoJev, 100M tokens | 0.644 ± 0.022 | 0.279 |
| nanoJev, 300M tokens | 0.679 ± 0.019 | 0.232 |
| **nanoJev, 1B tokens** | **0.703 ± 0.032** | **0.202** |
| [Ettin-17M](https://huggingface.co/jhu-clsp/ettin-encoder-17m), same architecture, released weights | 0.769 ± 0.005 | 0.137 |

With 1B tokens, nanoJev is 10.7 points better than with no pretraining (95% interval 7.1 to 14.3) and 6.6 points behind Ettin (4.0 to 9.3). The intervals cover which cases were sampled, not training seeds.

### 2. It does not follow a written rule

Typed Decisions contains no written policies, so a separate test asks whether a model uses one. The case stays the same, only the rule changes, and the right answer flips. A pair counts only if both answers are right. Random guessing scores 0.25 and ignoring the rule scores 0.

**After normal fine-tuning** (240 test groups, three seeds):

| Pairs with both answers right | nanoJev 1B | Ettin-17M |
|---|---:|---:|
| Original question | 0.011 | 0.021 |
| Direct yes/no question | 0.019 | 0.001 |

**After training on generated policy questions only** (no Typed Decisions questions, one seed). A first pilot that mixed both kinds of question also failed. These scores are on 120 separate groups written in the same style as the training questions. The test above was not run on these models.

| Training | Questions | Steps | nanoJev 1B | Ettin-17M |
|---|---:|---:|---:|---:|
| Policy states a rule | 47,872 | 29,920 | 0.098 | 0.015 |
| Control: policy states the outcome | 4,496 | 705 | 1.000 | not run |

The control removes the need to compare the rule with the case, and nanoJev learned it with far less training. So the training code works, and the model can use an outcome it is given. Neither model learned to apply a rule to the facts of a case: both ended far below the 0.80 set in advance as "learned".

### Limits

- Accuracy means agreement with a teacher model's answers, not correct business decisions.
- These are validation scores. The same split picked the best epoch, so they are slightly optimistic. The test split was never read.
- There is one pretraining run. The 10M, 100M and 300M models are checkpoints from inside it, not separately finished runs.
- The policy-training result is one seed and one recipe. nanoJev 1B had begun to improve on number limits when training ended, so this does not show that a 17M encoder cannot learn rules.
- For number limits, the case alone gives a partial clue to the answer. The pair score is not affected, but plain accuracy on those questions is.
- Related work already covers models ignoring a supplied rule, and training on paired cases at 4B parameters. See the literature check in [BUILD.md](BUILD.md).

## How it works

1. **Data:** 900M tokens of FineWeb-Edu and 100M of English Wikipedia, cut into 1,024-token windows.
2. **Pretraining:** hide 30% of the tokens and predict them. 30,517 steps took 47 minutes on one RTX 4090. Validation loss fell from 10.88 to 2.80.
3. **Fine-tuning:** each option gets a marker token. A small head scores the markers. The loss is cross-entropy against the teacher's probabilities.
4. **Evaluation:** the benchmark's own scoring formulas, a TF-IDF baseline, three fine-tuning seeds for the main results, and comparisons fixed before the results were seen.

The encoder has 7 layers, width 256, 4 heads and 16.9M parameters, in the ModernBERT shape. With Ettin's released weights loaded, it gives the same outputs as the reference implementation on two test texts. All rented GPU time cost about 2 USD.

## Run it

Weights and data are not in the repository.

```bash
uv sync                                                   # Linux with an NVIDIA GPU
uv pip install "huggingface-hub>=0.34,<1.0" trackio==0.20.2
source .venv/bin/activate

python -m pytest tests
python parity.py                                          # encoder against Ettin
python prepare.py --tokens 1e9 --wiki 0.1 --out data/1b
python pretrain.py --name pt1b --data data/1b --tokens 1e9 --snapshots 100e6,300e6 --save-every 1000
python pretrain.py --name pt1b-10m --data data/1b --tokens 1e9 --max-steps 305
PY=python ./stage1.sh                                     # 18 fine-tuning runs
python baselines.py && python compare.py                  # accuracy table
python policyscore.py                                     # written-rule table
python example.py runs/ft1-1b-s0/final.pt                 # one refund case
```

The policy-training runs. Scores are in each run's `report.json`, under `history` as `policy_dev_pair`:

```bash
FLAGS="--seed 9 --policy-only --epochs 20 --patience 99 --policy-groups 500"
python finetune.py --name diag-1b --backbone runs/pt1b/final.pt $FLAGS
python finetune.py --name diag-ettin --backbone ettin $FLAGS
python told_control.py --name diag-told-1b --backbone runs/pt1b/final.pt --seed 9 --policy-only --epochs 5 --patience 99
```

The code here is the final version. Some reported runs used slightly earlier versions, noted in [BUILD.md](BUILD.md).

## Files

| Path | Contents |
|---|---|
| `prepare.py`, `windows.py`, `masking.py` | Pretraining data |
| `pretrain.py`, `evalval.py` | Pretraining, and its loss on the full validation set |
| `finetune.py`, `baselines.py`, `compare.py`, `stage1.sh` | Fine-tuning, baselines and the comparison |
| `policytest.py`, `policyscore.py` | The written-rule test and its scorer |
| `policytrain.py`, `told_control.py` | Policy training pairs and the control |
| `nanojev/` | Encoder, option head, input format, losses and metrics |
| `tests/` | Tests for the library, the policy test and the training pairs |
| [BUILD.md](BUILD.md) | Full record of decisions, runs, problems and reviews |
| [PRD.md](PRD.md) | The original, longer plan. Only its first run was done |
