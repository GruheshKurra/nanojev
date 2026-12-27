# nanoJev

nanoJev is a 17M-parameter text encoder that assigns a probability to each answer in a list. I pretrained it from scratch on a billion tokens, then fine-tuned it to match a teacher model on [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions).

Pretraining raised agreement with the teacher from **59.6% to 70.3%**. The model still struggled when a change in a written rule required it to reverse its decision.

## How much did pretraining help?

![Mean validation agreement rose from 59.6% to 60.3%, 64.4%, 67.9% and 70.3% as pretraining increased. Ettin reached 76.9%.](benchmarks/agreement.png)

Each dot is one fine-tuning run. The horizontal marks show the mean over three seeds. I used the same 600 validation questions to select the best epoch and report agreement, so these figures may be optimistic. I left the test split untouched.

The 100M and 300M checkpoints came from the billion-token run. I ran the 10M experiment separately for 305 steps on the same schedule. The largest gain came between 10M and 100M tokens, when agreement rose by 4.1 percentage points.

| Model | Agreement | KL divergence | Brier score |
|---|---:|---:|---:|
| TF-IDF | 59.2% | 0.305 | 0.169 |
| nanoJev without pretraining | 59.6% | 0.299 | 0.170 |
| nanoJev at 1B tokens | 70.3% | 0.202 | 0.117 |
| [Ettin-17M](https://huggingface.co/jhu-clsp/ettin-encoder-17m) | 76.9% | 0.137 | 0.077 |

Agreement counts how often the top answer matches the teacher’s. KL divergence and Brier score compare the full probability distributions. Lower values mean a closer match. The encoder scores use calibrated probabilities. Ettin started from released weights trained on different data and a much larger token budget.

[Per-seed results](benchmarks/validation.csv) · [All baselines, calibration and confidence intervals](benchmarks/stage1-summary.md)

## What happens when the rule changes?

Consider a £75 refund. A policy allowing automatic refunds up to £100 approves it. Lower the limit to £50 and the same case needs review. A model that gives the same answer twice gets one question right and fails the pair.

I generated 240 groups of cases like this. With the original question wording, nanoJev got **50.2% of individual decisions** right but only **1.1% of pairs**. Ettin got 2.1% of pairs right. Independent guesses between two options would get both right 25% of the time.

[Pair scores by rule type and question wording](benchmarks/policy.md)

### Training directly on rules

I then fine-tuned both encoders on 47,872 generated rule questions. This experiment used one seed and a separate development set of 120 groups.

![Over 20 epochs nanoJev reached 9.75% pair accuracy and Ettin finished at 1.5%. Both stayed below 25%.](benchmarks/rule-pairs.png)

In a separate control, I replaced each rule with a sentence stating the outcome. nanoJev reached 100% pair accuracy by the second epoch. It could read an explicit decision, but applying the rule remained difficult. The control used fewer examples and a shorter schedule.

[Scores for every epoch, including the control](benchmarks/diagnostics.csv)

## Model and training

I masked 30% of tokens in 1,024-token windows drawn from FineWeb-Edu (90%) and English Wikipedia (10%). After 30,517 steps, [masked-token validation loss](benchmarks/evalval.md) fell from 10.884 to 2.797.

The [formatter](nanojev/format.py) puts an `[OPT]` marker before each answer. The [encoder](nanojev/model.py) reads the case, question and options together. A [shared linear layer](nanojev/heads.py) scores each marker. During fine-tuning, cross-entropy measures how closely the scores after softmax match the teacher’s distribution. A separate calibration split sets a temperature for each question type.

## Run it

The repository includes code and [benchmark summaries](benchmarks/). Model weights, datasets and individual predictions are excluded. The commands below train fresh models and require data downloads. Use Bash 4 or later for the training script.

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

For the rule experiment, run the following in Bash. Each run records `policy_dev_pair` by epoch in `report.json`.

```bash
FLAGS="--seed 9 --policy-only --epochs 20 --patience 99 --policy-groups 500"
python finetune.py --name diag-1b --backbone runs/pt1b/final.pt $FLAGS
python finetune.py --name diag-ettin --backbone ettin $FLAGS
python told_control.py --name diag-told-1b --backbone runs/pt1b/final.pt --seed 9 --policy-only --epochs 5 --patience 99
```

## Rebuild the figures

Run `python benchmarks/plot.py` with Matplotlib installed. It reads the two CSV files in [benchmarks](benchmarks/) and uses San Francisco on macOS. No checkpoints or downloads are needed.

[Training run index](results.tsv)
