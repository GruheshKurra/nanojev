# nanoJev

**How much can a 17M-parameter encoder learn from a billion tokens?**

I trained a small text encoder from scratch and asked it to assign probabilities to possible answers. On [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions), pretraining raised agreement with the teacher model from **59.6% to 70.3%**. But when I changed a written rule and kept the facts fixed, nanoJev got both answers right in just **1.1%** of pairs with the original question wording.

[Architecture](#architecture) · [Benchmarks](#benchmarks) · [Written rules](#written-rules) · [Run it](#run-it) · [Run index](results.tsv)

## Architecture

![Case, question and option markers pass through seven encoder layers. One shared head scores each option.](benchmarks/architecture.svg)

**Pretraining.** I mixed 900M tokens of FineWeb-Edu with 100M tokens of English Wikipedia, split the text into 1,024-token windows and masked 30% of tokens. Over 30,517 steps on one RTX 4090, [validation loss](benchmarks/evalval.md) fell from 10.884 to 2.797. Training took about 47 minutes.

**Fine-tuning.** The [input formatter](nanojev/format.py) places an `[OPT]` marker before each answer. The [encoder](nanojev/model.py) reads the whole sequence. A [shared linear layer](nanojev/heads.py) turns each marker’s representation into a score. Training uses cross-entropy against the teacher’s probability distribution.

**Inference.** A temperature fitted for each question type adjusts how concentrated the probabilities are. Softmax then distributes probability across the available options. The same head handles yes/no, multiple-choice and score questions.

## Benchmarks

![Validation agreement rises from 59.6% without pretraining to 70.3% at 1B tokens. Ettin reaches 76.9%.](benchmarks/accuracy.svg)

Each encoder used the same fine-tuning recipe with three seeds. The table reports means over 600 validation questions, with the standard deviation across seeds for accuracy. Lower KL and Brier scores indicate closer agreement with the teacher’s probabilities.

| Model | Accuracy | Calibrated KL ↓ | Calibrated Brier ↓ |
|---|---:|---:|---:|
| Uniform | 22.7% | 0.480 | 0.260 |
| Class prior | 53.0% | 0.343 | 0.191 |
| TF-IDF | 59.2% | 0.305 | 0.169 |
| Random initialisation | 59.6 ± 1.4% | 0.299 | 0.170 |
| 10M tokens | 60.3 ± 3.6% | 0.290 | 0.165 |
| 100M tokens | 64.4 ± 2.2% | 0.279 | 0.159 |
| 300M tokens | 67.9 ± 1.9% | 0.232 | 0.133 |
| **nanoJev · 1B tokens** | **70.3 ± 3.2%** | **0.202** | **0.117** |
| [Ettin-17M](https://huggingface.co/jhu-clsp/ettin-encoder-17m) · released weights | 76.9 ± 0.5% | 0.137 | 0.077 |

**Both encoders have about 17 million parameters.** I pretrained nanoJev on 1 billion tokens. [Ettin-17M](https://huggingface.co/jhu-clsp/ettin-encoder-17m#training-details) was pretrained on roughly 2 trillion tokens, about 2,000 times as many. The training data and schedules also differed, so this comparison cannot isolate the effect of token count.

After 1 billion tokens, nanoJev gained **10.7 percentage points** over random initialisation (95% interval 7.1–14.3) and trailed Ettin by **6.6 points** (4.0–9.3). The intervals reflect variation across sampled cases only.

Calibration had mixed results. At 1B tokens, KL improved slightly from 0.203 to 0.202, while expected calibration error rose from 0.114 to 0.150.

[Per-seed metrics](benchmarks/validation.csv) · [Raw and calibrated scores with bootstrap intervals](benchmarks/stage1-summary.md)

## Written rules

Typed Decisions contains no written policies. To test whether the model uses a rule, I built pairs where changing only the rule reverses the correct answer.

![A £75 refund qualifies under a £100 limit and fails under a £50 limit.](benchmarks/rules.svg)

Independent random guesses get both answers right 25% of the time. After ordinary fine-tuning, both models scored below 3% across 240 groups and three seeds.

| Question wording | nanoJev 1B | Ettin-17M |
|---|---:|---:|
| Original | 1.1% | 2.1% |
| Direct yes/no | 1.9% | 0.1% |

### Does explicit practice help?

After a mixed-data pilot failed, I trained the models exclusively on generated policy questions. These are final-epoch development scores on 120 separate groups with one seed. The models did not take the 240-group test above.

| Training task | Questions | Steps | nanoJev 1B | Ettin-17M |
|---|---:|---:|---:|---:|
| Apply the rule | 47,872 | 29,920 | 9.8% | 1.5% |
| Read the stated outcome | 4,496 | 705 | 100% | — |

When the policy gave the answer directly, nanoJev learned to use it. Applying a rule to the case remained well below the 80% target. The control used a shorter training schedule and fewer examples, so it cannot isolate the cause of the gap.

[All policy scores and controls](benchmarks/policy.md) · [Development scores by epoch](benchmarks/diagnostics.csv)

## Limits

- Accuracy measures agreement with a teacher model. The same validation split selected the best epoch, which can inflate scores. The test split remained untouched.
- The 100M and 300M checkpoints come from one 1B run. The 10M run followed the same schedule for 305 steps separately.
- The policy experiment covers one training recipe. Performance on numerical limits was still improving when training stopped. The case alone sometimes hints at the answer, but cannot solve both halves of a pair.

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

The policy-training runs. Scores are in each run's `report.json`, under `history` as `policy_dev_pair`:

```bash
FLAGS="--seed 9 --policy-only --epochs 20 --patience 99 --policy-groups 500"
python finetune.py --name diag-1b --backbone runs/pt1b/final.pt $FLAGS
python finetune.py --name diag-ettin --backbone ettin $FLAGS
python told_control.py --name diag-told-1b --backbone runs/pt1b/final.pt --seed 9 --policy-only --epochs 5 --patience 99
```

The reported runs used the code versions listed in [BUILD.md](BUILD.md).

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
| This README | [Results](#results), limitations and [how to run the code](#run-it) |
| [BUILD.md](BUILD.md) | Implementation decisions, run history, problems and reviews |
| [PRD.md](PRD.md) | Original goals and success criteria. Only the first run was completed. The staged plan was superseded on 22 December 2026. |
