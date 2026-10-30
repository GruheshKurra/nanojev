# How the nanoJev codebase works

**Main idea:** pretrain a small encoder from random weights, attach one small head that scores each answer option, train it on typed questions, then measure it against a control that differs only in its starting weights.

**Reading order:** the sections follow the pipeline. Each one gives the idea, the maths with numbers, then the code file by file. All numbers are worked examples unless a line says otherwise. Nothing has been run yet.

![The pipeline: three data sources feed two training steps, and the trained model goes to three kinds of measurement](figures/pipeline.svg)

## Contents

1. [What the model takes and returns](#1-what-the-model-takes-and-returns)
2. [The input format](#2-the-input-format)
3. [The encoder](#3-the-encoder)
4. [Pretraining](#4-pretraining)
5. [The decision head](#5-the-decision-head)
6. [The losses](#6-the-losses)
7. [The decision data](#7-the-decision-data)
8. [Decision training](#8-decision-training)
9. [Evaluation](#9-evaluation)
10. [Configs, scripts and gates](#10-configs-scripts-and-gates)
11. [Tests](#11-tests)
12. [Known limits](#12-known-limits)

## 1. What the model takes and returns

**Why it exists:** an agent often needs fast yes/no, pick-one or rate-this decisions. A large language model is slow and costly for that. A small encoder can answer all of them in one forward pass.

**Input:** one state, plus typed questions.

| Type | Question | Options |
|---|---|---|
| `noul` | "The customer is owed money." | no, yes |
| `choice` | "Who should handle this?" | any list of labels |
| `score` | "How urgent is this?" | ordered levels |

**Output:** one probability distribution per question.

Three fields are formulas on that distribution and are not model outputs. Here is a real row from typed-decisions, `customer_service_000000`, question `churn_risk`, with levels 0 to 3:

$$ p = (0.100, 0.733, 0.167, 0.000) $$

The `score` is the expected level:

$$ \mathrm{score} = 0 \times 0.100 + 1 \times 0.733 + 2 \times 0.167 + 3 \times 0.000 = 1.067 $$

This matches the gold column, which holds 1.066667.

The `confidence` is how far the top probability sits above chance, on a 0 to 1 scale:

$$ \mathrm{confidence} = \frac{\max_i p_i - 1/K}{1 - 1/K} $$

Here $K$ is the number of options. With the same row:

$$ \mathrm{confidence} = \frac{0.733 - 0.25}{0.75} = 0.644 $$

**Code:** `decide` and `_confidence` in `nanojev/predict.py`. A test checks `_confidence` against two real gold rows.

## 2. The input format

**Main idea:** one sequence holds the state, the question and the options, with a marker token in front of each option.

**Why markers:** Laya gives all options one shared token budget, so big label sets lose text. With one marker per option, 77 labels keep 77 markers.

![One question laid out as tokens. Each option marker's hidden vector goes through one shared linear layer to give one logit](figures/input-format.svg)

**The marker is `[unused0]`.** The Ettin tokenizer has 83 spare tokens, ids 50285 to 50367. Using one means no embedding resize, so my model and the Ettin control keep the same vocabulary.

**Truncation order:** options are protected first because each one needs its marker. The question is capped at 128 tokens, and the state takes whatever room is left. If the options can't fit, `encode` raises `ValueError` so nothing is dropped silently.

Example with `max_len` 512, 5 options of 12 tokens each, and a 20-token question.

Fixed tokens are `[CLS]`, three `[SEP]` and 5 markers:

$$ 4 + 5 = 9 $$

Tokens used before the state:

$$ 9 + 20 + 5 \times 12 = 89 $$

Room left for the state:

$$ 512 - 89 = 423 $$

### `nanojev/format.py`, top to bottom

| Name | What it does |
|---|---|
| `Option`, `Question` | The data classes. `target` is a soft distribution, `gold` is a hard index. A question can have either or both. `case` groups questions from one state |
| `state_to_text` | Turns a JSON state into canonical text with sorted keys |
| `options_from_schema` | Turns a question's `criteria` into `Option`s. `noul` is always `no, yes`. `score` levels are `"0", "1", ...` |
| `question_from_schema` | Builds a `Question` from the JSON used by Jev and typed-decisions |
| `gold_to_target` | Puts a gold distribution in option order. This is the only place `true/false` becomes `yes/no` |
| `perturb_options` | Makes the second view for the consistency loss (section 6) |
| `QuestionTokenizer.encode` | Produces the token ids and the marker positions |
| `collate`, `collate_encoded` | Pad a batch and build the tensors |
| `TrainCollator` | Builds the main batch plus the perturbed views and the `inverse` map |

## 3. The encoder

**Main idea:** the same shape as ModernBERT, written in plain PyTorch, with state-dict keys identical to the `transformers` version.

**Why write it myself and keep the same keys:** I can read and defend every line, and Ettin's weights load with no key mapping. So my backbone and the control run through this same code, which is what PRD C6 needs. `tests/test_model.py` checks the logits against `transformers`.

### The shape

The POC uses Ettin-68M's config. Here is the parameter count, because it shows where the size goes.

**Symbols:** $d = 512$ hidden size, $m = 768$ intermediate size, $L = 19$ layers, $V = 50368$ vocab.

Embedding table:

$$ V d = 50368 \times 512 = 25788416 $$

One attention block has `Wqkv` and `Wo`:

$$ 3 d^2 + d^2 = 786432 + 262144 = 1048576 $$

One GeGLU block has `Wi` and `Wo`:

$$ 2 m d + m d = 786432 + 393216 = 1179648 $$

One layer has those two blocks plus `mlp_norm`:

$$ 1048576 + 1179648 + 512 = 2228736 $$

All layers, plus `attn_norm` in every layer except layer 0:

$$ 19 \times 2228736 + 18 \times 512 = 42355200 $$

The MLM head has `dense`, its norm and the decoder bias. The decoder's weight matrix is tied to the embeddings, so it adds nothing:

$$ d^2 + d + V = 262144 + 512 + 50368 = 313024 $$

Add the embedding norm and `final_norm`, $512$ each, and sum:

$$ 25788416 + 42355200 + 313024 + 512 + 512 = 68457664 $$

**Check:** a test asserts exactly 68,457,664, and also 16,913,600 for 17M and 149,655,232 for 150M.

**Notice:** 38 percent of the 68M is the embedding table. In Ettin-17M it is 76 percent, which is why I recommended against 17M for the POC.

### Alternating attention

Layers with `layer_id % 3 == 0` are global. The others only see 64 tokens either side.

- With 19 layers, the global ones are 0, 3, 6, 9, 12, 15, 18. That's 7 global and 12 local.
- A token at position 200 in a local layer sees positions 136 to 264.

**Padding detail in `Encoder.forward`:** padding is hidden as a key. A pad token far from any real token would then have nothing left to attend to, its row would turn NaN, and the NaN would spread. So each position can always see itself. This only affects pad rows, which nothing reads.

### RoPE

**Main idea:** instead of adding a position vector, rotate the query and key by an angle that depends on position.

**Why:** the dot product then depends only on the distance between two tokens, and the model can run at any length. That is what makes context extension possible.

Take a tiny head with 4 dimensions, so 2 frequencies. The code rotates dimensions in pairs. `rotate_half` does this:

$$ \mathrm{rotate\_half}(3, 5, 7, 9) = (-7, -9, 3, 5) $$

With angles $(a, b, a, b)$ at some position, the rotated query is:

$$ q' = (3\cos a - 7\sin a, 5\cos b - 9\sin b, 7\cos a + 3\sin a, 9\cos b + 5\sin b) $$

**Reads as:** the pair (3, 7) is rotated by $a$, and the pair (5, 9) by $b$.

The angle for frequency $i$ at position $t$ is:

$$ \theta_{t,i} = t \omega_i $$

where:

$$ \omega_i = \frac{1}{160000^{i/h}} $$

Here $h$ is the head dimension and $i = 0, 2, 4, \ldots$. For the POC, $h = 512 / 8 = 64$.

The first frequency:

$$ \omega_0 = \frac{1}{160000^{0}} = 1 $$

The second:

$$ \omega_2 = \frac{1}{160000^{2/64}} = e^{-11.983/32} = 0.688 $$

**Remember:** only queries and keys rotate. Values don't.

### GeGLU

**Main idea:** half of the projected vector decides how much of the other half passes.

$$ \mathrm{MLP}(x) = W_o(\mathrm{gelu}(v) \odot g) $$

where $(v, g)$ is $W_i(x)$ split in half. With $m = 768$, $W_i$ outputs 1536 numbers, and $v$ and $g$ have 768 each.

**Careful:** `gelu` goes on $v$ and $g$ stays raw. This is the order in `transformers`, and the logits test would catch a swap.

### `nanojev/model.py`, top to bottom

| Name | What it does |
|---|---|
| `EncoderConfig` | The shape. Default values are read from Ettin's `config.json` |
| `rotate_half` | The swap and sign flip shown above |
| `Attention` | Multi-head attention with RoPE, through PyTorch's `scaled_dot_product_attention` |
| `MLP` | GeGLU |
| `Layer` | Pre-norm block. Layer 0 skips `attn_norm`, because embeddings are already normalised |
| `Embeddings` | Token embedding, then a norm |
| `Encoder` | Builds the masks and runs all layers |
| `PredictionHead` | `dense`, GELU, norm |
| `EncoderForMLM` | Encoder, head and tied decoder. With labels it runs the head only on masked positions and returns the loss |
| `init_weights` | Truncated normal at std 0.02 for inputs, and $0.02 / \sqrt{2L}$ for output projections, so deep stacks don't blow up at the start |
| `num_params` | Counts parameters. The tied matrix counts once |
| `load_ettin` | Loads an Ettin checkpoint from Hugging Face into my classes |
| `load_mlm_checkpoint` | Loads one of my own pretraining checkpoints |

## 4. Pretraining

**Main idea:** hide 30 percent of the tokens and train the encoder to predict them.

**Why:** the weights start random. This is the step every other open Jev-style model skips by fine-tuning a backbone.

### Masking

Of the chosen tokens, 80 percent become `[MASK]`, 10 percent become a random word and 10 percent stay as they are. The last two stop the model trusting the input blindly. Only chosen tokens count in the loss.

With context 512, the loss sees about:

$$ 0.3 \times 510 = 153 $$

tokens per window.

**Sanity check for the first log line:** with random weights, every word is about equally likely, so the first loss should be near:

$$ \ln 50368 = 10.83 $$

A first loss far from 10.83 means something is wrong.

### The cost estimate

Each token costs about 6 times the parameter count in floating-point operations, for the forward and backward pass together.

Total for the POC:

$$ F = 6 N D = 6 \times 68457664 \times 5 \times 10^{9} = 2.05 \times 10^{18} $$

The config assumes a peak of $3 \times 10^{14}$ per second for the A40. That peak is my assumption and isn't measured. At 30 percent utilisation:

$$ 0.3 \times 3 \times 10^{14} = 9 \times 10^{13} $$

Time:

$$ \frac{2.05 \times 10^{18}}{9 \times 10^{13}} = 22800 \mathrm{\ s} = 6.3 \mathrm{\ hours} $$

**Remember:** this is a planning estimate. The `throughput` stage measures the real rate on the A40, and `results/poc/throughput.json` replaces this number.

### The learning rate

The schedule is measured in tokens: warmup, stable, then cosine decay. For the POC, with 5B tokens total:

- warmup ends at $0.02 \times 5 \times 10^{9} = 10^{8}$ tokens;
- decay starts at $0.8 \times 5 \times 10^{9} = 4 \times 10^{9}$ tokens;
- the final rate is $0.02 \times 0.0003 = 0.000006$.

### Context extension

The POC trains at context 512, then 1024 for the last 0.5B tokens. RoPE needs no new parameters for this, and the batch size drops so memory stays bounded.

Steps per stage:

$$ \frac{4.5 \times 10^{9}}{96 \times 512} = 91553 $$

$$ \frac{0.5 \times 10^{9}}{32 \times 1024} = 15259 $$

### The files

**`pretrain/tokenize_shards.py`** streams the mix (`fineweb-edu` 90 percent, English Wikipedia 10 percent) and writes token ids to disk as `uint16`. The vocab is below 65536, so 5B tokens take 10 GB. A hash of each document's text decides whether it goes to `val.bin`. When a source runs out, the stream restarts it, and the hash sends a repeated document to the same side, so validation text can't reach the training shards.

**`pretrain/dataset.py`:**

| Name | What it does |
|---|---|
| `apply_mlm_mask` | The 80/10/10 masking above, skipping special tokens |
| `ShardWindows` | Yields whole batches of random windows, read from memory-mapped shards. Each worker has its own random stream |
| `token_ids`, `train_shards` | Small helpers |

**`pretrain/train.py`:**

| Name | What it does |
|---|---|
| `lr_at` | The schedule above |
| `param_groups` | No weight decay on norms and biases |
| `build_loader`, `validation_loss` | The data loader, and MLM loss on fixed `val.bin` windows |
| `save_checkpoint` | Writes to a temp file, then renames, so a crash can't leave half a checkpoint |
| `main` | The loop. It resumes from `latest.pt`, logs tokens per second and MFU, saves snapshots every 1B tokens in the POC |

**`pretrain/probe.py`** freezes an encoder, mean-pools its output and fits logistic regression on GLUE's `sst2`, `cola` and `mrpc`. It runs on both my encoder and Ettin. The gap in points is Gate A.

## 5. The decision head

**Main idea:** read the hidden vector at each `[OPT]` marker, turn it into one number with one shared linear layer, and apply softmax over the question's options.

**Why one shared layer:** the head has no fixed label set, so it can answer a question it has never seen. All the reading of option text happens in the encoder.

Example with three options whose logits are $(3.2, 1.7, 0.4)$. Softmax divides each $e^{z_i}$ by the sum.

Subtract the largest logit first, which leaves the result unchanged:

$$ e^{0} = 1, \quad e^{-1.5} = 0.2231, \quad e^{-2.8} = 0.0608 $$

The sum:

$$ 1 + 0.2231 + 0.0608 = 1.2839 $$

The probabilities:

$$ p = (0.779, 0.174, 0.047) $$

**Padded options:** a batch mixes questions with different option counts. Padded slots get logit $-10^4$, so softmax gives them effectively zero.

### Temperature

**Why:** a neural network's probabilities are usually too sharp. Dividing the logits by $T > 1$ softens them without changing which option wins.

$$ p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}} $$

With $T = 2$ the same logits become $(1.6, 0.85, 0.2)$, which gives:

$$ p = (0.582, 0.275, 0.144) $$

There is one temperature per question type. They are fitted after training on the held-out validation split only. Fitting them on training data was Laya issue 186 in the PRD.

### `nanojev/heads.py`

| Name | What it does |
|---|---|
| `DecisionModel.forward` | Encoder, then marker positions, then logits |
| `calibrated_probs` | Temperature, then softmax |
| `from_backbone` | Starts from my MLM checkpoint or from `ettin:<repo>` |
| `save_decision_model`, `load_decision_model` | Save and load, temperatures included |
| `fit_temperature` | L-BFGS on $\log T$, minimising soft cross-entropy |

## 6. The losses

All of these live in `nanojev/losses.py`. `decision/train.py` combines them.

### Soft cross-entropy

**Why:** the teacher gives a distribution, and a question like "is this urgent?" can really be 60/30/10.

$$ \mathcal{L}_{\mathrm{soft}} = -\sum_i t_i \ln p_i $$

**Reads as:** the model pays more when it gives low probability to options the teacher likes.

With $t = (0.6, 0.3, 0.1)$ and $p = (0.779, 0.174, 0.047)$:

$$ \mathcal{L}_{\mathrm{soft}} = -(0.6 \ln 0.779 + 0.3 \ln 0.174 + 0.1 \ln 0.047) = 0.980 $$

### Ranked probability score

**Why:** on an ordered scale, predicting level 2 when the answer is level 3 is better than predicting level 0. Cross-entropy can't see this, because it treats levels as unrelated.

$$ \mathrm{RPS} = \frac{1}{K-1} \sum_{k=1}^{K-1} (F_k - G_k)^2 $$

Here $F_k$ and $G_k$ are the running totals of the predicted and target distributions.

**Reads as:** how far apart the two cumulative curves are.

With $p = (0.2, 0.5, 0.3)$ and $t = (0, 1, 0)$:

$$ F = (0.2, 0.7), \quad G = (0, 1) $$

$$ \mathrm{RPS} = \frac{(0.2 - 0)^2 + (0.7 - 1)^2}{2} = \frac{0.04 + 0.09}{2} = 0.065 $$

**Now change just one thing:** move the 0.2 from level 0 to level 2, so $p = (0, 0.5, 0.5)$. The accuracy-relevant mass on level 1 is the same, and only the misplaced mass moved closer to level 1.

$$ F = (0, 0.5), \quad G = (0, 1) $$

$$ \mathrm{RPS} = \frac{0 + 0.25}{2} = 0.125 $$

**Notice:** RPS got worse here, because the error is now all above the target and doesn't partly cancel in the running total. So RPS measures the shape of the whole distribution, and it isn't only about the distance from the top level.

### The RLCD-style stage

**Main idea:** add noise to the logits, score the noisy prediction with a proper scoring rule, and move the logits in the direction of noise that scored better than average.

**Why:** the reward is itself a calibration measure, so the model is trained directly on calibrated decisions. TypeSafe hasn't published their method, so this follows Laya's public description.

We want to see exactly how this is derived:

$$ \frac{\partial \mathcal{L}}{\partial z} = -\frac{1}{S} \sum_{s=1}^{S} (r_s - \bar{r}) \frac{\epsilon_s}{\sigma^2} $$

**Start:** the model's logits are $z$. The policy samples $z' = z + \epsilon$ with $\epsilon \sim \mathcal{N}(0, \sigma^2 I)$. **Key idea:** REINFORCE, with the log-density of a Gaussian. Subtracting the mean reward $\bar{r}$ only reduces variance.

**Step 1: the log-density.** Recall the Gaussian density, ignoring terms without $z$:

$$ \log \pi(z' \mid z) = -\frac{\lVert z' - z \rVert^2}{2\sigma^2} $$

**Step 2: its gradient.** Use the chain rule on the square. The inner derivative with respect to $z$ is $-1$:

$$ \frac{\partial}{\partial z} \log \pi(z' \mid z) = \frac{2(z' - z)}{2\sigma^2} $$

The 2s cancel:

$$ \frac{\partial}{\partial z} \log \pi(z' \mid z) = \frac{z' - z}{\sigma^2} $$

Substitute $z' - z = \epsilon$:

$$ \frac{\partial}{\partial z} \log \pi(z' \mid z) = \frac{\epsilon}{\sigma^2} $$

This is our first result.

**Step 3: the loss.** REINFORCE minimises minus the advantage times the log-density, with the advantage held constant:

$$ \mathcal{L} = -\frac{1}{S} \sum_{s=1}^{S} (r_s - \bar{r}) \log \pi(z'_s \mid z) $$

**Step 4: assemble.** Put the result from step 2 into step 3:

$$ \boxed{\frac{\partial \mathcal{L}}{\partial z} = -\frac{1}{S} \sum_{s=1}^{S} (r_s - \bar{r}) \frac{\epsilon_s}{\sigma^2}} $$

**Reads as:** gradient descent moves $z$ towards noise that beat the average, and away from noise that lost to it.

**Check with numbers.** Take $z = (0.5, -0.5)$, target $(1, 0)$, $\sigma = 0.5$, and two samples $\epsilon_1 = (0.2, -0.2)$, $\epsilon_2 = (-0.2, 0.2)$.

The reward is the log score minus Brier. Sample 1 has $z' = (0.7, -0.7)$, which gives $p_1 = 0.802$:

$$ r_1 = \ln 0.802 - 2(0.198)^2 = -0.220 - 0.078 = -0.299 $$

Sample 2 has $z' = (0.3, -0.3)$, which gives $p_1 = 0.646$:

$$ r_2 = \ln 0.646 - 2(0.354)^2 = -0.437 - 0.251 = -0.688 $$

The mean:

$$ \bar{r} = \frac{-0.299 - 0.688}{2} = -0.494 $$

The advantages:

$$ r_1 - \bar{r} = 0.195, \quad r_2 - \bar{r} = -0.195 $$

The gradient for the first logit:

$$ -\frac{1}{2} \cdot \frac{0.195 \times 0.2 + (-0.195) \times (-0.2)}{0.25} = -0.156 $$

**Meaning:** the gradient is negative, so descent raises the first logit, which is the correct option.

`test_rlcd_gradient_by_hand` checks this number against autograd.

**Remember:** only `advantage` is detached from the graph. The reward needs no gradient, because the score-function trick replaces it.

### Consistency

**Why:** Luni's probes show Laya's verdict flips when options are renamed. The answer shouldn't depend on an option's name or position.

Each `choice` or `noul` question also appears with options reordered, and `choice` options with descriptions get renamed to "option 1", "option 2". `perturb_options` returns `perm`, where `view.options[i]` is original option `perm[i]`.

To compare the two distributions, the view has to be put back in the original order. `inverse[j]` is the view position that holds original option $j$.

Example with `perm = [2, 0, 1]`. View position 0 holds original 2, position 1 holds original 0, position 2 holds original 1. So:

$$ \mathrm{inverse} = [1, 2, 0] $$

Then the symmetric KL divergence is:

$$ \mathcal{L}_{\mathrm{cons}} = \frac{1}{2} \mathrm{KL}(p \Vert q) + \frac{1}{2} \mathrm{KL}(q \Vert p) $$

With $p = (0.75, 0.25)$ and $q = (0.25, 0.75)$, one direction is:

$$ \mathrm{KL}(p \Vert q) = 0.75 \ln 3 + 0.25 \ln \frac{1}{3} = 0.5 \ln 3 = 0.549 $$

The other direction is equal here, so $\mathcal{L}_{\mathrm{cons}} = 0.549$.

**Score questions are never reordered.** That would change what the question means and break RPS.

## 7. The decision data

**Main idea:** give the model many kinds of decision, because small encoders fail on families they have never seen.

**Why this matters:** JevBench's Intelligence axis is chance-corrected and clipped at 0. A model with near-chance accuracy on unseen families gets 0 there, whatever its calibration.

### `data/recast.py`

Turns public datasets into typed questions, with varied instruction wording.

| Source | Type | How |
|---|---|---|
| `commonsense_qa` | choice | The answers are the options |
| `snli` | choice, noul | Premise and hypothesis are the state |
| `boolq` | noul | Passage is the state, question is the question |
| `clinc_oos` | choice | A random 5 to 16 labels each time, so the model must read the options |
| `go_emotions` | choice | Single-label rows, random label subset |
| `civil_comments` | noul, score | The toxicity fraction gives soft targets directly |

### `data/synth_generate.py`

The teacher writes a realistic state and 4 to 7 questions for one of 40 families. `parse_case` throws away anything malformed.

**Customer service, invoices, agent traces and security incidents aren't in the list.** Those are the four typed-decisions workflows, and PRD C5 excludes evaluation families. The PRD's section 6.5 lists invoices, logs and agent traces as example synthetic states, which conflicts with C5. I went with C5, so the general model stays zero-shot on those workflows.

### `data/teacher.py` and `data/teacher_label.py`

**Main idea:** show the teacher the options as letters, ask for one letter, and read the next-token log-probabilities.

Option order is shuffled per question, to cancel any preference for "A". A letter missing from the top 20 log-probabilities gets a floor of $\ln(10^{-4})$. If the letters together hold under 0.5 of the probability, the teacher wasn't really answering, so the question is rejected and no target is invented. Questions with more than 12 options aren't sent to the teacher.

**The POC teacher is quantised.** Qwen3-30B-A3B has 30.5B parameters, about 61 GB in bf16, which doesn't fit in 48 GB. The RedHatAI w4a16 copy has the same parameters at 4 bits, so it fits with room for the cache.

### `data/calibrate.py`

**Why:** temperature-scaled teachers give better soft labels than raw ones. The gold sample is split in half: one half fits $T$ by grid search, and the other half measures ECE. That second half is Gate B.

Example with log-probabilities $(-0.4, -1.4, -3.1)$. At $T = 1$:

$$ p = (0.697, 0.256, 0.047) $$

At $T = 2$:

$$ p = (0.536, 0.325, 0.139) $$

With several teachers, their scaled distributions are averaged.

### `data/contamination.py` and `data/build_train.py`

A 13-gram is 13 words in a row. `ngrams` lowercases and strips punctuation, so small edits can't hide a copy. `evaluation_ngrams` collects every 13-gram from typed-decisions, the JevBench public split, BANKING77 and PhishNChips.

`build_train.py` merges everything, drops any question with a hit, then splits by family and by case:

- `holdout.jsonl` holds whole families the model never trains on. This is the generality check before any JevBench claim.
- `val.jsonl` splits by `case`, so questions from one state can't sit on both sides. Questions in the teacher's calibration sample can't go here, because their gold labels already shaped the training targets. Held-out families stay out of that sample too.

`contamination.py` then runs again on the final files and must report 0. Sealed JevBench items can't be checked, and the report says so. The pretraining web text isn't checked either, because of its size.

## 8. Decision training

**File:** `decision/train.py`. The same file trains my backbone, the control, the td variant and all the ablations.

The total loss for a batch:

$$ \mathcal{L} = \frac{1}{2}(\mathcal{L}_{\mathrm{sup}} + \mathcal{L}_{\mathrm{sup}}^{\mathrm{view}}) + \lambda_{\mathrm{rl}} \mathcal{L}_{\mathrm{rlcd}} + \lambda_{\mathrm{c}} \mathcal{L}_{\mathrm{cons}} $$

For the POC, $\lambda_{\mathrm{c}} = 0.5$. $\lambda_{\mathrm{rl}}$ is 0 for the first 6000 steps and 0.2 for the last 2000.

The two supervised terms are averaged. `--no_consistency` then drops the views and the KL term and leaves the supervised loss at the same scale.

| Name | What it does |
|---|---|
| `supervised_loss` | Soft cross-entropy where a soft target exists, hard cross-entropy where gold exists, RPS on score questions. A row with both pays both |
| `training_step` | Adds the RLCD and consistency parts |
| `evaluate` | Runs the scoring from section 9 on a question list |
| `fit_temperatures` | One temperature per type, on the validation split |
| `lr_at` | Warmup, then cosine |
| `harden` | The hard-labels ablation |
| `main` | Loads data and backbone, trains, keeps the best checkpoint by validation KL, fits temperatures, writes `final.pt` and the JSON result |

The best checkpoint is chosen by KL and not accuracy, because calibration is the point of this model.

**The four E4 ablations** are `--no_consistency`, `--no_rlcd`, `--hard_only` and `--shared_budget`. They run on the control, so a backbone problem can't be mistaken for a component effect.

**`--shared_budget` is an approximation of Laya.** It splits a 256-token budget equally between options and keeps every marker. Laya's real head works differently.

## 9. Evaluation

### `nanojev/metrics.py`

These follow the benchmark's own scorer, `bench/score_with_jobs.py`.

**Accuracy:** the top option of the prediction is compared with the top option of gold. Gold is a distribution, so this measures agreement with the teacher that made gold.

**Brier** is the squared error over all options. With $p = (0.5, 0.25, 0.25)$ and $g = (0.25, 0.5, 0.25)$:

$$ \mathrm{Brier} = 0.25^2 + 0.25^2 + 0^2 = 0.125 $$

**KL from gold:**

$$ \mathrm{KL}(g \Vert p) = \sum_i g_i \ln \frac{g_i}{p_i} $$

With the same numbers:

$$ \mathrm{KL} = 0.25 \ln 0.5 + 0.5 \ln 2 + 0.25 \ln 1 = 0.173 $$

**ECE** bins predictions by confidence and compares each bin's confidence with its accuracy.

$$ \mathrm{ECE} = \sum_b \frac{n_b}{n} \lvert \mathrm{acc}_b - \mathrm{conf}_b \rvert $$

Example with four predictions, confidences 0.95, 0.95, 0.55, 0.55, and results right, wrong, right, right. The high bin has accuracy 0.5, and the low bin has accuracy 1:

$$ \mathrm{ECE} = 0.5 \times \lvert 0.5 - 0.95 \rvert + 0.5 \times \lvert 1 - 0.55 \rvert = 0.45 $$

**Soft accuracy** is the overlap of the two distributions, $\sum_i \min(p_i, g_i)$. With the numbers above it is 0.75. The PRD names this metric without defining it, so this definition is mine.

**Bootstrap intervals** resample cases, not decisions, because five questions about one state aren't independent. 400 cases give roughly plus or minus 2 points (the PRD's figure).

### The eval scripts

| File | What it measures |
|---|---|
| `evals/typed_decisions.py` | The test split, overall and by type and workflow |
| `evals/baselines.py` | Laya and OpenDecider-nano through the same scoring. Gate 0 |
| `evals/general.py` | BANKING77 with all 77 labels. PhishNChips with AUROC |
| `evals/probes.py` | Luni's 11 assertions, the option flip rate, and $\lvert P(\mathrm{yes} \mid q) + P(\mathrm{yes} \mid \mathrm{not}\ q) - 1 \rvert$ |
| `evals/latency.py` | p50 and p95 for 1, 10 and 50 questions on GPU and CPU |
| `evals/jevbench_adapter.py` | The adapter in JevBench's format, plus my own per-tier summary |

**JevBench's chance correction** is the core of its Intelligence axis. With accuracy 0.50 on 4-option questions:

$$ \frac{0.50 - 0.25}{1 - 0.25} = 0.333 $$

So a model at chance scores 0, however well calibrated it is.

**Local JevBench numbers are not official.** The JSON says `"official": false`. Sealed items are scored only by the maintainer, and speed and cost need their rules.

## 10. Configs, scripts and gates

Three YAML files share the same keys, and a test checks that. This is what makes the POC-to-full step a config change.

**`scripts/pod_setup.sh`** makes four environments. vLLM pins its own torch and `opendecider` needs transformers 5, so they can't share one.

**`scripts/run_all.sh`** runs every stage in order and writes a marker file after each one, so rerunning continues. The order puts cheap checks first:

1. Baselines, tokenizing and the throughput test, then Gate 0.
2. Decision data and contamination, then Gate B.
3. The control and its evals, then Gate C. The control needs no pretraining, so a broken pipeline shows up before the long step.
4. Pretraining and the probe, then Gate A, which only reports. The gap is the thing being measured, and PRD section 13 continues if it fails.
5. My backbone, the td fine-tune, the ablations and the report.

The OpenDecider baseline can fail without stopping the run, because no gate reads it.

**`scripts/tmux_job.sh`** starts any command in a named tmux session with a log file.

**`scripts/check_gates.py`** reads the result JSON and exits 1 on a failure, which stops `run_all.sh`. `--report_only` records the result and never stops the run.

**`scripts/make_figures.py`** builds the curve and the table from JSON only, so no number gets typed in by hand.

**`nanojev/utils.py`** and **`nanojev/config.py`** hold the seed, JSON and logging helpers, and the config loader.

## 11. Tests

Run them on the pod with `.venv/bin/python -m pytest -q`. They need no downloads.

| File | The check that matters most |
|---|---|
| `tests/test_model.py` | My logits equal `transformers` on the same weights, with and without padding |
| `tests/test_format.py` | `inverse` recovers the original order. `noul` maps correctly |
| `tests/test_losses.py` | The RLCD gradient and the RPS match the hand calculations above |
| `tests/test_metrics.py` | ECE, KL and Brier by hand. Confidence matches real gold rows |
| `tests/test_pipeline.py` | Config keys match. One real training step changes the weights |

## 12. Known limits

- **Nothing has been run.** Only static checks were done. The first real test is `pod_setup.sh` on the pod.
- **No FlashAttention.** Local layers use a mask over the full attention matrix, so they cost as much as global layers. This is simple and exact but slower than ModernBERT's real speed. It matters more at the full run's long contexts, so measure it first.
- **Gate A isn't token-matched on the POC.** It compares my 5B-token encoder with the final Ettin-68M. A token-matched comparison needs the mapping from checkpoint tag to token count in `jhu-clsp/ettin-checkpoints`.
- **The pretraining mix is simpler than Ettin's.** Ettin used a wider data mix and 2T tokens. Mine is `fineweb-edu` and Wikipedia.
- **One question per sequence.** The PRD asks Phase 0 to compare packing several questions into one sequence against batching them. I only built batching, because it is simpler and needs no question-local attention masks.
- **The `noul` complement term isn't in the training loss.** The PRD marks it optional. Complement error is still measured in `evals/probes.py`.
- **Dropout is off.** Ettin's config has all dropouts at 0, so I left them out of the code.
