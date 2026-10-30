# Research notes

Checked on 30 Oct 2026 against primary pages. Where these disagree with `PRD.md`, these are newer. Competitor numbers are reported by their sources and have not been re-measured here.

## Encoder shapes

Read from each `config.json` on Hugging Face.

| Model | Hidden | Intermediate | Layers | Heads |
|---|---|---|---|---|
| `jhu-clsp/ettin-encoder-17m` | 256 | 384 | 7 | 4 |
| `jhu-clsp/ettin-encoder-68m` | 512 | 768 | 19 | 8 |
| `jhu-clsp/ettin-encoder-150m` | 768 | 1152 | 22 | 12 |

All three use global attention every third layer, a 128-token local window and RoPE theta 160000 for both layer kinds. The vocab is 50368.

The attention and MLP code was read from `modeling_modernbert.py` in transformers v4.57.1.

## Where the PRD is out of date

- **JevBench public split.** The repo's `datasets/public/` holds 48 easy + 111 hard + 72 original = 231 items at the pinned commit. The PRD says 904 open items.
- **JevBench version.** The README now reaches v1.6.1 and uses a different scoring rule to the v1.5.4 board in the PRD. The README also describes the composite in more than one way across versions. Quote only same-version comparisons, and read `docs/METHOD-*.md` for the version being compared against.
- **Small models.** The typed-decisions zero-shot table now lists nanoGentzen-Jev-v3 (4.93M, neuro-symbolic, marked as still in development) at a reported 0.731 accuracy, KL 0.150, Brier 0.081, ECE 0.087. This weakens the PRD's claim that small models fail on this benchmark. It says "testing/development phase" on its card, so I have not verified it.
- **Top of the board.** Reported zero-shot leader: Quyet-1.0-Large (31B) at 0.791. OpenDecider-nano's 0.796 in the PRD should be compared with the separate "fitted or fine-tuned on train" table, because the dataset card says the two tables are not comparable.
- **Stale leaderboard rows.** Jev 1.13.0 scored 63.29 on the JevBench score in the current README, against 72.1 composite in the PRD's v1.5.4 row. These are different versions and formulas.

## How typed-decisions scores

From `bench/score_with_jobs.py` and the dataset card:

- Gold is the mean of three teacher samples. Accuracy compares the argmax of the prediction with the argmax of gold, so it measures agreement with that teacher.
- References on the card: prior 0.470, perfect factor recovery 0.704, teacher self-agreement 0.735.
- The card says scores well above 0.735 mean a model is learning the teacher's quirks. This affects H1 in the PRD, which targets 0.796.
- It reports KL from gold, Brier and ECE next to accuracy. This repo's `nanojev/metrics.py` uses the same formulas.

## Probe source

The eleven assertions in `evals/probes.py` come from `bench/probe.py` in `Luni/laya-jev-benchmark` (Apache-2.0). Luni reports that Laya fails 7 of 11.

## Things I could not check without running code

- The answer format of the `opendecider` package beyond its README example.
- Whether vLLM's chat template call accepts `enable_thinking` for a second teacher other than Qwen3.
- Which Ettin checkpoint tag matches a given token count. The tags on `jhu-clsp/ettin-encoder-68m` are named like `decay8210`, and the mapping would have to come from `jhu-clsp/ettin-checkpoints`.
