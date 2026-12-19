# Changelog

## Unreleased

Full codebase for the POC and the full run. Nothing has been run on a GPU yet.

Fixes from a full review, all before any run:

- Gate C scores `control_td`, the control fine-tuned on typed-decisions. It used to score the zero-shot control against a fine-tuned model's number.
- Synthetic prompts vary in situation, setting and form, each request has its own seed, and duplicate states are dropped.
- Each decision-training stage has its own warmup and cosine, and `best.pt` always comes from the last stage.
- Malformed criteria from the teacher no longer crash generation, and raw answers are saved first (`--from_raw` parses them again).

Compute and cost log: empty. The hourly price is read from RunPod and added here before any pod starts.
