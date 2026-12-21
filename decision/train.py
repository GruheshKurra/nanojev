"""Decision training: distillation, then the RLCD-style stage, plus the consistency loss.

The same script trains my backbone and the Ettin control, so only the starting weights differ (PRD C6).

Run:
  python -m decision.train --config legacy/configs/poc.yaml --backbone scratch --name general
  python -m decision.train --config legacy/configs/poc.yaml --backbone control --name control
  python -m decision.train --config legacy/configs/poc.yaml --variant td --init <general>/final.pt --name td
  python -m decision.train --config legacy/configs/poc.yaml --variant td --backbone control --init <control>/final.pt --name control_td
  python -m decision.train --config legacy/configs/poc.yaml --backbone control --name no_rlcd --no_rlcd
"""

import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer

from nanojev.config import artifact_dir, load_config, results_dir
from nanojev.format import TYPE_IDS, Question, QuestionTokenizer, TrainCollator
from nanojev.heads import fit_temperature, from_backbone, load_decision_model, save_decision_model
from nanojev.losses import (
    hard_cross_entropy,
    noisy_objective,
    ranked_probability_score,
    soft_cross_entropy,
    symmetric_kl,
)
from nanojev.metrics import score_one, summarise
from nanojev.predict import predict_logits, predict_probs
from nanojev.scoring import SCORER_REVISION, typed_row
from nanojev.typed_decisions import load_typed_decisions, split_by_case
from nanojev.utils import RunLog, autocast, device, read_jsonl, set_seed, write_json
from pretrain.train import trim_log

SCORE_TYPE = TYPE_IDS["score"]


def supervised_loss(logits, batch, w, *, reduce=True):
    """Soft cross-entropy where a soft target exists, hard where gold exists, RPS on score questions."""
    has_gold = batch["gold"] >= 0
    has_soft = batch["has_soft"]
    loss = torch.zeros(logits.shape[0], device=logits.device)
    if has_soft.any():
        loss = loss + w["soft_weight"] * soft_cross_entropy(logits, batch["target"]) * has_soft
    if has_gold.any():
        hard = hard_cross_entropy(logits, batch["gold"].clamp(min=0))
        loss = loss + w["hard_weight"] * hard * has_gold
    is_score = batch["type_ids"] == SCORE_TYPE
    if is_score.any():
        probs = F.softmax(logits, dim=-1)
        rps = ranked_probability_score(probs, batch["target"], batch["opt_mask"])
        loss = loss + w["rps_weight"] * rps * is_score
    return loss.mean() if reduce else loss


def forward(model, batch):
    return model(batch["input_ids"], batch["attention_mask"], batch["opt_pos"], batch["opt_mask"])


def training_step(model, batch, losses, rlcd_weight, flags):
    logits = forward(model, batch)
    per_row = supervised_loss(logits, batch, losses, reduce=False)
    if "view" in batch:
        view_logits = forward(model, batch["view"])
        index = batch["view_index"]
        other = supervised_loss(view_logits, batch["view"], losses, reduce=False)
        per_row = per_row.index_copy(0, index, (per_row[index] + other) / 2)
    supervised = per_row.mean()
    total = supervised
    parts = {"supervised": supervised.detach().item()}

    if rlcd_weight > 0 and not flags["no_rlcd"]:
        is_score = batch["type_ids"] == SCORE_TYPE
        rl, reward = noisy_objective(
            logits,
            batch["target"],
            batch["opt_mask"],
            is_score,
            losses["rlcd_sigma"],
            losses["rlcd_samples"],
            direct=flags.get("direct", False),
        )
        rl = rl.mean()
        parts["reward"] = reward.mean().item()
        if "variance_seed" in flags:
            from nanojev.losses import estimator_variance

            parts["aux_logit_gradient_variance"] = estimator_variance(
                logits,
                batch["target"],
                batch["opt_mask"],
                is_score,
                losses["rlcd_sigma"],
                losses["rlcd_samples"],
                flags["direct"],
                flags["variance_seed"],
            )
        total = total + rlcd_weight * rl
        parts["rlcd"] = rl.detach().item()

    if "view" in batch and not flags["no_consistency"]:
        view = batch["view"]
        k = view["opt_mask"].shape[1]
        original = logits[batch["view_index"]][:, :k]
        log_original = F.log_softmax(original, dim=-1)
        log_view = F.log_softmax(view_logits, dim=-1).gather(1, batch["inverse"])
        # Rows with fewer than k options keep their padding at the end in both orderings.
        consistency = symmetric_kl(log_original, log_view, view["opt_mask"]).mean()
        total = total + losses["consistency_weight"] * consistency
        parts["consistency"] = consistency.detach().item()
    return total, parts


def to_device(batch, dev):
    out = {}
    for key, value in batch.items():
        out[key] = to_device(value, dev) if isinstance(value, dict) else value.to(dev, non_blocking=True)
    return out


def evaluate(model, qtok, questions, batch_size, dev):
    probs = predict_probs(model, qtok, questions, batch_size, dev)
    rows = [
        typed_row(q, p) if q.gold_order else score_one(p, q.effective_target())
        for p, q in zip(probs, questions, strict=True)
    ]
    result = summarise(rows)
    for qtype in TYPE_IDS:
        result[qtype] = summarise([r for r, q in zip(rows, questions) if q.qtype == qtype])
    return result


def fit_temperatures(model, qtok, questions, batch_size, dev):
    """Fit per-type temperatures on held-out questions only, never on training data."""
    logits = predict_logits(model, qtok, questions, batch_size, dev)
    fitted = {}
    for qtype, type_id in TYPE_IDS.items():
        index = [i for i, q in enumerate(questions) if q.qtype == qtype]
        if not index:
            continue
        k = max(len(questions[i].options) for i in index)
        padded = torch.full((len(index), k), -1e4)
        mask = torch.zeros((len(index), k), dtype=torch.bool)
        target = torch.zeros((len(index), k))
        for row, i in enumerate(index):
            n = len(questions[i].options)
            padded[row, :n] = logits[i]
            mask[row, :n] = True
            target[row, :n] = torch.tensor(questions[i].effective_target())
        value = fit_temperature(padded, target, mask)
        model.temperature[type_id] = value
        fitted[qtype] = value
    return fitted


def lr_at(step, total, base, warmup_frac=0.05):
    """Warmup then cosine over one stage. `step` counts from the start of that stage."""
    warmup = max(1, int(warmup_frac * total))
    if step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def load_questions(path):
    return [Question.from_json(r) for r in read_jsonl(path)]


def harden(questions):
    """E4 hard-labels ablation: every soft target becomes its argmax."""
    for q in questions:
        if q.gold is None and q.target is not None:
            q.gold = int(np.argmax(q.target))
        q.target = None
    return questions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--backbone", default="scratch", help="scratch, control, or an explicit backbone spec"
    )
    parser.add_argument("--variant", choices=["general", "td"], default="general")
    parser.add_argument("--init", help="decision checkpoint to continue from; used by the td variant")
    parser.add_argument("--no_consistency", action="store_true")
    parser.add_argument("--no_rlcd", action="store_true")
    parser.add_argument("--hard_only", action="store_true")
    parser.add_argument("--shared_budget", action="store_true")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    cfg = load_config(args.config)
    d = cfg["decision"]
    seed = cfg["seed"] if args.seed is None else args.seed
    set_seed(seed)
    dev = device()
    flags = {"no_consistency": args.no_consistency, "no_rlcd": args.no_rlcd}

    run_dir = artifact_dir(cfg, "decision", args.name)
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    budget = d["shared_option_budget"] if args.shared_budget else None
    qtok = QuestionTokenizer(tokenizer, d["max_len"], budget)

    decisions = artifact_dir(cfg, "decisions")
    if args.variant == "td":
        all_td = load_typed_decisions("train", SCORER_REVISION)
        test = load_typed_decisions("test", SCORER_REVISION)
        if {q.case for q in all_td} & {q.case for q in test}:
            raise ValueError("typed-decisions train and test cases overlap")
        train, val = split_by_case(all_td, d["td_val_fraction"], cfg["seed"])
        holdout = []
        stages = [d["td_finetune"]]
    else:
        train, val = load_questions(decisions / "train.jsonl"), load_questions(decisions / "val.jsonl")
        holdout = load_questions(decisions / "holdout.jsonl")
        stages = d["stages"]
    val, calibration = split_by_case(val, 0.5, cfg["seed"])
    # One half of validation picks best.pt, the other is read only by Gate C.
    val, gate = split_by_case(val, 0.5, cfg["seed"] + 1)
    if not val or not gate or not calibration or d["batch_size"] <= 0 or len(train) < d["batch_size"]:
        raise ValueError("need a complete training batch and separate validation, gate and calibration cases")
    if {q.case for q in train} & {q.case for q in val + gate + calibration}:
        raise ValueError("overlapping training and held-out cases")
    if args.hard_only:
        train = harden(train)

    if args.init:
        model = load_decision_model(args.init)
        model.temperature.fill_(1.0)
    else:
        spec = {
            "scratch": str(artifact_dir(cfg, "pretrain") / "final.pt"),
            "control": cfg["control"]["backbone"],
        }
        model = from_backbone(spec.get(args.backbone, args.backbone))
    model = model.to(dev)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=stages[0]["lr"], weight_decay=d["weight_decay"], fused=dev == "cuda"
    )
    total_steps = sum(stage["steps"] for stage in stages)

    identity = {"args": vars(args), "cfg": cfg}
    step, best_val = 0, float("inf")
    latest = run_dir / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state.get("identity") != identity:
            raise ValueError("wrong legacy training checkpoint")
        torch.set_rng_state(state["cpu"])
        if state["cuda"]:
            torch.cuda.set_rng_state_all(state["cuda"])
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, best_val = state["step"], state["best_val"]
        print(f"resumed at step {step}, best validation KL {best_val:.4f}")

    log_path = results_dir(cfg) / f"decision_{args.name}.jsonl"
    trim_log(log_path, step)
    log = RunLog(log_path, f"{cfg['run_name']}-{args.name}", cfg)
    bar = tqdm(total=total_steps, initial=step, desc=args.name, dynamic_ncols=True)
    last_save = time.time()

    model.train()
    stage_end = 0
    for stage_index, stage in enumerate(stages):
        stage_start, stage_end = stage_end, stage_end + stage["steps"]
        if step >= stage_end:
            continue
        # Each stage picks its own best checkpoint, so best.pt always comes from the last stage. Otherwise a distill
        # checkpoint could win and the RLCD stage would be missing from the model being reported.
        if step == stage_start:
            best_val = float("inf")
        print(f"stage {stage_index + 1} of {len(stages)}: {stage['name']}")
        while step < stage_end:
            size = d["batch_size"]
            batches = len(train) // size
            epoch, skip = divmod(step - stage_start, batches)
            generator = torch.Generator().manual_seed(seed + stage_index * total_steps + epoch)
            order = torch.randperm(len(train), generator=generator).tolist()
            for i in range(skip, batches):
                if step >= stage_end:
                    break
                collator = TrainCollator(qtok, not args.no_consistency, seed + step, d["rename_options"])
                batch = to_device(collator([train[j] for j in order[i * size : (i + 1) * size]]), dev)
                for group in optimizer.param_groups:
                    group["lr"] = lr_at(step - stage_start, stage["steps"], stage["lr"])
                with autocast(dev):
                    loss, parts = training_step(model, batch, d["losses"], stage["rlcd_weight"], flags)
                optimizer.zero_grad(set_to_none=True)
                if not torch.isfinite(loss):
                    raise ValueError("non-finite decision loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), d["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                step += 1
                bar.update(1)

                if step % d["log_every_steps"] == 0:
                    bar.set_postfix(loss=f"{float(loss):.3f}")
                    log.log(step, loss=float(loss), **parts)

                if step % d["eval_every_steps"] == 0 or step == stage_end:
                    metrics = evaluate(model, qtok, val, d["eval_batch_size"], dev)
                    model.train()
                    log.log(
                        step,
                        val_kl=metrics["kl_from_gold"],
                        val_accuracy=metrics["accuracy"],
                        val_brier=metrics["brier"],
                    )
                    if metrics["kl_from_gold"] < best_val:
                        best_val = metrics["kl_from_gold"]
                        save_decision_model(model, run_dir / "best.pt", step=step)

                if step == stage_end or time.time() - last_save >= min(10, d["checkpoint_minutes"]) * 60:
                    # Written to a temp file first, so a crash mid-save cannot destroy the last good checkpoint.
                    tmp = latest.with_suffix(".tmp")
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "step": step,
                            "best_val": best_val,
                            "identity": identity,
                            "cpu": torch.get_rng_state(),
                            "cuda": torch.cuda.get_rng_state_all() if dev == "cuda" else [],
                        },
                        tmp,
                    )
                    tmp.replace(latest)
                    last_save = time.time()
    bar.close()

    # Temperatures are fitted on the best checkpoint, using the separate held-out calibration split.
    model = load_decision_model(run_dir / "best.pt").to(dev)
    temperatures = fit_temperatures(model, qtok, calibration, d["eval_batch_size"], dev)
    save_decision_model(model, run_dir / "final.pt", temperatures=temperatures)

    result = {
        "name": args.name,
        "variant": args.variant,
        "backbone": args.backbone,
        "init": args.init,
        "seed": seed,
        "ablations": {
            "no_consistency": args.no_consistency,
            "no_rlcd": args.no_rlcd,
            "hard_only": args.hard_only,
            "shared_budget": args.shared_budget,
        },
        "temperatures": temperatures,
        "val": evaluate(model, qtok, val, d["eval_batch_size"], dev),
        "gate": evaluate(model, qtok, gate, d["eval_batch_size"], dev),
        "gate_cases": len({q.case for q in gate}),
    }
    if args.init:
        start = load_decision_model(args.init).to(dev)
        result["gate_zero_shot"] = evaluate(start, qtok, gate, d["eval_batch_size"], dev)
    if holdout:
        result["heldout_families"] = evaluate(model, qtok, holdout, d["eval_batch_size"], dev)
    write_json(results_dir(cfg) / f"decision_{args.name}.json", result)
    print(result)


if __name__ == "__main__":
    main()
