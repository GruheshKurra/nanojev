import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path

import torch
import trackio
from transformers import AutoTokenizer

from nanojev.format import TYPE_IDS, QuestionTokenizer, collate
from nanojev.heads import fit_temperature, from_backbone, save_decision_model
from nanojev.losses import soft_cross_entropy
from nanojev.metrics import summarise
from nanojev.predict import predict_logits, predict_probs
from nanojev.scoring import typed_row, verify_ece
from nanojev.typed_decisions import load_typed_decisions
from nanojev.utils import autocast, device, set_seed

ETTIN = "jhu-clsp/ettin-encoder-17m@987607455c61e7a5bbc85f7758e0512ea6d0ae4c"
TYPED = "46f05ba64c502a7b9a12ce44be2c9053ab52d62f"
MAX_LEN = 1024


def split(questions, seed=0):
    """240/30/30 cases per workflow: 960 train, 120 validation, 120 calibration."""
    by_workflow = {}
    for q in questions:
        by_workflow.setdefault(q.family, set()).add(q.case)
    parts = {"train": set(), "val": set(), "calib": set()}
    for workflow in sorted(by_workflow):
        cases = sorted(by_workflow[workflow])
        random.Random(seed).shuffle(cases)
        n = len(cases) // 10
        parts["val"] |= set(cases[:n])
        parts["calib"] |= set(cases[n : 2 * n])
        parts["train"] |= set(cases[2 * n :])
    assert not (parts["train"] & parts["val"] or parts["train"] & parts["calib"] or parts["val"] & parts["calib"])
    assert len({q.id for q in questions}) == len(questions)
    per_case = {}
    for q in questions:
        per_case[q.case] = per_case.get(q.case, 0) + 1
        assert abs(sum(q.target) - 1) < 1e-5 and min(q.target) >= 0
    assert set(per_case.values()) == {5}
    return {name: [q for q in questions if q.case in cases] for name, cases in parts.items()}


def score(probs, questions):
    rows = [typed_row(q, p) for q, p in zip(questions, probs, strict=True)]
    result = summarise(rows)
    verify_ece(rows, result)
    for qtype in TYPE_IDS:
        result[qtype] = summarise([r for r, q in zip(rows, questions) if q.qtype == qtype])["accuracy"]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--backbone", required=True, help="a pretrain checkpoint path, or 'ettin'")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--micro", type=int, default=8, help="questions per forward pass; gradients accumulate to --batch")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--policy", action="store_true", help="add policytrain.py pairs, and pick the epoch on both tasks")
    p.add_argument("--policy-only", action="store_true", help="diagnostic: fit policy pairs alone and pick the epoch on them")
    p.add_argument("--policy-groups", type=int, default=50, help="policy groups per workflow and rule kind")
    p.add_argument("--repeat", type=int, default=1, help="copies of the Typed Decisions questions per epoch; 2 matches --policy's step count")
    p.add_argument("--max-steps", type=int, default=None, help="stop early, for timing")
    args = p.parse_args()

    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    dev = device()
    set_seed(args.seed)
    repo, revision = ETTIN.split("@")
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    qtok = QuestionTokenizer(tokenizer, MAX_LEN, strict=True)
    data = split(load_typed_decisions("train", TYPED))
    fit_set, policy_dev = list(data["train"]) * args.repeat, []
    if args.policy or args.policy_only:
        import policytrain
        trained = {}
        for q in data["train"]:
            trained.setdefault((q.family, q.id.split("/")[1]), q)
        policy_dev = policytrain.build(trained, "dev")
        policy_items = policytrain.build(trained, "train", args.policy_groups)
        assert len(policy_items) == 96 * args.policy_groups and len({i["q"].id for i in policy_items}) == len(policy_items)
        seen = {i["q"].state for i in policy_dev}
        clash = {i["group"] for i in policy_items if i["q"].state in seen}
        policy_fit = [i["q"] for i in policy_items if i["group"] not in clash]
        print(f"dropped {len(clash)} training groups that share a case with policy dev")
        assert all(len(q.target) == len(q.options) and sum(q.target) == 1 for q in policy_fit)
        fit_set = policy_fit if args.policy_only else fit_set + policy_fit
    print({k: len(v) for k, v in data.items()}, "questions;", len(fit_set), "to fit;", len(policy_dev), "policy dev")

    model = from_backbone(f"ettin:{ETTIN}" if args.backbone == "ettin" else args.backbone).to(dev)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    per_epoch = math.ceil(len(fit_set) / args.batch)
    total = per_epoch * args.epochs
    warmup = max(1, int(0.05 * total))

    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / "config.json").write_text(json.dumps({**vars(args), "device": dev, "git_sha": sha, "max_len": MAX_LEN,
                                                 "typed_revision": TYPED, "steps_per_epoch": per_epoch}, indent=2))
    (out / "git.diff").write_text(subprocess.run(["git", "diff", "HEAD"], capture_output=True, text=True).stdout)
    trackio.init(project="nanojev", name=args.name, config=vars(args))

    rng = random.Random(args.seed)
    step, best, bad, start = 0, float("inf"), 0, time.time()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(fit_set)
        rng.shuffle(order)
        fit = []
        for i in range(0, len(order), args.batch):
            lr = args.lr * min((step + 1) / warmup, max(0.0, (total - step) / (total - warmup)))
            for group in optimizer.param_groups:
                group["lr"] = lr
            group_questions = order[i : i + args.batch]
            optimizer.zero_grad(set_to_none=True)
            loss = 0.0
            for j in range(0, len(group_questions), args.micro):
                part = group_questions[j : j + args.micro]
                batch = {k: v.to(dev) for k, v in collate(part, qtok).items()}
                with autocast(dev):
                    logits = model(batch["input_ids"], batch["attention_mask"], batch["opt_pos"], batch["opt_mask"])
                part_loss = soft_cross_entropy(logits, batch["target"]).sum() / len(group_questions)
                part_loss.backward()
                loss += part_loss.detach()
            if dev == "mps":
                torch.mps.empty_cache()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            fit.append(loss.item())
            if step % 20 == 0:
                print(f"epoch {epoch} step {step}/{total} loss {loss.item():.3f} {time.time() - start:.0f} s", flush=True)
                trackio.log({"loss": loss.item(), "lr": lr}, step=step)
            if args.max_steps and step >= args.max_steps:
                break
        train_score = score(predict_probs(model, qtok, data["train"][:600], 8, dev), data["train"][:600])
        val_score = score(predict_probs(model, qtok, data["val"], 8, dev), data["val"])
        row = {"epoch": epoch, "train_loss": sum(fit) / len(fit), "train_accuracy": train_score["accuracy"],
               "val_accuracy": val_score["accuracy"], "val_kl": val_score["kl_from_gold"]}
        select = val_score["kl_from_gold"]
        if policy_dev:
            dev_score = policytrain.policy_scores(predict_probs(model, qtok, [i["q"] for i in policy_dev], 8, dev), policy_dev)
            row |= {f"policy_dev_{k}": v for k, v in dev_score.items()}
            select = dev_score["ce"] + (0 if args.policy_only else select)
        row["select"] = select
        history.append(row)
        trackio.log(row, step=step)
        print(row, flush=True)
        if select < best:
            best, bad = select, 0
            save_decision_model(model, out / "best.pt", epoch=epoch)
        else:
            bad += 1
        if bad >= args.patience or (args.max_steps and step >= args.max_steps):
            break

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev, weights_only=True)["model"])
    raw_probs = predict_probs(model, qtok, data["val"], 8, dev)
    raw = score(raw_probs, data["val"])
    calib_logits = predict_logits(model, qtok, data["calib"], 8, dev)
    for qtype, type_id in TYPE_IDS.items():
        index = [i for i, q in enumerate(data["calib"]) if q.qtype == qtype]
        k = max(len(data["calib"][i].options) for i in index)
        logits = torch.full((len(index), k), -1e4)
        target = torch.zeros(len(index), k)
        mask = torch.zeros(len(index), k, dtype=torch.bool)
        for r, i in enumerate(index):
            n = len(data["calib"][i].options)
            logits[r, :n], target[r, :n], mask[r, :n] = calib_logits[i], torch.tensor(data["calib"][i].target), True
        model.temperature[type_id] = fit_temperature(logits, target, mask)
    save_decision_model(model, out / "final.pt")

    probs = predict_probs(model, qtok, data["val"], 8, dev)
    final = score(probs, data["val"])
    report = {"backbone": args.backbone, "lr": args.lr, "seed": args.seed, "history": history, "steps": step,
              "best_epoch": min(history, key=lambda r: r["select"])["epoch"],
              "temperatures": model.temperature.tolist(), "val_raw": raw, "val": final,
              "minutes": (time.time() - start) / 60}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    predictions = [{"id": q.id, "case": q.case, "workflow": q.family, "type": q.qtype, "raw": r, "calibrated": c}
                   for q, r, c in zip(data["val"], raw_probs, probs, strict=True)]
    (out / "predictions.json").write_text(json.dumps(predictions))
    trackio.log({"final_val_accuracy": final["accuracy"], "final_val_kl": final["kl_from_gold"]}, step=step)
    trackio.finish()
    print(json.dumps(final, indent=2))
    with open("results.tsv", "a") as f:
        f.write(f"{args.name}\tfinetune\t{step}\t\tval_acc={final['accuracy']:.4f} kl={final['kl_from_gold']:.4f} "
                f"brier={final['brier']:.4f}\t{dev}\t{'diagnostic' if args.max_steps else 'kept'}\n")
