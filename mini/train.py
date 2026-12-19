"""Matched training loops. All schedules and data cursors use completed optimiser steps."""

import json
import random
import time

import numpy as np
import torch
from tqdm import trange

from decision.train import evaluate, fit_temperatures, lr_at, to_device, training_step
from mini.data import inputs, training_rules
from mini.protocol import EPOCH, FORK, LABELS, RULE_TRAIN, RUN, checksum, digest, require
from mini.supervisor import publish
from nanojev.format import TYPE_IDS, TrainCollator
from nanojev.heads import from_backbone, load_decision_model
from nanojev.losses import hard_cross_entropy
from nanojev.model import EncoderConfig, EncoderForMLM, num_params
from nanojev.utils import autocast, set_seed, write_json
from pretrain.dataset import ShardWindows, token_ids
from pretrain.train import lr_at as mlm_lr
from pretrain.train import param_groups


def rng_snapshot():
    # numpy's ndarray is not supported by weights_only. Preserve its uint32 bits as a list.
    alg, keys, pos, gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (alg, keys.tolist(), pos, gauss, cached),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def save(path, model, opt, step, identity, history):
    cfg = model.cfg if hasattr(model, "cfg") else model.encoder.cfg
    record = {
        "model": model.state_dict(),
        "encoder_config": cfg.to_dict(),
        "optimizer": opt.state_dict(),
        "step": step,
        "identity": identity,
        "history": history,
        **rng_snapshot(),
        "scheduler": {"completed": step, "last_lr": opt.param_groups[0]["lr"]},
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(record, tmp)
    if path.name == "latest.pt":
        from mini.budget import pending

        pending(path, tmp, step)
    tmp.replace(path)


def restore(path, model, opt, identity):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    require(
        ckpt["identity"] == identity and ckpt["scheduler"]["completed"] == ckpt["step"], "wrong checkpoint"
    )
    model.load_state_dict(ckpt["model"], strict=True)
    opt.load_state_dict(ckpt["optimizer"])
    random.setstate(ckpt["python"])
    alg, keys, *state = ckpt["numpy"]
    np.random.set_state((alg, np.asarray(keys, dtype=np.uint32), *state))
    torch.set_rng_state(ckpt["cpu"])
    if ckpt["cuda"]:
        torch.cuda.set_rng_state_all(ckpt["cuda"])
    return ckpt["step"], ckpt["history"]


def update(model, opt, lr, clip):
    for g in opt.param_groups:
        g["lr"] = lr
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    opt.step()
    return norm.item()


def window(path, p, ids, seed, step):
    # The absolute step identifies both window positions and the complete masking stream.
    stream = ShardWindows([path], p["context"], p["batch_size"], p["mask_prob"], ids, seed * 100000 + step)
    return next(iter(stream))


def masked_batch(model, x, y, microbatch, train):
    count = (y != -100).sum().item()
    require(count > 0, "no masked tokens")
    total = 0.0
    for a, b in zip(x.split(microbatch), y.split(microbatch), strict=True):
        n = (b != -100).sum().item()
        if n:
            with autocast("cuda"):
                loss = model(a.cuda(), labels=b.cuda()) * (n / count)
            require(torch.isfinite(loss).item(), "non-finite masked loss")
            if train:
                loss.backward()
            total += loss.item()
    return total, count


@torch.no_grad()
def validate_mlm(model, data, p, ids):
    model.eval()
    total = targets = 0
    for i in range(25):
        x, y = window(data / "val.bin", p, ids, 991, i)
        loss, count = masked_batch(model, x, y, p["microbatch"], False)
        total += loss * count
        targets += count
    model.train()
    return total / targets


def pretrain(path, cfg, qtok, seed, stop, check):
    data = path.parent / "prepare"
    p = cfg["pretrain"]
    ids = token_ids(qtok.tokenizer)
    identity = {
        "cfg": digest(cfg),
        "seed": seed,
        "data": checksum(data / "complete.json"),
        "schedule": "mlm-3052",
    }
    set_seed(seed)
    model = EncoderForMLM(EncoderConfig(**cfg["encoder"])).cuda()
    require(num_params(model) == 16913600, "wrong architecture")
    opt = torch.optim.AdamW(param_groups(model, p["weight_decay"]), lr=p["lr"])
    latest = path / "latest.pt"
    source = (
        latest
        if latest.exists()
        else path.parent / "feasibility" / "latest.pt"
        if path.name == "core"
        else None
    )
    if source:
        start, history = restore(source, model, opt, identity)
    else:
        start = 0
        history = [{"step": 0, "positions": 0, "validation": validate_mlm(model, data, p, ids)}]
    require(start <= stop and (path.name != "core" or start >= 200), "wrong MLM cursor")
    if not start or path.name == "core" and not (path / "initial.pt").exists():
        if start:
            # Reconstruct the immutable initial checkpoint by copying the feasibility artefact.
            from shutil import copyfile

            copyfile(path.parent / "feasibility" / "initial.pt", path / "initial.pt.tmp")
            (path / "initial.pt.tmp").replace(path / "initial.pt")
        else:
            save(path / "initial.pt", model, opt, 0, identity, history)
    torch.cuda.reset_peak_memory_stats()
    last = time.monotonic()
    for step in trange(start + 1, stop + 1, desc=f"MLM {seed}"):
        check()
        tic = time.monotonic()
        opt.zero_grad(set_to_none=True)
        x, y = window(data / "train.bin", p, ids, seed, step)
        loss, targets = masked_batch(model, x, y, p["microbatch"], True)
        lr = mlm_lr(step, 3052, p)
        norm = update(model, opt, lr, p["grad_clip"])
        torch.cuda.synchronize()
        seconds = time.monotonic() - tic
        item = {
            "step": step,
            "positions": step * 8192,
            "targets": targets,
            "loss": loss,
            "norm": norm,
            "lr": lr,
            "seconds": seconds,
            "positions_s": 8192 / seconds,
            "peak_bytes": torch.cuda.max_memory_allocated(),
        }
        history.append(item)
        if step % 500 == 0 or step in LABELS or step == stop or time.monotonic() - last >= 600:
            item["validation"] = validate_mlm(model, data, p, ids)
        if step == 199 and stop == 200:
            save(path / "replay-start.pt", model, opt, step, identity, history)
        if step in LABELS:
            save(path / (LABELS[step] + ".pt"), model, opt, step, identity, history)
        if "validation" in item:
            save(latest, model, opt, step, identity, history)
            write_json(path / "mlm.json", history)
            check.checkpoint(latest, step, history)
            last = time.monotonic()
    write_json(path / "mlm.json", history)
    for label_step, label in LABELS.items():
        if label_step <= stop:
            file = path / (label + ".pt")
            saved = torch.load(file, map_location="cpu", weights_only=True)
            require(
                saved["identity"] == identity
                and saved["step"] == label_step
                and saved["history"] == history[: label_step + 1]
                and saved["history"][-1]["positions"] == label_step * 8192,
                f"wrong snapshot {label}",
            )
            if label_step == 0 and path.name == "core":
                require(
                    checksum(file) == checksum(path.parent / "feasibility" / "initial.pt"),
                    "initial weights changed",
                )
            del saved
    if stop == 200:
        # Discard one repeated diagnostic update. Preserve the uninterrupted latest.pt as the sole parent.
        check()
        replay_step, _ = restore(path / "replay-start.pt", model, opt, identity)
        require(replay_step == 199, "incorrect replay cursor")
        opt.zero_grad(set_to_none=True)
        x, y = window(data / "train.bin", p, ids, seed, replay_step + 1)
        loss, count = masked_batch(model, x, y, p["microbatch"], True)
        update(model, opt, mlm_lr(replay_step + 1, 3052, p), p["grad_clip"])
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        require(
            loss == history[-1]["loss"]
            and count == history[-1]["targets"]
            and all(torch.equal(v.cpu(), saved["model"][k]) for k, v in model.state_dict().items()),
            "GPU replay diverged. Stop and investigate before core training",
        )
        # Identical weights alone can hide divergence in the Adam moments or the next draw.
        actual = opt.state_dict()
        expected = saved["optimizer"]
        require(actual["param_groups"] == expected["param_groups"], "optimizer groups changed")
        torch.testing.assert_close(actual["state"], expected["state"], rtol=0, atol=0, check_device=False)
        snapshot = rng_snapshot()
        require(
            snapshot["python"] == saved["python"]
            and snapshot["numpy"] == saved["numpy"]
            and torch.equal(snapshot["cpu"], saved["cpu"])
            and all(torch.equal(a, b) for a, b in zip(snapshot["cuda"], saved["cuda"], strict=True)),
            "random streams diverged on replay",
        )
        write_json(
            path / "replay.json",
            {
                "step": 200,
                "discarded_positions": 8192,
                "loss": loss,
                "exact_weights": True,
                "exact_optimizer": True,
                "exact_rng": True,
            },
        )
    warmup = int(3052 * p["warmup_frac"]) + 1
    return {
        "warmup_positions_s": warmup * 8192 / sum(r["seconds"] for r in history[1 : warmup + 1]),
        "positions_s": (200 - warmup) * 8192 / sum(r["seconds"] for r in history[warmup + 1 : 201]),
        "masked_targets": sum(r.get("targets", 0) for r in history),
    }


def batches(items, seed, batch_size, epochs):
    for epoch in range(epochs):
        order = list(items)
        random.Random(f"{seed}/{epoch}").shuffle(order)
        for i in range(0, len(order), batch_size):
            yield order[i : i + batch_size]


def decision(path, cfg, qtok, label, seed, check, pilot=False):
    data = path.parent / "prepare"
    d = cfg["decision"]
    fork = label in ("direct", "reinforce")
    paired = label in ("kl", "paired")
    base = path.parent / "core" if fork or paired else path
    model_ref = cfg["model"]
    spec = (
        f"ettin:{model_ref['repo']}@{model_ref['revision']}"
        if label == "ettin"
        else str(base / ("25M.pt" if paired or fork else label + ".pt"))
    )
    parent = base / f"25M-{seed}" / f"{FORK}.pt" if fork else None
    identity = {
        "seed": seed,
        "label": label,
        "config": digest(cfg),
        "data": checksum(data / "complete.json"),
        "backbone": spec if label == "ettin" else checksum(spec),
        "parent": checksum(parent) if fork else None,
        "pilot": pilot,
    }
    out = path / f"{label}-{seed}"
    out.mkdir(exist_ok=True)
    done = out / "trained.json"
    if label == "ettin" and path.name == "core" and not done.exists():
        reuse(out, identity)
    if done.exists():
        # A completed arm is immutable while other arms are still in progress.
        verify_arm(out, identity)
        return json.loads(done.read_text())["timing"]
    set_seed(seed)
    model = from_backbone(spec)
    require(
        model.encoder.cfg.to_dict() == EncoderConfig(**cfg["encoder"]).to_dict(),
        "control configuration mismatch",
    )
    set_seed(seed)
    torch.nn.init.trunc_normal_(model.option_head.weight, std=model.encoder.cfg.initializer_range)
    torch.nn.init.zeros_(model.option_head.bias)
    model.temperature.fill_(1.0)
    model.cuda()
    opt = torch.optim.AdamW(param_groups(model, d["weight_decay"]), lr=d["lr"])
    latest = out / "latest.pt"
    start, history = 0, []
    if latest.exists():
        start, history = restore(latest, model, opt, identity)
    elif fork:
        original = dict(identity, label="25M", parent=None)
        start, history = restore(parent, model, opt, original)
        require(start == FORK, "missing fork state")
    require(torch.all(model.temperature == 1).item(), "inherited calibration")
    rules = training_rules(data)
    items = inputs(data, "fit") + rules
    val = inputs(data, "val")
    stop = 20 if pilot else RUN
    require(
        len(items) == 4800 + RULE_TRAIN and len(rules) == RULE_TRAIN and len(val) == 600 and start <= stop,
        "bad training partition or cursor",
    )
    stream = list(batches(items, seed, d["batch_size"], d["epochs"]))
    require(len(stream) == RUN, "wrong schedule")
    last = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    def profile_peak():
        # AdamW moments must already be resident. The probe consumes no update.
        require(bool(opt.state), "missing AdamW moments")
        opt.zero_grad(set_to_none=True)
        shape = (d["batch_size"], d["max_len"])
        ids = torch.full(shape, qtok.cls_id, device="cuda", dtype=torch.long)
        pos = torch.tensor([shape[1] - 4, shape[1] - 2], device="cuda").expand(shape[0], 2)
        ids.scatter_(1, pos, qtok.opt_id)
        ids[:, -1] = qtok.sep_id
        with autocast("cuda"):
            scores = model(ids, torch.ones_like(ids), pos, torch.ones_like(pos, dtype=torch.bool))
        hard_cross_entropy(scores, torch.zeros(shape[0], device="cuda", dtype=torch.long)).mean().backward()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

    for index in trange(start, stop, desc=out.name):
        check()
        tic = time.monotonic()
        model.train()
        collator = TrainCollator(qtok, paired, seed * 1000 + index, rename=False)
        batch = to_device(collator(stream[index]), "cuda")
        opt.zero_grad(set_to_none=True)
        lr = lr_at(index, RUN, d["lr"], d["warmup_frac"])
        flags = {"no_consistency": label != "kl", "no_rlcd": not fork, "direct": label == "direct"}
        if fork and (index == FORK or (index + 1) % 100 == 0):
            flags["variance_seed"] = seed * 10000 + index
        with autocast("cuda"):
            loss, parts = training_step(
                model, batch, d["losses"], d["auxiliary_weight"] if fork else 0.0, flags
            )
        require(torch.isfinite(loss).item(), "non-finite decision loss")
        loss.backward()
        norm = update(model, opt, lr, d["grad_clip"])
        torch.cuda.synchronize()
        step = index + 1
        update_seconds = time.monotonic() - tic
        if pilot and step == 1:
            profile_peak()
        row = dict(
            step=step,
            loss=loss.item(),
            lr=lr,
            norm=norm,
            seconds=update_seconds,
            sequences=len(stream[index]) + len(batch.get("view_index", [])),
            peak_bytes=torch.cuda.max_memory_allocated(),
            **parts,
        )
        history.append(row)
        if step % EPOCH == 0 or step == stop:
            tic = time.monotonic()
            row["val"] = evaluate(model, qtok, val, d["eval_batch_size"], "cuda")
            row["eval_seconds"] = time.monotonic() - tic
        if step == FORK and path.name == "core" and label == "25M":
            save(out / f"{FORK}.pt", model, opt, step, identity, history)
        if "val" in row or time.monotonic() - last >= 600:
            save(latest, model, opt, step, identity, history)
            write_json(out / "history.json", history)
            check.checkpoint(latest, step, history)
            last = time.monotonic()
    write_json(out / "history.json", history)
    if not pilot:
        fitted = fit_temperatures(model, qtok, inputs(data, "calibration"), d["eval_batch_size"], "cuda")
        require(
            set(fitted) == set(TYPE_IDS) and all(0 < t < float("inf") for t in fitted.values()),
            "calibration incomplete",
        )
        save(out / "final.pt", model, opt, stop, identity, history)
        loaded = load_decision_model(out / "final.pt")
        require(
            all(torch.equal(v.cpu(), loaded.state_dict()[k]) for k, v in model.state_dict().items()),
            "reload mismatch",
        )
    measured = history[FORK:] if fork else history
    timing = {
        "update_s": sum(r["seconds"] for r in measured) / len(measured),
        "validation_s": history[-1]["eval_seconds"],
        "parameters": num_params(model),
        "peak_bytes": max(r["peak_bytes"] for r in measured),
    }
    files = ["history.json", "latest.pt"] + ([] if pilot else ["final.pt"])
    if path.name == "core" and label == "25M":
        files.append(f"{FORK}.pt")
    write_json(
        done, {"identity": identity, "timing": timing, "hashes": {f: checksum(out / f) for f in files}}
    )
    return timing


def reuse(out, identity):
    """Copy the completed feasibility control into core after verifying every file."""
    earlier = out.parent.parent / "feasibility" / out.name
    if not (earlier / "trained.json").exists():
        return
    verify_arm(earlier, identity)
    require(not any(out.iterdir()), "partial control run beside a completed feasibility run")
    from shutil import copyfile

    # Training files only. Development scores stay in feasibility.
    for name in [*json.loads((earlier / "trained.json").read_text())["hashes"], "trained.json"]:
        copyfile(earlier / name, out / name)
    publish(out / "cursor.json", {"sha256": checksum(out / "latest.pt"), "step": RUN})


def verify_arm(out, identity):
    info = json.loads((out / "trained.json").read_text())
    required = {"latest.pt", "history.json"}
    if not identity["pilot"]:
        required.add("final.pt")
    if out.parent.name == "core" and identity["label"] == "25M":
        required.add(f"{FORK}.pt")
    require(
        info["identity"] == identity
        and set(info["hashes"]) == required
        and all(checksum(out / name) == h for name, h in info["hashes"].items()),
        "invalid completed arm",
    )


def gradient_check():
    """Repeated K=8 estimates on the same draws versus a high-sample pathwise reference."""
    from nanojev.losses import noisy_objective

    set_seed(1234)

    def estimate(n, k, direct, noise):
        logits = torch.tensor([[0.4, -0.2, 0.0]]).repeat(n, 1).requires_grad_()
        target = torch.tensor([[0.2, 0.8, 0.0]]).repeat(n, 1)
        loss, reward = noisy_objective(
            logits, target, target > 0, torch.zeros(n, dtype=torch.bool), 1.0, k, noise, direct
        )
        g = torch.autograd.grad(loss.sum(), logits)[0]
        require(torch.isfinite(g).all() and not g[:, 2].any(), "invalid padded gradient")
        return g, reward.mean().item()

    ref, _ = estimate(1, 65536, True, torch.randn(1, 65536, 3))
    noise = torch.randn(2048, 8, 3)
    report = {"reference": ref.tolist()}
    for direct in [True, False]:
        g, r = estimate(2048, 8, direct, noise)
        require((g.mean(0) * ref).sum() > 0 and (g.mean(0) - ref).abs().max() < 0.1, "incorrect gradient")
        report["direct" if direct else "reinforce"] = {
            "mean": g.mean(0).tolist(),
            "variance": g.var(0).tolist(),
            "reward": r,
        }
    return report
