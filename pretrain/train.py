"""MLM pretraining from random initialisation. Resumes from latest.pt if it exists.

Run: python -m pretrain.train --config legacy/configs/poc.yaml
Throughput test only: python -m pretrain.train --config legacy/configs/poc.yaml --throughput_steps 200
"""

import argparse
import json
import math
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from nanojev.config import artifact_dir, load_config, results_dir
from nanojev.model import EncoderConfig, EncoderForMLM, num_params
from nanojev.utils import RunLog, autocast, device, set_seed, write_json
from pretrain.dataset import ShardWindows, token_ids, train_shards


def lr_at(tokens, total, p):
    """Warmup, stable, then decay, all measured in tokens seen."""
    warmup_end = p["warmup_frac"] * total
    decay_start = (1.0 - p["decay_frac"]) * total
    if tokens < warmup_end:
        return p["lr"] * tokens / warmup_end
    if tokens < decay_start:
        return p["lr"]
    progress = (tokens - decay_start) / (total - decay_start)
    return p["lr"] * (
        p["final_lr_frac"] + (1 - p["final_lr_frac"]) * 0.5 * (1 + math.cos(math.pi * progress))
    )


def param_groups(model, weight_decay):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (no_decay if param.ndim < 2 or "norm" in name else decay).append(param)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def build_loader(shard_paths, stage, p, ids, seed, workers, start_step):
    dataset = ShardWindows(
        shard_paths, stage["context"], stage["batch_size"], p["mask_prob"], ids, seed, start_step=start_step
    )
    return DataLoader(
        dataset,
        batch_size=None,
        generator=torch.Generator().manual_seed(seed),
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )


@torch.no_grad()
def validation_loss(model, val_path, stage, p, ids, seed, dev, batches):
    model.eval()
    dataset = ShardWindows([val_path], stage["context"], stage["batch_size"], p["mask_prob"], ids, seed)
    loader = iter(DataLoader(dataset, batch_size=None, num_workers=0))
    losses = []
    for _ in range(batches):
        inputs, labels = next(loader)
        with autocast(dev):
            losses.append(float(model(inputs.to(dev), labels=labels.to(dev))))
    model.train()
    return sum(losses) / len(losses)


def trim_log(path, step):
    """A rerun replays from the last checkpoint, so rows after it and a half-written last line are dropped."""
    if not path.exists():
        return
    kept = []
    for line in path.read_text().splitlines(keepends=True):
        try:
            if not line.endswith("\n") or json.loads(line)["step"] > step:
                break
        except ValueError:
            break
        kept.append(line)
    path.write_text("".join(kept))


def save_checkpoint(path, model, optimizer, tokens_seen, step, cfg):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "encoder_config": model.cfg.to_dict(),
            "optimizer": None if optimizer is None else optimizer.state_dict(),
            "tokens_seen": tokens_seen,
            "step": step,
            "config": cfg,
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
        tmp,
    )
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--throughput_steps", type=int, default=0)
    args = parser.parse_args()
    if args.throughput_steps < 0:
        parser.error("throughput_steps cannot be negative")
    cfg = load_config(args.config)
    p = cfg["pretrain"]
    set_seed(cfg["seed"])
    dev = device()

    ckpt_dir = artifact_dir(cfg, "throughput" if args.throughput_steps else "pretrain")
    shard_dir = artifact_dir(cfg, "shards")
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    ids = token_ids(tokenizer)
    shards = train_shards(shard_dir)
    val_path = shard_dir / "val.bin"

    model = EncoderForMLM(EncoderConfig(**cfg["encoder"])).to(dev)
    parameters = num_params(model)
    print(f"encoder parameters: {parameters:,}")
    optimizer = torch.optim.AdamW(param_groups(model, p["weight_decay"]), lr=p["lr"], fused=dev == "cuda")

    tokens_seen, step = 0, 0
    latest = ckpt_dir / "latest.pt"
    if latest.exists() and not args.throughput_steps:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state.get("config") != cfg:
            raise ValueError("changed legacy training configuration")
        torch.set_rng_state(state["cpu"])
        if state["cuda"]:
            torch.cuda.set_rng_state_all(state["cuda"])
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        tokens_seen, step = state["tokens_seen"], state["step"]
        print(f"resumed at {tokens_seen:,} tokens, step {step}")

    total = sum(stage["tokens"] for stage in p["stages"])
    # The throughput test gets its own log, so it cannot add a duplicate early segment to the real curve.
    log_name = "throughput" if args.throughput_steps else "pretrain"
    log_path = results_dir(cfg) / f"{log_name}_metrics.jsonl"
    trim_log(log_path, step)
    log = RunLog(log_path, f"{cfg['run_name']}-{log_name}", cfg)
    last_save = time.time()
    next_eval = (tokens_seen // p["eval_every_tokens"] + 1) * p["eval_every_tokens"]
    next_snapshot = (tokens_seen // p["snapshot_every_tokens"] + 1) * p["snapshot_every_tokens"]
    bar = tqdm(
        total=total, initial=tokens_seen, unit="tok", unit_scale=True, desc="pretrain", dynamic_ncols=True
    )

    stage_end = 0
    for stage_index, stage in enumerate(p["stages"]):
        stage_end += stage["tokens"]
        if tokens_seen >= stage_end:
            continue
        print(f"stage {stage_index + 1} of {len(p['stages'])}: context {stage['context']}")
        # The step goes into the seed so that a resumed run does not replay the same windows.
        loader = build_loader(shards, stage, p, ids, cfg["seed"], p["num_workers"], step)
        window_start, window_tokens = time.time(), 0
        for inputs, labels in loader:
            if tokens_seen >= stage_end:
                break
            learning_rate = lr_at(tokens_seen, total, p)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            with autocast(dev):
                loss = model(inputs.to(dev, non_blocking=True), labels=labels.to(dev, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                raise ValueError("non-finite masked loss")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), p["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()

            batch_tokens = inputs.numel()
            tokens_seen += batch_tokens
            window_tokens += batch_tokens
            step += 1
            bar.update(batch_tokens)

            if step % p["log_every_steps"] == 0:
                rate = window_tokens / (time.time() - window_start)
                # MFU uses 6 x params flops per token, against the peak_flops figure in the config.
                mfu = 6 * parameters * rate / p["peak_flops"]
                bar.set_postfix(loss=f"{float(loss):.3f}", lr=f"{learning_rate:.1e}", mfu=f"{mfu:.2f}")
                log.log(
                    step,
                    tokens_seen=tokens_seen,
                    train_loss=float(loss),
                    lr=learning_rate,
                    grad_norm=float(grad_norm),
                    tokens_per_s=rate,
                    mfu=mfu,
                )
                window_start, window_tokens = time.time(), 0

            if args.throughput_steps and step >= args.throughput_steps:
                rate = tokens_seen / max(time.time() - log.start, 1e-6)
                write_json(
                    results_dir(cfg) / "throughput.json",
                    {
                        "steps": step,
                        "tokens_per_s": rate,
                        "mfu": 6 * parameters * rate / p["peak_flops"],
                        "peak_flops_assumed": p["peak_flops"],
                        "hours_for_budget": total / rate / 3600,
                        "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
                    },
                )
                print(f"throughput: {rate:,.0f} tokens/s, {total / rate / 3600:.1f} hours for the budget")
                bar.close()
                return

            if args.throughput_steps:
                continue
            if tokens_seen >= next_eval:
                val = validation_loss(model, val_path, stage, p, ids, cfg["seed"], dev, p["val_batches"])
                log.log(step, tokens_seen=tokens_seen, val_loss=val)
                next_eval += p["eval_every_tokens"]

            if tokens_seen >= next_snapshot:
                save_checkpoint(ckpt_dir / f"tokens_{next_snapshot}.pt", model, None, tokens_seen, step, cfg)
                next_snapshot += p["snapshot_every_tokens"]

            if tokens_seen >= stage_end or time.time() - last_save >= min(10, p["checkpoint_minutes"]) * 60:
                save_checkpoint(latest, model, optimizer, tokens_seen, step, cfg)
                last_save = time.time()
        del loader

    bar.close()
    if args.throughput_steps:
        raise ValueError("throughput request exceeds the configured training schedule")
    save_checkpoint(latest, model, optimizer, tokens_seen, step, cfg)
    save_checkpoint(ckpt_dir / "final.pt", model, None, tokens_seen, step, cfg)
    val = validation_loss(model, val_path, p["stages"][-1], p, ids, cfg["seed"], dev, p["val_batches"])
    write_json(
        results_dir(cfg) / "pretrain_final.json",
        {"tokens_seen": tokens_seen, "steps": step, "parameters": parameters, "val_loss": val},
    )
    print(f"finished at {tokens_seen:,} tokens, val loss {val:.4f}")


if __name__ == "__main__":
    main()
