import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import trackio

from masking import mask_batch
from nanojev.model import EncoderConfig, EncoderForMLM, num_params
from nanojev.utils import autocast, device, set_seed
from windows import CONTEXT, make_windows

ENCODER = EncoderConfig(hidden_size=256, intermediate_size=384, num_hidden_layers=7, num_attention_heads=4)

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--data", default="data")
p.add_argument("--tokens", type=float, default=10e6)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--micro", type=int, default=8, help="windows per forward pass; gradients accumulate to --batch")
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--snapshots", default="", help="token counts to keep a checkpoint at, e.g. 100e6,300e6")
p.add_argument("--eval-every", type=int, default=100)
p.add_argument("--save-every", type=int, default=200)
p.add_argument("--max-steps", type=int, default=None, help="stop early, for timing and kill tests")
p.add_argument("--overfit", action="store_true", help="train on one batch only")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

out = Path("runs") / args.name
out.mkdir(parents=True, exist_ok=True)
dev = device()
set_seed(args.seed)

train = make_windows(f"{args.data}/train.bin")
val = make_windows(f"{args.data}/val.bin")[:64]
per_step = args.batch * CONTEXT
total_steps = (args.max_steps or 300) if args.overfit else int(args.tokens // per_step)
snapshots = {int(float(t) // per_step) for t in args.snapshots.split(",") if t}


def lr_at(step):
    warmup, decay_start = max(1, int(0.02 * total_steps)), int(0.8 * total_steps)
    if step < warmup:
        return args.lr * (step + 1) / warmup
    if step < decay_start:
        return args.lr
    progress = (step - decay_start) / max(1, total_steps - decay_start)
    return args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress)))


def batch_at(step):
    per_epoch = len(train) // args.batch
    epoch, index = divmod(step, per_epoch)
    order = np.random.default_rng(args.seed + epoch).permutation(len(train))
    return train[np.sort(order[index * args.batch : (index + 1) * args.batch])]


def masked(windows, seed):
    inputs, labels = mask_batch(windows, torch.Generator().manual_seed(seed))
    return inputs.to(dev), labels.to(dev)


val_batches = [masked(val[i : i + 16], 10_000 + i) for i in range(0, len(val), 16)]


@torch.no_grad()
def val_loss():
    model.eval()
    with autocast(dev):
        loss = sum(model(x, labels=y).item() for x, y in val_batches) / len(val_batches)
    model.train()
    return loss


def save(path, with_optimizer):
    state = {"model": model.state_dict(), "encoder_config": ENCODER.to_dict(), "step": step, "tokens": step * per_step}
    if with_optimizer:
        state["optimizer"] = optimizer.state_dict()
    torch.save(state, f"{path}.tmp")
    Path(f"{path}.tmp").replace(path)


model = EncoderForMLM(ENCODER).to(dev)
decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
optimizer = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.98)
)

step = 0
if (out / "last.pt").exists():
    state = torch.load(out / "last.pt", map_location=dev, weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    step = state["step"]
    print(f"resumed at step {step}")
else:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    diff = subprocess.run(["git", "diff", "HEAD"], capture_output=True, text=True).stdout
    config = {**vars(args), "total_steps": total_steps, "context": CONTEXT, "device": dev, "git_sha": sha,
              "parameters": num_params(model), "encoder": ENCODER.to_dict(), "train_windows": len(train)}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "git.diff").write_text(diff)
    save(out / "step_0.pt", with_optimizer=False)
    print(f"{num_params(model):,} parameters, {total_steps} steps of {per_step:,} tokens on {dev}")

trackio.init(project="nanojev", name=args.name, config=vars(args), resume="allow")
start, seen = time.time(), 0
fixed = masked(batch_at(0), 0) if args.overfit else None
while step < total_steps and (args.overfit or args.max_steps is None or step < args.max_steps):
    for group in optimizer.param_groups:
        group["lr"] = lr_at(step)
    x, y = fixed if args.overfit else masked(batch_at(step), step)
    optimizer.zero_grad(set_to_none=True)
    parts = range(0, len(x), args.micro)
    total_loss = 0.0
    for i in parts:
        with autocast(dev):
            part = model(x[i : i + args.micro], labels=y[i : i + args.micro]) / len(parts)
        part.backward()
        total_loss += part.detach()
    loss = total_loss
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    step += 1
    seen += per_step

    if step % 10 == 0 or step == 1:
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise SystemExit(f"loss is {loss_value} at step {step}")
        speed = seen / (time.time() - start)
        row = {"loss": loss_value, "lr": lr_at(step - 1), "grad_norm": norm.item(), "tokens_per_s": speed}
        if step % args.eval_every == 0 and not args.overfit:
            row["val_loss"] = val_loss()
        trackio.log(row, step=step)
        print(f"step {step}/{total_steps} loss {loss_value:.3f}" + (f" val {row['val_loss']:.3f}" if "val_loss" in row else "")
              + f" {speed:,.0f} tok/s", flush=True)
    if step in snapshots:
        save(out / f"step_{step}.pt", with_optimizer=False)
    if step % args.save_every == 0 and not args.overfit:
        save(out / "last.pt", with_optimizer=True)

final_val = val_loss()
save(out / "final.pt", with_optimizer=False)
if not args.overfit:
    save(out / "last.pt", with_optimizer=True)
trackio.log({"val_loss": final_val}, step=step)
trackio.finish()
print(f"done: step {step}, val loss {final_val:.3f}, {time.time() - start:.0f} s")
with open("results.tsv", "a") as f:
    if f.tell() == 0:
        f.write("run\tstage\tsteps\ttokens\tval_loss\tdevice\tstatus\n")
    f.write(f"{args.name}\tpretrain\t{step}\t{step * per_step}\t{final_val:.4f}\t{dev}\t{'overfit' if args.overfit else 'kept'}\n")
