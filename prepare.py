import argparse
import os
import time

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--tokens", type=float, default=10e6)
p.add_argument("--val-tokens", type=float, default=200e3)
p.add_argument("--wiki", type=float, default=0.0, help="share of tokens from English Wikipedia; the reported run used 0.1")
p.add_argument("--out", default="data")
args = p.parse_args()

tokenizer = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-17m", revision="987607455c61e7a5bbc85f7758e0512ea6d0ae4c")
SOURCES = {
    "fineweb": load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True,
                            revision="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9").iter(batch_size=200),
    "wiki": load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True,
                         revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa").iter(batch_size=200),
}


def collect(source, target, path):
    total, docs = 0, 0
    with open(path, "ab") as f:
        while total < target:
            texts = next(SOURCES[source])["text"]
            for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]:
                np.array(ids + [tokenizer.sep_token_id], dtype=np.uint16).tofile(f)
                total += len(ids) + 1
                docs += 1
                if total >= target:
                    break
    return total, docs


os.makedirs(args.out, exist_ok=True)
start = time.time()
for name, target in [("val", args.val_tokens), ("train", args.tokens)]:
    path = f"{args.out}/{name}.bin"
    if os.path.exists(path):
        os.remove(path)
    for source, share in [("fineweb", 1 - args.wiki), ("wiki", args.wiki)]:
        if share > 0:
            tokens, docs = collect(source, target * share, path)
            print(f"{name} {source}: {tokens:,} tokens from {docs:,} documents, {time.time() - start:.0f} s", flush=True)

back = np.memmap(f"{args.out}/train.bin", dtype=np.uint16, mode="r")
print(f"train.bin: {len(back):,} tokens. First 30: {tokenizer.decode(back[:30])}", flush=True)
os._exit(0)
