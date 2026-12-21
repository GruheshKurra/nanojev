"""Stream the pretraining mix, tokenize it and write uint16 shards.

Vocab is 50368, below 65536, so uint16 holds every id and 5B tokens take 10 GB of disk.
Documents are joined with [SEP]. A hash of each document decides whether it is validation, so a document
that comes round again when a source restarts always lands on the same side.

Run: python -m pretrain.tokenize_shards --config legacy/configs/poc.yaml
"""

import argparse
import math
import zlib
from array import array

from datasets import interleave_datasets, load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from nanojev.config import artifact_dir, load_config
from nanojev.utils import write_json

BATCH_DOCS = 1000
HASH_BUCKETS = 10_000


def load_mix(sources, seed, shuffle_buffer):
    streams, weights = [], []
    for s in sources:
        stream = load_dataset(s["name"], s.get("config"), split=s.get("split", "train"), streaming=True)
        stream = stream.select_columns([s["text"]])
        if s["text"] != "text":
            stream = stream.rename_column(s["text"], "text")
        streams.append(stream.shuffle(seed=seed, buffer_size=shuffle_buffer))
        weights.append(s["weight"])
    return interleave_datasets(streams, probabilities=weights, seed=seed, stopping_strategy="all_exhausted")


def validation_cutoff(val_tokens, train_tokens):
    """Hash buckets reserved for validation: twice the share needed, so val.bin fills before training does."""
    return min(HASH_BUCKETS, math.ceil(HASH_BUCKETS * 2 * val_tokens / train_tokens))


def is_validation(text, cutoff):
    return zlib.crc32(text.encode("utf-8")) % HASH_BUCKETS < cutoff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    p = cfg["pretrain"]
    out = artifact_dir(cfg, "shards")
    done = out / "done.json"
    if done.exists():
        print(f"shards already written: {out}")
        return

    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    sep = tokenizer.sep_token_id
    # Windows are drawn at random, so the shards need to hold at least the training budget once.
    target = sum(stage["tokens"] for stage in p["stages"])
    cutoff = validation_cutoff(p["val_tokens"], target)

    # array("H") is uint16, so 200M buffered tokens take 400 MB where a Python list would take several GB.
    train_buffer, val_buffer = array("H"), array("H")
    shard_index, written, docs = 0, 0, 0

    def flush_train():
        nonlocal train_buffer, shard_index
        if train_buffer:
            with open(out / f"train_{shard_index:05d}.bin", "wb") as f:
                train_buffer.tofile(f)
            shard_index += 1
            train_buffer = array("H")

    bar = tqdm(total=target, unit="tok", unit_scale=True, desc="tokenize")
    batch = []
    for row in load_mix(p["sources"], cfg["seed"], p["shuffle_buffer"]):
        batch.append(row["text"])
        if len(batch) < BATCH_DOCS:
            continue
        for text, ids in zip(batch, tokenizer(batch, add_special_tokens=False)["input_ids"]):
            if is_validation(text, cutoff):
                if len(val_buffer) < p["val_tokens"]:
                    val_buffer.extend(ids)
                    val_buffer.append(sep)
                continue
            train_buffer.extend(ids)
            train_buffer.append(sep)
            written += len(ids) + 1
            bar.update(len(ids) + 1)
        docs += len(batch)
        batch = []
        if len(train_buffer) >= p["tokens_per_shard"]:
            flush_train()
        if written >= target and len(val_buffer) >= p["val_tokens"]:
            break
    flush_train()
    bar.close()
    with open(out / "val.bin", "wb") as f:
        val_buffer[: p["val_tokens"]].tofile(f)
    write_json(done, {"train_tokens": written, "val_tokens": min(len(val_buffer), p["val_tokens"]), "docs": docs, "train_shards": shard_index})
    print(f"wrote {written} training tokens from {docs} docs to {out}")


if __name__ == "__main__":
    main()
