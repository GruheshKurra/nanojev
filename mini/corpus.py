"""One mixed stream with private crash recovery and validation-first filtering."""

import hashlib
import random
import sqlite3
import time
import zlib
from collections import Counter
from contextlib import closing
from itertools import chain

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from mini.data import fingerprint, spans
from mini.protocol import checksum, digest, require
from nanojev.utils import write_json


def draws(db, cfg, check, times):
    sources = cfg["pretrain"]["sources"]
    seed = cfg["seed"]
    rng = random.Random(seed)
    consumed = Counter()
    streams = {}
    i = 0
    committed = time.monotonic()
    while True:
        check()
        i += 1
        src = rng.choices(sources, weights=[s["weight"] for s in sources])[0]
        name = src["repo"]
        row = db.execute("SELECT source, text FROM docs WHERE ordinal=?", (i,)).fetchone()
        if row:
            require(row[0] == name, "changed source order")
            text = zlib.decompress(row[1]).decode()
        else:
            start = time.monotonic()
            if name not in streams:
                dataset = load_dataset(
                    name, src["config"], split="train", revision=src["revision"], streaming=True
                )
                data = dataset.shuffle(seed=seed, buffer_size=cfg["pretrain"]["shuffle_buffer"])
                streams[name] = iter(data.skip(consumed[name]) if consumed[name] else data)
            text = next(streams[name])["text"]
            times["stream_s"] += time.monotonic() - start
            db.execute(
                "INSERT INTO docs VALUES (?, ?, ?, NULL, NULL)", (i, name, zlib.compress(text.encode(), 1))
            )
        consumed[name] += 1
        if i % 100 == 0 or time.monotonic() - committed >= 300:
            db.commit()
            committed = time.monotonic()
        yield i, name, text


def cache_path(path, cfg):
    """Shared by every study that draws the same documents with the same tokenizer."""
    p = cfg["pretrain"]
    key = {
        "sources": p["sources"],
        "seed": cfg["seed"],
        "shuffle_buffer": p["shuffle_buffer"],
        "tokenizer": [cfg["model"]["repo"], cfg["model"]["revision"]],
    }
    folder = path.parent.parent / "cache"
    folder.mkdir(exist_ok=True)
    return folder / f"corpus-{digest(key)[:16]}.sqlite"


def corpus(path, cfg, tok, states, blocked, check, cache=None):
    """First lock validation. Then reuse buffered training documents in draw order."""
    start = time.monotonic()
    times = {"stream_s": 0.0, "tokenisation_s": 0.0}
    p = cfg["pretrain"]
    counts = {s["repo"]: Counter() for s in p["sources"]}
    seen, val_spans, pending = set(), set(), []
    manifest = path / "documents.tsv.tmp"
    cache = cache or path / "private-cache.sqlite"
    require(not cache.is_symlink(), "linked corpus cache")
    with closing(sqlite3.connect(cache)) as db, manifest.open("w") as docs:
        db.execute(
            "CREATE TABLE IF NOT EXISTS docs (ordinal INTEGER PRIMARY KEY, source TEXT, text BLOB, ids BLOB, seal BLOB)"
        )
        times["cached_draws"] = db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
        require(
            db.execute("SELECT COALESCE(MAX(ordinal),0) FROM docs").fetchone()[0] == times["cached_draws"],
            "missing cached draw",
        )
        stream = draws(db, cfg, check, times)
        docs.write("split\tsource\tsha256\ttokens\n")
        for part in ("val", "train"):
            remaining = p[part + "_tokens"]
            tmp = path / (part + ".bin.tmp")
            committed = time.monotonic()
            with tmp.open("wb") as out, tqdm(total=remaining, desc=part, unit="tok") as bar:
                for i, name, text in chain(pending if part == "train" else (), stream):
                    check()
                    stat = counts[name]
                    key = fingerprint(text)
                    is_val = int(key[:8], 16) % 10000 < 100
                    if is_val != (part == "val"):
                        if part == "val":
                            pending.append((i, name, text))
                        else:
                            stat["surplus_validation"] += 1
                        continue
                    if key in seen or not text.strip():
                        stat["duplicates_or_blank"] += 1
                        continue
                    seen.add(key)
                    grams = spans(text)
                    if key in states or not grams.isdisjoint(blocked):
                        stat["decision_overlap"] += 1
                        continue
                    if part == "val":
                        val_spans.update(grams)
                    elif not grams.isdisjoint(val_spans):
                        stat["validation_overlap"] += 1
                        continue
                    blob, seal = db.execute("SELECT ids,seal FROM docs WHERE ordinal=?", (i,)).fetchone()
                    if blob is None:
                        tic = time.monotonic()
                        ids = tok(text, add_special_tokens=False)["input_ids"] + [tok.sep_token_id]
                        require(0 <= min(ids) and max(ids) < 50368, "out of range token")
                        blob = np.asarray(ids, dtype="<u2").tobytes()
                        times["tokenisation_s"] += time.monotonic() - tic
                        db.execute(
                            "UPDATE docs SET ids=?,seal=? WHERE ordinal=?",
                            (blob, hashlib.sha256(key.encode() + blob).digest(), i),
                        )
                    else:
                        cached = np.frombuffer(blob, dtype="<u2")
                        require(
                            seal == hashlib.sha256(key.encode() + blob).digest()
                            and len(cached)
                            and cached.max() < 50368
                            and cached[-1] == tok.sep_token_id,
                            "invalid cached token sequence",
                        )
                    if time.monotonic() - committed >= 300:
                        db.commit()
                        committed = time.monotonic()
                    n = min(remaining, len(blob) // 2)
                    require(n > 0, "empty cached document")
                    out.write(blob[: 2 * n])
                    docs.write(f"{part}\t{name}\t{key}\t{n}\n")
                    stat[part + "_documents"] += 1
                    stat[part + "_tokens"] += n
                    remaining -= n
                    bar.update(n)
                    if not remaining:
                        break
            db.commit()
            require(not remaining and tmp.stat().st_size == 2 * p[part + "_tokens"], "short shard")
            tmp.replace(path / (part + ".bin"))
            for stat in counts.values():
                require(stat[part + "_tokens"] > 0, "missing corpus source in " + part)
                stat[part + "_token_fraction"] = stat[part + "_tokens"] / p[part + "_tokens"]
    manifest.replace(path / "documents.tsv")
    files = {f: checksum(path / f) for f in ("train.bin", "val.bin", "documents.tsv")}
    write_json(
        path / "corpus.json",
        {
            "sources": counts,
            "files": files,
            "sampling": "weighted documents, hash validation 1%, truncated final document",
        },
    )
    times["corpus_s"] = time.monotonic() - start
    return times
