"""Random fixed-length windows from the token shards, with MLM masking done in the data workers."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

# Ids below this are the plain vocabulary. Ettin's added tokens start at 50254.
PLAIN_VOCAB_END = 50254


def apply_mlm_mask(windows, mask_prob, mask_id, special_ids, rng):
    """Returns (input_ids, labels). 80 percent of chosen tokens become [MASK], 10 random, 10 unchanged."""
    labels = np.full(windows.shape, -100, dtype=np.int64)
    candidates = ~np.isin(windows, special_ids)
    chosen = candidates & (rng.random(windows.shape) < mask_prob)
    labels[chosen] = windows[chosen]

    inputs = windows.copy()
    action = rng.random(windows.shape)
    inputs[chosen & (action < 0.8)] = mask_id
    random_slots = chosen & (action >= 0.8) & (action < 0.9)
    inputs[random_slots] = rng.integers(0, PLAIN_VOCAB_END, size=random_slots.sum())
    return inputs, labels


class ShardWindows(IterableDataset):
    """Yields whole batches, so the DataLoader runs with batch_size=None."""

    def __init__(self, paths, context, batch_size, mask_prob, ids, seed, *, start_step=None):
        self.paths = [str(p) for p in paths]
        self.context = context
        self.batch_size = batch_size
        self.mask_prob = mask_prob
        self.ids = ids
        self.seed = seed
        self.start_step = start_step

    def __iter__(self):
        info = get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        body = self.context - 2
        shards = [np.memmap(p, dtype=np.uint16, mode="r") for p in self.paths]
        # The last shard can be shorter than one window at the larger context.
        shards = [s for s in shards if len(s) >= body]
        if not shards:
            raise ValueError("no shard can supply a full context window")
        sizes = np.array([len(s) - body + 1 for s in shards], dtype=np.float64)
        weights = sizes / sizes.sum()
        special = np.array([self.ids["cls"], self.ids["sep"], self.ids["pad"]], dtype=np.int64)

        # Ordered DataLoader delivery maps worker i to batches i, i + workers, ...
        # Make each legacy draw a function of its absolute cursor, independent of prefetch.
        step = (self.start_step or 0) + (info.id if info else 0)
        while True:
            if self.start_step is not None:
                rng = np.random.default_rng([self.seed, step, 1])
                step += info.num_workers if info else 1
            windows = np.empty((self.batch_size, self.context), dtype=np.int64)
            windows[:, 0] = self.ids["cls"]
            windows[:, -1] = self.ids["sep"]
            for i, shard_id in enumerate(rng.choice(len(shards), size=self.batch_size, p=weights)):
                shard = shards[shard_id]
                start = rng.integers(0, len(shard) - body + 1)
                windows[i, 1:-1] = shard[start : start + body]
            inputs, labels = apply_mlm_mask(windows, self.mask_prob, self.ids["mask"], special, rng)
            yield torch.from_numpy(inputs), torch.from_numpy(labels)


def token_ids(tokenizer):
    return {
        "cls": tokenizer.cls_token_id,
        "sep": tokenizer.sep_token_id,
        "pad": tokenizer.pad_token_id,
        "mask": tokenizer.mask_token_id,
    }


def train_shards(shard_dir):
    return sorted(Path(shard_dir).glob("train_*.bin"))
