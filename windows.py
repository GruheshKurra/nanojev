import numpy as np
from transformers import AutoTokenizer

CONTEXT = 1024
tokenizer = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-17m", revision="987607455c61e7a5bbc85f7758e0512ea6d0ae4c")
CLS = tokenizer.cls_token_id


def make_windows(path):
    ids = np.memmap(path, dtype=np.uint16, mode="r")
    body = CONTEXT - 1
    count = len(ids) // body
    windows = np.array(ids[: count * body]).reshape(count, body)
    starts = np.full((count, 1), CLS, dtype=np.uint16)
    return np.concatenate([starts, windows], axis=1)


def batches(windows, batch_size, seed):
    order = np.random.default_rng(seed).permutation(len(windows))
    for i in range(0, len(order) - batch_size + 1, batch_size):
        yield windows[order[i : i + batch_size]]


if __name__ == "__main__":
    train = make_windows("data/train.bin")
    val = make_windows("data/val.bin")
    print("train windows:", train.shape, "val windows:", val.shape)
    print("tokens left over in train:", len(np.memmap("data/train.bin", dtype=np.uint16, mode="r")) - train.shape[0] * (CONTEXT - 1))

    first = next(batches(train, 32, seed=0))
    print("one batch:", first.shape, first.dtype)
    print("documents ending inside window 0:", int((first[0] == tokenizer.sep_token_id).sum()))
    print("start of window 0:", repr(tokenizer.decode(first[0][:25])))
