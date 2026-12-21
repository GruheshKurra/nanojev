import torch
from windows import tokenizer, make_windows, batches

MASK_RATE = 0.3
MASK = tokenizer.mask_token_id
SPECIAL = torch.tensor([tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id])


def mask_batch(batch, generator):
    inputs = torch.from_numpy(batch.astype("int64"))
    labels = inputs.clone()
    ordinary = ~torch.isin(inputs, SPECIAL)
    picked = (torch.rand(inputs.shape, generator=generator) < MASK_RATE) & ordinary
    labels[~picked] = -100

    roll = torch.rand(inputs.shape, generator=generator)
    to_mask = picked & (roll < 0.8)
    to_random = picked & (roll >= 0.8) & (roll < 0.9)
    inputs[to_mask] = MASK
    random_ids = torch.randint(0, tokenizer.vocab_size, inputs.shape, generator=generator)
    inputs[to_random] = random_ids[to_random]
    return inputs, labels


if __name__ == "__main__":
    train = make_windows("data/train.bin")
    batch = next(batches(train, 32, seed=0))
    generator = torch.Generator().manual_seed(0)
    inputs, labels = mask_batch(batch, generator)

    picked = labels != -100
    original = torch.from_numpy(batch.astype("int64"))
    print("inputs:", inputs.shape, inputs.dtype)
    print(f"picked: {picked.float().mean():.3f}")
    print(f"of picked -> [MASK]: {(inputs[picked] == MASK).float().mean():.3f}")
    print(f"of picked -> unchanged: {(inputs[picked] == original[picked]).float().mean():.3f}")
    print("[CLS] ever picked:", bool(picked[:, 0].any()))
    print()
    print("original:", tokenizer.decode(original[0, :20]))
    print("masked:  ", tokenizer.decode(inputs[0, :20]))
    print("labels:  ", labels[0, :20].tolist())
