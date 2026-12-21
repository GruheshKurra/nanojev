import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
from nanojev.model import load_ettin, num_params

REPO = "jhu-clsp/ettin-encoder-17m"
REVISION = "987607455c61e7a5bbc85f7758e0512ea6d0ae4c"

tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
ettin = AutoModelForMaskedLM.from_pretrained(REPO, revision=REVISION, attn_implementation="sdpa").eval()
ours = load_ettin(REPO, REVISION).eval()

texts = ["A £75 refund qualifies under a £100 limit.", "The parcel left the warehouse on Monday, two days after the order was paid. " * 12]
batch = tokenizer(texts, return_tensors="pt", padding=True)
real = batch["attention_mask"].bool()

with torch.no_grad():
    a = ettin(**batch).logits
    b = ours(batch["input_ids"], batch["attention_mask"])
gap = (a[real] - b[real]).abs().max().item()
print("tokens per text:", real.sum(1).tolist())
print(f"largest logit difference at real tokens: {gap:.2e}")
print("parameters:", f"{num_params(ours):,}")
assert gap < 1e-5, "logits do not match Ettin"

ids = tokenizer("The capital of France is [MASK].", return_tensors="pt")["input_ids"]
with torch.no_grad():
    guess = ours(ids)[0, (ids[0] == tokenizer.mask_token_id).nonzero()[0, 0]].argmax()
print("fills [MASK] with:", repr(tokenizer.decode(guess)))
