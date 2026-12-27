"""MLM loss of pretraining checkpoints on every validation window, split by source (FineWeb-Edu, then Wikipedia)."""

import sys

import numpy as np
import torch
import torch.nn.functional as F

from masking import mask_batch
from nanojev.model import EncoderForMLM, load_mlm_checkpoint
from nanojev.utils import autocast, device
from windows import CONTEXT, make_windows

FINEWEB_TOKENS = 180_458  # prepare.py writes these first in val.bin, then Wikipedia (see runs/prepare-1b.log)

dev = device()
val = make_windows("data/1b/val.bin")
batches = [mask_batch(val[i : i + 1], torch.Generator().manual_seed(20_000 + i)) for i in range(len(val))]
# Position j >= 1 of window w holds val.bin token w * (CONTEXT - 1) + j - 1; position 0 is the added [CLS].
source = [np.r_[False, np.arange(w * (CONTEXT - 1), (w + 1) * (CONTEXT - 1)) >= FINEWEB_TOKENS] for w in range(len(val))]

print("| Checkpoint | Tokens seen | FineWeb-Edu | Wikipedia | All |")
print("|---|---|---|---|---|")
for path in sys.argv[1:]:
    model = load_mlm_checkpoint(path).to(dev).eval()
    state = torch.load(path, map_location="cpu", weights_only=True)
    sums = {False: [0.0, 0], True: [0.0, 0]}
    with torch.no_grad(), autocast(dev):
        for (inputs, labels), wiki in zip(batches, source):
            picked = labels[0] != -100
            hidden = model.model(inputs.to(dev))[0][picked.to(dev)]
            loss = F.cross_entropy(model.decoder(model.head(hidden)).float(), labels[0][picked].to(dev), reduction="none").cpu()
            for flag in (False, True):
                part = loss[torch.from_numpy(wiki)[picked] == flag]
                sums[flag][0] += part.sum().item()
                sums[flag][1] += len(part)
    fw, wk = (sums[f][0] / sums[f][1] for f in (False, True))
    total = (sums[False][0] + sums[True][0]) / (sums[False][1] + sums[True][1])
    print(f"| {path} | {state['tokens']:,} | {fw:.3f} | {wk:.3f} | {total:.3f} |", flush=True)
print(f"\n{len(val)} windows; masked targets: FineWeb {sums[False][1]:,}, Wikipedia {sums[True][1]:,}")
