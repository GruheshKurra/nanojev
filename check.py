import time
import torch
import transformers
import datasets

print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("datasets", datasets.__version__)
print("Apple GPU:", torch.backends.mps.is_available())

for device in ["cpu", "mps"]:
    x = torch.randn(4096, 4096, device=device)
    y = x @ x
    if device == "mps":
        torch.mps.synchronize()
    start = time.time()
    for _ in range(10):
        y = x @ x
    if device == "mps":
        torch.mps.synchronize()
    print(device, round((time.time() - start) / 10 * 1000, 1), "ms per 4096x4096 matrix multiply")
