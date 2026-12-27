import numpy as np
import torch

from download import ROOT, subset
from inspect_parts import encoder, features, read

if __name__ == "__main__":
    model = encoder()
    for category in ["bottle", "transistor"]:
        rows = subset(category)
        batches = []
        for i in range(0, len(rows), 8):
            print(category, i, flush=True)
            batches.append(
                features(model, [read(ROOT / x["filepath"]) for x in rows[i : i + 8]])
            )
        np.savez(
            ROOT / (category + ".npz"),
            paths=[x["filepath"] for x in rows],
            **{
                k: torch.cat(v).numpy()
                for k, v in zip(["tokens", "rgb"], zip(*batches))
            },
        )
