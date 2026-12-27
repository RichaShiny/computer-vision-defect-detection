"""Measure sensitivity to image size on the original transistor split."""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from download import ROOT, subset
from inspect_parts import encoder, features, read, scores


def distances(tokens):
    """Bound the size of the similarity matrix at high resolution."""
    bank = tokens[:4].flatten(0, 1)
    return torch.cat(
        [(1 - (chunk @ bank.T).amax(-1)).clamp_min(0) for chunk in tokens[4:].split(4)]
    ).numpy()


def summarize(values, labels):
    if len(values) != 20 + len(labels):
        raise ValueError("Expected 20 calibration scores followed by the test scores")
    threshold = float(max(values[:20]))
    test = np.asarray(values[20:])
    alerts = test > threshold
    labels = np.asarray(labels)
    return {
        "threshold": threshold,
        "auc": round(float(roc_auc_score(labels != "good", test)), 4),
        "alerts": {
            str(k): [int(alerts[labels == k].sum()), int((labels == k).sum())]
            for k in np.unique(labels)
        },
    }


def experiment():
    model = encoder()
    rows = subset("transistor")
    labels = [x["defect"]["label"] for x in rows[24:]]
    report = {}
    for size in (224, 448):
        batches = []
        for i in range(0, len(rows), 4):
            imgs = [read(ROOT / x["filepath"], size) for x in rows[i : i + 4]]
            batches.append(features(model, imgs)[0])
            print(size, i, flush=True)
        maps = distances(torch.cat(batches))
        report[f"{size}px top 3"] = summarize(scores(maps), labels)
        if size == 448:
            report["448px top 12"] = summarize(
                np.sort(maps, axis=1)[:, -12:].mean(1), labels
            )
        del batches
    return report


if __name__ == "__main__":
    Path("resolution.json").write_text(json.dumps(experiment(), indent=2) + "\n")
