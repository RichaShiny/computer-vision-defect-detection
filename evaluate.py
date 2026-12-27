"""Generate a self-contained inspection viewer and machine-readable metrics."""

import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from download import ROOT, subset
from inspect_parts import GRID, SIZE, compare, read, scores


def pack(im, fmt="JPEG"):
    stream = io.BytesIO()
    im.save(stream, fmt, quality=91)
    return base64.b64encode(stream.getvalue()).decode()


def run(category):
    rows = subset(category)
    refs, cal, test = rows[:4], rows[4:24], rows[24:]
    assert len({x["filepath"] for x in rows}) == len(rows)
    assert all(
        x["split"] == "train" and x["defect"]["label"] == "good" for x in refs + cal
    )
    assert all(x["split"] == "test" for x in test)
    arrays = np.load(ROOT / (category + ".npz"))
    tokens, rgb = [torch.from_numpy(arrays[k]) for k in ("tokens", "rgb")]
    if arrays["paths"].tolist() != [x["filepath"] for x in rows] or len(rows) != len(
        tokens
    ):
        raise ValueError(
            "Cached features do not match dataset order. Run extract.py again."
        )
    y = np.array([x["defect"]["label"] != "good" for x in test])
    masks = [
        Image.open(ROOT / x["defect_mask"]["mask_path"])
        .convert("L")
        .resize((SIZE, SIZE), Image.Resampling.NEAREST)
        if label
        else Image.new("L", (SIZE, SIZE))
        for label, x in zip(y, test)
    ]
    cases = [
        {
            "label": x["defect"]["label"],
            "path": x["filepath"],
            "photo": pack(read(ROOT / x["filepath"])),
            "mask": pack(mask, "PNG"),
        }
        for x, mask in zip(test, masks)
    ]
    summary = {}
    for shots in (1, 4):
        for method, maps in compare((tokens, rgb), shots).items():
            name = f"{method} / {shots}"
            values = scores(maps)
            threshold = float(values[4 - shots : 24 - shots].max())
            s = values[24 - shots :]
            alarms = s > threshold
            hits = 0
            for case, mask, score, heat in zip(cases, masks, s, maps[24 - shots :]):
                row, col = divmod(int(heat.argmax()), GRID)
                hits += int(mask.getpixel((14 * col + 7, 14 * row + 7)) > 0)
                case[name] = {
                    "score": float(score),
                    "heat": np.rint(255 * heat / max(heat.max(), 1e-8))
                    .astype(int)
                    .tolist(),
                }
            summary[name] = {
                "auc": round(float(roc_auc_score(y, s)), 4),
                "threshold": threshold,
                "caught": int(sum(y & alarms)),
                "defects": int(sum(y)),
                "false": int(sum(~y & alarms)),
                "good": int(sum(~y)),
                "hits": hits,
            }
    return {
        "summary": summary,
        "cases": cases,
        "refs": [pack(read(ROOT / x["filepath"])) for x in refs],
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    results = {cat: run(cat) for cat in ["bottle", "transistor"]}
    report = {k: v["summary"] for k, v in results.items()}
    Path("metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    for k, v in report.items():
        for name, r in v.items():
            print(k, name, r)
    template = Path(__file__).with_name("viewer.html")
    if template.exists():
        Path("index.html").write_text(
            template.read_text().replace(
                "__PREDICTIONS__", json.dumps(results, separators=(",", ":"))
            )
        )
