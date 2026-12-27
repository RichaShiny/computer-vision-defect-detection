"""Fetch a reproducible noncommercial subset of MVTec AD."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("data")
BASE = "https://huggingface.co/datasets/Voxel51/mvtec-ad/resolve/30a183a3b96e3aef953f230784b123b719b09d97/"


def fetch(name):
    dest = ROOT / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "--max-time",
                "90",
                "--retry",
                "3",
                "-fsSL",
                BASE + name,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(dest)
    return dest


def subset(category):
    rows = [
        x
        for x in json.loads((ROOT / "samples.json").read_text())["samples"]
        if x["category"]["label"] == category
    ]
    return [x for x in rows if x["split"] == "train"][:24] + [
        x for x in rows if x["split"] == "test"
    ]


if __name__ == "__main__":
    fetch("samples.json")
    for category in ["bottle", "transistor"]:
        files = [
            f
            for x in subset(category)
            for f in [x["filepath"], x.get("defect_mask", {}).get("mask_path")]
            if f
        ]
        with ThreadPoolExecutor(6) as pool:
            for i, _ in enumerate(pool.map(fetch, files)):
                if i % 40 == 0:
                    print(category, i, len(files), flush=True)
