"""Inspect a directory with a threshold calibrated on separate good parts."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from inspect_parts import encoder, features, read, scores


def files(folder):
    paths = sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not paths:
        raise ValueError(f"No supported images in {folder}")
    return paths


def check_split(refs, calibration, queries):
    seen = set()
    for group in (refs, calibration, queries):
        hashes = {hashlib.sha256(p.read_bytes()).digest() for p in group}
        if hashes & seen:
            raise ValueError("Identical files appear in more than one input group")
        seen.update(hashes)


def score_files(model, bank, paths):
    for start in range(0, len(paths), 8):
        chunk = paths[start : start + 8]
        tokens, _ = features(model, [read(path) for path in chunk])
        # Stream reference blocks to limit peak similarity memory.
        similarity = torch.stack(
            [(tokens @ block.T).amax(-1) for block in bank.split(1024)]
        ).amax(0)
        values = scores((1 - similarity).clamp_min(0).numpy())
        yield from zip(chunk, values)


def report(calibration, queries, output):
    threshold = float(np.max(calibration))
    writer = csv.writer(output)
    writer.writerow(["file", "score", "threshold", "review"])
    for path, score in queries:
        name = path.name
        if name.lstrip().startswith(("=", "+", "-", "@")):
            name = "'" + name
        writer.writerow(
            [name, float(score), threshold, "yes" if float(score) > threshold else "no"]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("references", "calibration", "queries"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    args = parser.parse_args()
    refs, cal, queries = map(files, (args.references, args.calibration, args.queries))
    check_split(refs, cal, queries)
    if args.output.exists():
        parser.error("Choose a new output filename to preserve existing results")
    model = encoder()
    bank = torch.cat(
        [
            features(model, [read(p) for p in refs[i : i + 8]])[0]
            for i in range(0, len(refs), 8)
        ]
    ).flatten(0, 1)
    calibration = [value for _, value in score_files(model, bank, cal)]
    predictions = list(score_files(model, bank, queries))
    with args.output.open("x", newline="", encoding="utf-8") as output:
        report(calibration, predictions, output)


if __name__ == "__main__":
    main()
