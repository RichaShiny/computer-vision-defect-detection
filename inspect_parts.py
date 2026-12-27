"""Frozen DINOv2 patch matching and a position-aligned RGB baseline."""

import os

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import Dinov2Model

SIZE = 224
GRID = SIZE // 14


def encoder():
    torch.set_num_threads(4)
    return Dinov2Model.from_pretrained(
        os.getenv("PATCH_MODEL", "facebook/dinov2-small"),
        revision="ed25f3a31f01632728cabb09d1542f84ab7b0056",
    ).eval()


def read(path, size=SIZE):
    with Image.open(path) as im:
        return (
            ImageOps.exif_transpose(im)
            .convert("RGB")
            .resize((size, size), Image.Resampling.BICUBIC)
        )


@torch.inference_mode()
def features(model, images):
    x = torch.tensor(np.stack([np.asarray(im) for im in images])).float() / 255
    grid = x.shape[1] // 14
    rgb = x.reshape(-1, grid, 14, grid, 14, 3).mean((2, 4)).flatten(1, 2)
    x = (x - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    tokens = model(pixel_values=x.permute(0, 3, 1, 2)).last_hidden_state[:, 1:]
    return torch.nn.functional.normalize(tokens, dim=-1), rgb


def compare(features, shots=4):
    tokens, rgb = features
    bank = tokens[:shots].flatten(0, 1)
    dist = (1 - tokens[shots:] @ bank.T).clamp_min(0)
    deep = dist.amin(-1)
    # A patch five cells away pays 0.10 additional distance.
    axis = torch.arange(GRID).float()
    coords = torch.cartesian_prod(axis, axis)
    penalty = torch.cdist(coords, coords).square() * 0.004
    local = (dist + penalty.repeat(1, shots)).amin(-1)
    color = (rgb[shots:] - rgb[:shots].mean(0)).square().mean(-1).sqrt()
    return {"DINOv2": deep.numpy(), "Spatial": local.numpy(), "RGB": color.numpy()}


def scores(maps):
    return np.sort(maps, axis=1)[:, -3:].mean(1)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Compare a part to reference images")
    p.add_argument("query")
    p.add_argument("references", nargs="+")
    a = p.parse_args()
    images = [read(f) for f in a.references + [a.query]]
    heat = compare(features(encoder(), images), len(a.references))["DINOv2"]
    print("Anomaly score", float(scores(heat)[0]))
    mask = Image.fromarray(
        np.uint8(190 * heat.reshape(GRID, GRID) / max(heat.max(), 1e-6))
    ).resize(images[-1].size, Image.Resampling.BILINEAR)
    Image.composite(Image.new("RGB", mask.size, "orangered"), images[-1], mask).save(
        "inspection.png"
    )
