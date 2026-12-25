import argparse
import csv

import numpy as np
import torch
from PIL import Image
from torchvision.models.segmentation import (
    DeepLabV3_ResNet101_Weights,
    deeplabv3_resnet101,
)
from transformers import Mask2FormerForUniversalSegmentation

from solution import (
    DEVICE,
    IDS,
    OUT,
    ROOT,
    Decoder,
    features,
    rle,
    select,
    up,
)

COCO_NAMES = (
    "bird",
    "boat",
    "bottle",
    "cat",
    "chair",
    "cow",
    "dog",
    "horse",
    "person",
    "potted plant",
    "sheep",
)
CACHE_SIDE = 144


def images(paths, size):
    imgs = []
    for path in paths:
        with Image.open(path) as im:
            imgs.append(
                np.array(
                    im.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
                )
            )
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(DEVICE).float() / 255
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (x - mean) / std


@torch.inference_mode()
def cache(kind, groups):
    if kind in ("deeplab", "table"):
        if (OUT / "deeplab.pth").exists():
            model = deeplabv3_resnet101(
                weights_backbone=None, aux_loss=True, num_classes=21
            )
            model.load_state_dict(torch.load(OUT / "deeplab.pth", map_location="cpu"))
        else:
            model = deeplabv3_resnet101(
                weights=DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
            )
        ids = [11] if kind == "table" else IDS[1:].tolist()
    else:
        local = OUT / "mask2former"
        source = (
            local
            if (local / "pytorch_model.bin").exists()
            else "facebook/mask2former-swin-large-coco-panoptic"
        )
        model = Mask2FormerForUniversalSegmentation.from_pretrained(source)
        ids = [model.config.label2id[n] for n in COCO_NAMES]
    model.eval().to(DEVICE)
    batch_size = 2 if kind == "mask2former" else 4
    for name, paths in groups:
        dest = OUT / f"{name}_{kind}.npy"
        names = dest.with_suffix(".txt")
        manifest = "\n".join(str(p.relative_to(ROOT)) for p in paths)
        if dest.exists() and names.exists() and names.read_text() == manifest:
            continue
        tmp = dest.with_suffix(".partial")
        scores = np.lib.format.open_memmap(
            tmp, "w+", np.float16, (len(paths), len(ids) + 1, CACHE_SIDE, CACHE_SIDE)
        )
        for i in range(0, len(paths), batch_size):
            x = images(
                paths[i : i + batch_size],
                384 if kind in ("mask2former", "table") else 512,
            )
            if kind in ("deeplab", "table"):
                prob = up(model(x)["out"], (CACHE_SIDE, CACHE_SIDE)).softmax(1)[:, ids]
            else:
                result = model(pixel_values=x)
                queries = result.class_queries_logits.softmax(-1)[..., :-1]
                masks = up(
                    result.masks_queries_logits, (CACHE_SIDE, CACHE_SIDE)
                ).sigmoid()
                weighted = torch.einsum("bqc,bqhw->bchw", queries[:, :, ids], masks)
                total = torch.einsum("bq,bqhw->bhw", queries.sum(-1), masks)[:, None]
                prob = weighted / total.clamp_min(0.01)
            prob = torch.cat([(1 - prob.sum(1, keepdim=True)).clamp(0, 1), prob], 1)
            values = prob.cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite {kind} predictions in {name}, batch {i}")
            scores[i : i + len(x)] = values
            if i % 80 == 0:
                print(kind, name, i, "/", len(paths), flush=True)
        del scores
        tmp.replace(dest)
        names.write_text(manifest)


SCORED = (3, 4, 5, 8, 9, 10, 11, 12, 13, 15, 16, 17)
TABLE_INDEX = SCORED.index(11)


def class_probabilities(weights, dino, deep, masks, table):
    a, b, c = weights
    objects = (a * dino[1:] + b * deep[1:] + c * masks[1:]) * (1 - table)
    return np.concatenate([objects[:TABLE_INDEX], table, objects[TABLE_INDEX:]])


def pair_dice(pred, truth):
    valid = np.isin(truth, (0, *SCORED))
    pred = pred & valid
    actual = truth == np.asarray(SCORED)[:, None, None]
    denom = pred.sum((1, 2)) + actual.sum((1, 2))
    hits = (pred & actual).sum((1, 2))
    return np.divide(2 * hits, denom, out=np.ones(len(SCORED)), where=denom > 0)


@torch.inference_mode()
def predict(groups):
    model = Decoder().to(DEVICE).eval()
    model.load_state_dict(torch.load(OUT / "decoder.pt", map_location=DEVICE))
    grid = [(a / 4, b / 4, (4 - a - b) / 4) for a in range(5) for b in range(5 - a)]
    totals = np.zeros(len(grid))
    empty_score = 0.0
    rows = {}
    best = None
    for name, paths in groups:
        x = features(name, paths)
        aux = []
        for kind in ("deeplab", "mask2former", "table"):
            file = OUT / f"{name}_{kind}.npy"
            if file.with_suffix(".txt").read_text().splitlines() != [
                p.relative_to(ROOT).as_posix() for p in paths
            ]:
                raise ValueError(f"Image order mismatch in {file}")
            aux.append(np.load(file, mmap_mode="r"))
        for i, p in enumerate(paths):
            logits = model(
                torch.tensor(x[i : i + 1], device=DEVICE, dtype=torch.float32)
            )
            dino = up(logits, (CACHE_SIDE, CACHE_SIDE)).softmax(1)[0].cpu().numpy()
            deep, masks, table = [arr[i].astype(np.float32) for arr in aux]
            inputs = (dino, deep, masks, table[1:2])
            if name == "valid":
                label = (
                    ROOT
                    / "train_labels"
                    / p.relative_to(ROOT / "train").with_suffix(".png")
                )
                with Image.open(label) as im:
                    truth = np.asarray(
                        im.resize((CACHE_SIDE, CACHE_SIDE), Image.Resampling.NEAREST)
                    )
                empty_score += sum(not np.any(truth == cls) for cls in SCORED) / len(
                    SCORED
                )
                for j, weights in enumerate(grid):
                    pred = class_probabilities(weights, *inputs) > 0.5
                    totals[j] += pair_dice(pred, truth).mean()
            else:
                if best is None:
                    raise RuntimeError("Compute validation scores first")
                prob = class_probabilities(best, *inputs)
                with Image.open(p) as im:
                    w, h = im.size
                pred = up(torch.from_numpy(prob)[None], (h, w))[0].numpy() > 0.5
                stem = p.relative_to(ROOT / "test").with_suffix("").as_posix()
                rows[stem] = [rle(channel) for channel in pred]
        if name == "valid":
            best = grid[int(totals.argmax())]
            print(
                "Always-empty validation mean Dice",
                empty_score / len(paths),
                flush=True,
            )
            print(
                "Selected DINO, DeepLab, Mask2Former weights",
                best,
                "validation mean Dice",
                max(totals) / len(paths),
                flush=True,
            )
    manifest = (ROOT / "test" / "dram_with_unseen.txt").read_text().splitlines()
    if len(set(manifest)) != 718 or len(manifest) != 718 or set(manifest) != set(rows):
        raise ValueError("Test image manifest mismatch")
    temp = ROOT / "submission.tmp"
    with temp.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["Id", "EncodedPixel"])
        for stem in manifest:
            for cls, encoded in zip(SCORED, rows[stem], strict=True):
                writer.writerow([f"{stem}_{cls}", encoded])
    temp.replace(ROOT / "submission.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["deeplab", "mask2former", "table", "blend"])
    stage = parser.parse_args().stage
    torch.set_num_threads(3)
    _, val = select()
    groups = [("valid", val), ("test", sorted((ROOT / "test").rglob("*.jpg")))]
    if stage == "blend":
        predict(groups)
    else:
        cache(stage, groups)
