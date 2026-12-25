import argparse
import csv
from itertools import product

import numpy as np
import torch
from PIL import Image

from ensemble import CACHE_SIDE, SCORED, class_probabilities, pair_dice
from solution import (
    DEVICE,
    OUT,
    ROOT,
    Decoder,
    extract,
    features,
    rle,
    select,
    train_decoder,
    up,
)
from validate_submission import validate

WEIGHTS = (0.25, 0.0, 0.75)


def expanded_split():
    train, val = select()
    held = {p.parent.name for p in val}
    assert len(held) == 8
    extra = sorted(
        p
        for p in set((ROOT / "train").rglob("*.jpg")) - set(train)
        if p.parent.name not in held
    )
    return train, val, extra


def prepare():
    train, val, extra = expanded_split()
    print(
        f"{len(train)} original, {len(extra)} additional, {len(val)} validation",
        flush=True,
    )
    extract([("extra", extra)])


def train_expanded():
    train, val, extra = expanded_split()
    extract([("extra", extra)])
    blocks = [features("train", train), features("extra", extra)]
    train_decoder(
        blocks, train + extra, features("valid", val), val, OUT / "decoder_expanded.pt"
    )


@torch.inference_mode()
def probabilities(name, paths, checkpoint):
    model = Decoder().to(DEVICE).eval()
    model.load_state_dict(torch.load(OUT / checkpoint, map_location=DEVICE))
    x = features(name, paths)
    aux = []
    for kind in ("deeplab", "mask2former", "table"):
        file = OUT / f"{name}_{kind}.npy"
        if file.with_suffix(".txt").read_text().splitlines() != [
            p.relative_to(ROOT).as_posix() for p in paths
        ]:
            raise ValueError(f"Unexpected image order in {file}")
        aux.append(np.load(file, mmap_mode="r"))
    for i, p in enumerate(paths):
        logits = model(torch.tensor(x[i : i + 1], device=DEVICE, dtype=torch.float32))
        dino = up(logits, (CACHE_SIDE, CACHE_SIDE)).softmax(1)[0].cpu().numpy()
        deep, masks, table = [arr[i].astype(np.float32) for arr in aux]
        prob = class_probabilities(WEIGHTS, dino, deep, masks, table[1:2])
        with Image.open(p) as im:
            w, h = im.size
        yield up(torch.from_numpy(prob)[None], (h, w))[0].numpy()


def validation_stats(val, checkpoint):
    areas, peaks, dice, empty = [], [], [], []
    for p, prob in zip(val, probabilities("valid", val, checkpoint), strict=True):
        pred = prob > 0.5
        label = (
            ROOT / "train_labels" / p.relative_to(ROOT / "train").with_suffix(".png")
        )
        with Image.open(label) as im:
            truth = np.asarray(im)
        areas.append(pred.mean((1, 2)))
        peaks.append(prob.max((1, 2)))
        dice.append(pair_dice(pred, truth))
        empty.append([not np.any(truth == cls) for cls in SCORED])
    return tuple(np.asarray(x) for x in (areas, peaks, dice, empty))


GRID = [(0.0, 0.0)] + list(
    product((0.001, 0.005, 0.01, 0.025, 0.05), (0.65, 0.8, 0.9, 0.98))
)


def choose_filters(gains):
    aggregate = gains.sum(0)
    common = aggregate.sum(0).argmax()
    best = aggregate.argmax(1)
    cl = np.arange(len(SCORED))
    return np.where(aggregate[cl, best] > aggregate[cl, common] + 1, best, common)


def fit_filters(val):
    areas, peaks, dice, empty = validation_stats(val, "decoder.pt")
    gains = np.stack(
        [((areas <= area) & (peaks <= peak)) * (empty - dice) for area, peak in GRID],
        axis=-1,
    )
    artists = np.array([p.parent.name for p in val])
    oof = dice.copy()
    for artist in np.unique(artists):
        held = artists == artist
        choice = choose_filters(gains[~held])
        oof[held] += gains[held][:, np.arange(len(SCORED)), choice]
    print(
        "native baseline", dice.mean(), "filter held-artist-out", oof.mean(), flush=True
    )
    choice = choose_filters(gains)
    return np.asarray(GRID)[choice]


def write_variant(path, test, checkpoint, filters=None):
    rows = {}
    for p, prob in zip(test, probabilities("test", test, checkpoint), strict=True):
        pred = prob > 0.5
        if filters is not None:
            discard = (pred.mean((1, 2)) <= filters[:, 0]) & (
                prob.max((1, 2)) <= filters[:, 1]
            )
            pred[discard] = False
        stem = p.relative_to(ROOT / "test").with_suffix("").as_posix()
        rows[stem] = [rle(channel) for channel in pred]
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Id", "EncodedPixel"])
        for stem in (ROOT / "test" / "dram_with_unseen.txt").read_text().splitlines():
            for cls, encoded in zip(SCORED, rows[stem], strict=True):
                writer.writerow([f"{stem}_{cls}", encoded])
    validate(tmp)
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "filter", "expand"])
    stage = parser.parse_args().stage
    torch.set_num_threads(3)
    if stage == "prepare":
        prepare()
    else:
        _, val = select()
        test = sorted((ROOT / "test").rglob("*.jpg"))
        if stage == "filter":
            filters = fit_filters(val)
            print("Class filters", dict(zip(SCORED, filters.tolist())), flush=True)
            write_variant(ROOT / "submission2.csv", test, "decoder.pt", filters)
        else:
            train_expanded()
            _, _, dice, _ = validation_stats(val, "decoder_expanded.pt")
            print("native expanded", dice.mean(), flush=True)
            write_variant(ROOT / "submission3.csv", test, "decoder_expanded.pt")
