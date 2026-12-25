import csv
from itertools import product

import numpy as np
import torch
from PIL import Image

from ensemble import CACHE_SIDE, SCORED, TABLE_INDEX
from solution import DEVICE, OUT, ROOT, Decoder, features, select, up
from validate_submission import validate
from variants import GRID, choose_filters, validation_stats


@torch.inference_mode()
def agreement(split, paths):
    model = Decoder().to(DEVICE).eval()
    model.load_state_dict(torch.load(OUT / "decoder.pt", map_location=DEVICE))
    x = features(split, paths)
    for k in ("deeplab", "mask2former"):
        manifest = (OUT / f"{split}_{k}.txt").read_text().splitlines()
        assert manifest == [p.relative_to(ROOT).as_posix() for p in paths]
    deep, masks = [
        np.load(OUT / f"{split}_{k}.npy", mmap_mode="r")
        for k in ("deeplab", "mask2former")
    ]
    values = []
    for i in range(len(paths)):
        logits = model(torch.tensor(x[i : i + 1], device=DEVICE, dtype=torch.float32))
        dino = up(logits, (CACHE_SIDE, CACHE_SIDE)).softmax(1)[0, 1:].cpu().numpy()
        m = masks[i, 1:].astype(np.float32)
        d = deep[i, 1:].astype(np.float32)
        other = np.maximum(dino, d)
        support = np.where(0.25 * dino + 0.75 * m > 0.5, np.minimum(m, other), 0).max(
            (1, 2)
        )
        values.append(np.insert(support, TABLE_INDEX, 0.0))
    return np.asarray(values)


RULES = [
    (area, weak, strong)
    for area, weak, strong in product(
        (0.01, 0.03, 0.06), (0.1, 0.2, 0.35), (0.55, 0.75)
    )
]


def discard(base, area, support, rule):
    if rule is None:
        return base
    limit, weak, strong = rule
    result = (base & (support < strong)) | ((area <= limit) & (support < weak))
    result[:, TABLE_INDEX] = base[:, TABLE_INDEX]
    return result


def base_choice(gains, train, areas, peaks):
    cut = np.asarray(GRID)[choose_filters(gains[train])]
    return (areas <= cut[:, 0]) & (peaks <= cut[:, 1])


def select_rule(base, areas, support, delta, train):
    scores = [
        np.sum(discard(base, areas, support, r)[train] * delta[train])
        for r in [None, *RULES]
    ]
    return [None, *RULES][int(np.argmax(scores))]


def main():
    _, val = select()
    areas, peaks, dice, empty = validation_stats(val, "decoder.pt")
    support = agreement("valid", val)
    delta = empty - dice
    gains = np.stack([((areas <= a) & (peaks <= p)) * delta for a, p in GRID], axis=-1)
    artists = np.asarray([p.parent.name for p in val])
    score2, score4 = dice.copy(), dice.copy()
    for artist in np.unique(artists):
        held = artists == artist
        base = base_choice(gains, ~held, areas, peaks)
        rule = select_rule(base, areas, support, delta, ~held)
        new = discard(base, areas, support, rule)
        score2[held] += (base * delta)[held]
        score4[held] += (new * delta)[held]
        print(artist, "change", (score4[held] - score2[held]).mean(), flush=True)
    print("held-out artist mean Dice", score2.mean(), score4.mean(), flush=True)
    if score4.mean() <= score2.mean():
        return
    all_val = np.ones(len(val), bool)
    rule = select_rule(
        base_choice(gains, all_val, areas, peaks), areas, support, delta, all_val
    )
    print("final rule", rule, flush=True)
    test = sorted((ROOT / "test").rglob("*.jpg"))
    support = agreement("test", test)

    def read_rows(name):
        with (ROOT / name).open(newline="") as f:
            return {r["Id"]: r["EncodedPixel"] for r in csv.DictReader(f)}

    original = read_rows("submission.csv")
    second = read_rows("submission2.csv")
    out = second.copy()
    removed = recovered = 0
    for i, path in enumerate(test):
        stem = path.relative_to(ROOT / "test").with_suffix("").as_posix()
        keys = [f"{stem}_{c}" for c in SCORED]
        with Image.open(path) as im:
            pixels = im.width * im.height
        areas = np.array(
            [sum(map(int, original[k].split()[1::2])) / pixels for k in keys]
        )
        base = np.array([second[k] == "-" for k in keys])
        hide = discard(base[None], areas[None], support[i : i + 1], rule)[0]
        for k, hidden in zip(keys, hide, strict=True):
            out[k] = "-" if hidden else original[k]
            removed += out[k] == "-" and second[k] != "-"
            recovered += out[k] != "-" and second[k] == "-"
    if removed + recovered == 0:
        print("No distinct candidate")
        return
    tmp = ROOT / "submission4.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "EncodedPixel"])
        writer.writerows(out.items())
    validate(tmp)
    tmp.replace(ROOT / "submission4.csv")
    print("removed", removed, "restored", recovered, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    main()
