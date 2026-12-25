import csv
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
CLASSES = (3, 4, 5, 8, 9, 10, 11, 12, 13, 15, 16, 17)


def reference_encode(mask):
    pixels = np.concatenate(([0], mask.flatten(order="F"), [0]))
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))


def validate(csv_path=ROOT / "submission.csv"):
    test = ROOT / "test"
    stems = (test / "dram_with_unseen.txt").read_text().splitlines()
    expected = {f"{stem}_{cls}" for stem in stems for cls in CLASSES}
    sizes = {}
    for path in test.rglob("*.jpg"):
        with Image.open(path) as im:
            sizes[path.relative_to(test).with_suffix("").as_posix()] = im.size
    if len(expected) != 8616 or set(stems) != set(sizes):
        raise ValueError("Check test manifest")
    empty = tables = 0
    with csv_path.open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != ["Id", "EncodedPixel"]:
            raise ValueError("Incorrect header")
        for key, encoded in reader:
            expected.remove(key)
            if encoded == "-":
                empty += 1
                continue
            stem, cls = key.rsplit("_", 1)
            w, h = sizes[stem]
            runs = np.array(encoded.split(), dtype=int).reshape(-1, 2)
            starts = runs[:, 0] - 1
            stops = starts + runs[:, 1]
            if (
                not len(runs)
                or np.any(starts < 0)
                or np.any(stops > w * h)
                or np.any(starts >= stops)
            ):
                raise ValueError(f"Invalid RLE in {key}")
            flat = np.zeros(h * w, dtype=np.uint8)
            for start, stop in zip(starts, stops):
                flat[start:stop] = 1
            if reference_encode(flat.reshape((h, w), order="F")) != encoded:
                raise ValueError(f"RLE round-trip failed for {key}")
            tables += cls == "11"
    if expected:
        raise ValueError(f"Missing {len(expected)} keys")
    print(
        f"Verified 8616 unique IDs, 718 paintings, {empty} empty masks, {tables} nonempty dining-table masks."
    )


if __name__ == "__main__":
    validate()
