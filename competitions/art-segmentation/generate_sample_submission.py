import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

FG_CLASSES = [3, 4, 5, 8, 9, 10, 12, 13, 15, 16, 17]


def mask_to_rle(mask):
    flat = mask.flatten(order="F")
    runs = []
    i, n = 0, flat.size
    while i < n:
        if flat[i]:
            j = i
            while j < n and flat[j]:
                j += 1
            runs.extend((str(i + 1), str(j - i)))
            i = j
        else:
            i += 1
    return " ".join(runs)


def random_mask(w, h, rng):
    m = np.zeros((h, w), dtype=np.uint8)
    img = Image.fromarray(m)
    draw = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(0, 5))):
        cls = int(rng.choice(FG_CLASSES))
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        ax, ay = rng.integers(w // 10, w // 2 + 1), rng.integers(h // 10, h // 2 + 1)
        draw.ellipse((cx - ax, cy - ay, cx + ax, cy + ay), fill=cls)
    return np.asarray(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", required=True, help="path to the test/ folder")
    ap.add_argument("--out", default="sample_submission.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    images = sorted(Path(args.test_dir).rglob("*.jpg"))
    print(f"{len(images)} test images")

    n_rows = 0
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "class_id", "rle"])
        for k, tp in enumerate(images, 1):
            rel = tp.relative_to(args.test_dir).as_posix()
            w, h = Image.open(tp).size
            m = random_mask(w, h, rng)
            for cls in FG_CLASSES:
                rle = mask_to_rle(m == cls)
                if rle:
                    wr.writerow([rel, cls, rle])
                    n_rows += 1
            if k % 100 == 0:
                print(f"  {k}/{len(images)}")
    print(f"wrote {args.out}: {n_rows} rows")


if __name__ == "__main__":
    main()
