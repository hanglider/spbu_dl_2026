import hashlib
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
OUT.mkdir(exist_ok=True)
IDS = np.array([0, 3, 4, 5, 8, 9, 10, 12, 13, 15, 16, 17], dtype=np.uint8)
LOOKUP = np.full(256, 255, np.uint8)
LOOKUP[IDS] = np.arange(len(IDS))
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL = "vit_large_patch16_dinov3.lvd1689m"
SIZE = 288
GRID = SIZE // 16
SIDE = 96


def mask(path, side=None):
    f = ROOT / "train_labels" / path.relative_to(ROOT / "train").with_suffix(".png")
    with Image.open(f) as im:
        if side:
            im = im.resize((side, side), Image.Resampling.NEAREST)
        raw = np.asarray(im, dtype=np.int32)
    return LOOKUP[np.clip(raw, 0, 255)]


def select():
    paths = sorted((ROOT / "train").rglob("*.jpg"))
    tiny = np.stack([mask(p, 32) for p in paths])
    present = np.stack([(tiny == c).any(axis=(1, 2)) for c in range(len(IDS))], axis=1)
    rng = np.random.default_rng(42)
    artists = np.array([p.parent.name for p in paths])
    groups, group_idx = np.unique(artists, return_inverse=True)
    counts = np.stack([present[group_idx == i].sum(0) for i in range(len(groups))])
    best = np.inf
    for _ in range(3000):
        chosen = rng.choice(len(groups), len(groups) // 6, replace=False)
        frac = counts[chosen].sum(0) / np.maximum(counts.sum(0), 1)
        cost = np.mean(np.abs(np.log(np.maximum(frac, 0.001) / 0.16)))
        if cost < best:
            best, held = cost, chosen
    train = np.flatnonzero(~np.isin(group_idx, held))
    val = np.flatnonzero(np.isin(group_idx, held))

    def sample(pool, n):
        weights = (present[pool] / present[pool].sum(0).clip(1) ** 0.7).max(1)
        weights = 0.55 * weights / weights.sum() + 0.45 / len(pool)
        return sorted(rng.choice(pool, min(n, len(pool)), replace=False, p=weights))

    tr = sample(train, 1800)
    va = sample(val, 240)
    return [paths[i] for i in tr], [paths[i] for i in va]


@torch.inference_mode()
def extract(groups):
    model = None
    dtype = torch.bfloat16 if DEVICE == "mps" else torch.float32
    for name, paths in groups:
        digest = hashlib.sha256(
            "\n".join(str(p.relative_to(ROOT)) for p in paths).encode()
        ).hexdigest()[:10]
        file = OUT / f"{name}_stable_{SIZE}_{digest}.npy"
        if file.exists():
            continue
        if model is None:
            model = (
                timm.create_model(MODEL, pretrained=True, img_size=SIZE, num_classes=0)
                .eval()
                .to(DEVICE, dtype)
            )
            cfg = timm.data.resolve_model_data_config(model)
            mean = torch.tensor(cfg["mean"]).reshape(1, 3, 1, 1).to(DEVICE, dtype)
            std = torch.tensor(cfg["std"]).reshape(1, 3, 1, 1).to(DEVICE, dtype)
        tmp = file.with_suffix(".partial")
        features = np.lib.format.open_memmap(
            tmp, "w+", np.float16, (len(paths), 1024, GRID, GRID)
        )
        for i in range(0, len(paths), 6):
            imgs = []
            for p in paths[i : i + 6]:
                with Image.open(p) as im:
                    imgs.append(
                        np.asarray(
                            im.convert("RGB").resize(
                                (SIZE, SIZE), Image.Resampling.BICUBIC
                            )
                        )
                    )
            batch = (
                torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(DEVICE, dtype)
                / 255
            )
            tokens = model.forward_features((batch - mean) / std)[
                :, model.num_prefix_tokens :
            ]
            batch_features = (
                tokens.transpose(1, 2)
                .reshape(-1, 1024, GRID, GRID)
                .to(torch.float16)
                .cpu()
                .numpy()
            )
            if not np.isfinite(batch_features).all():
                raise ValueError(f"Nonfinite DINO features in {name}, batch {i}")
            features[i : i + len(imgs)] = batch_features
            if i % 120 == 0:
                print(name, i, "/", len(paths), flush=True)
        del features
        tmp.replace(file)


def features(name, paths):
    digest = hashlib.sha256(
        "\n".join(str(p.relative_to(ROOT)) for p in paths).encode()
    ).hexdigest()[:10]
    return np.load(OUT / f"{name}_stable_{SIZE}_{digest}.npy", mmap_mode="r")


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1024, 160, 1),
            nn.GroupNorm(10, 160),
            nn.GELU(),
            nn.Conv2d(160, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Dropout2d(0.12),
            nn.Conv2d(128, len(IDS), 1),
        )

    def forward(self, x):
        return self.layers(x)


def up(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def rle(m):
    flat = m.T.ravel()
    edges = np.flatnonzero(np.diff(flat, prepend=False, append=False))
    edges[1::2] -= edges[::2]
    edges[::2] += 1
    return " ".join(map(str, edges)) if edges.size else "-"


def main():
    np.random.seed(42)
    torch.manual_seed(42)
    tr, va = select()
    te = sorted((ROOT / "test").rglob("*.jpg"))
    groups = [("train", tr), ("valid", va), ("test", te)]
    extract(groups)
    x, v = features("train", tr), features("valid", va)
    train_decoder([x], tr, v, va, OUT / "decoder.pt")


def train_decoder(blocks, tr, v, va, checkpoint):
    np.random.seed(42)
    samples = [row for block in blocks for row in block]
    if len(samples) != len(tr):
        raise ValueError("Feature and training path counts differ")
    y = np.stack([mask(p, SIDE) for p in tr])
    vy = np.stack([mask(p, SIDE) for p in va])
    freq = np.bincount(y[y < 255], minlength=len(IDS))
    weights = torch.tensor(
        (freq.max() / freq.clip(1)) ** 0.20, device=DEVICE, dtype=torch.float32
    )
    torch.manual_seed(42)
    model = Decoder().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006)
    best = -1
    for epoch in range(14):
        model.train()
        order = np.random.permutation(len(samples))
        for i in range(0, len(order), 24):
            ids = order[i : i + 24]
            xb = torch.tensor(
                np.stack([samples[j] for j in ids]), device=DEVICE, dtype=torch.float32
            )
            labels = torch.tensor(y[ids], device=DEVICE, dtype=torch.long)
            if np.random.rand() < 0.5:
                xb, labels = xb.flip([-1]), labels.flip([-1])
            opt.zero_grad()
            logits = up(model(xb), (SIDE, SIDE))
            loss = F.cross_entropy(logits, labels, weights, ignore_index=255)
            loss.backward()
            opt.step()
        model.eval()
        cm = np.zeros((len(IDS), len(IDS)), dtype="int64")
        with torch.no_grad():
            for i in range(0, len(v), 24):
                logits = model(
                    torch.tensor(v[i : i + 24], device=DEVICE, dtype=torch.float32)
                )
                pred = up(logits, (SIDE, SIDE)).argmax(1).cpu().numpy()
                truth = vy[i : i + 24]
                valid = truth < len(IDS)
                cm += np.bincount(
                    truth[valid].astype(int) * len(IDS) + pred[valid],
                    minlength=len(IDS) ** 2,
                ).reshape(cm.shape)
        union = cm.sum(0) + cm.sum(1) - cm.diagonal()
        ious = np.divide(
            cm.diagonal(), union, out=np.full(len(IDS), np.nan), where=union > 0
        )
        score = np.nanmean(ious[1:])
        print("epoch", epoch + 1, "val foreground mIoU", round(score, 4), flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), checkpoint)
        if epoch in (6, 10):
            for g in opt.param_groups:
                g["lr"] *= 0.4
    print("best validation", best, flush=True)


if __name__ == "__main__":
    main()
