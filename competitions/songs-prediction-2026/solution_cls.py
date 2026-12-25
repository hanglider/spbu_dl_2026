from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DATA = Path(__file__).parent
SEED = 0
HIDDEN = [512, 256, 128]
DROPOUT = 0.6
LR = 3e-3
WEIGHT_DECAY = 0.1
BATCH_SIZE = 256
EPOCHS = 25
YEARS = np.arange(1922, 2012)
SIGMA = 2.0


def make_model(input_size: int) -> nn.Module:
    layers, d = [], input_size
    for h in HIDDEN:
        layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(DROPOUT)]
        d = h
    layers += [nn.Linear(d, len(YEARS))]
    return nn.Sequential(*layers)


def main() -> None:
    torch.manual_seed(SEED)

    x_train = pd.read_csv(DATA / "train_x.csv", index_col=0).values
    y_train = pd.read_csv(DATA / "train_y.csv", index_col=0)["year"].values
    test = pd.read_csv(DATA / "test_x.csv")
    x_test = test.drop(columns="id").values

    x_mean, x_std = x_train.mean(0), x_train.std(0)
    y_mean, y_std = y_train.mean(), y_train.std()
    x = torch.tensor((x_train - x_mean) / x_std, dtype=torch.float32)
    y = torch.tensor((y_train - y_mean) / y_std, dtype=torch.float32)
    xt = torch.tensor((x_test - x_mean) / x_std, dtype=torch.float32)
    centers = torch.tensor((YEARS - y_mean) / y_std, dtype=torch.float32)
    sigma = SIGMA / y_std

    model = make_model(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = EPOCHS * ((len(x) + BATCH_SIZE - 1) // BATCH_SIZE)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.2)

    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(x))
        for i in range(0, len(perm), BATCH_SIZE):
            b = perm[i : i + BATCH_SIZE]
            target = torch.softmax(-0.5 * ((centers[None] - y[b][:, None]) / sigma) ** 2, 1)
            loss = -(target * torch.log_softmax(model(x[b]), 1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

    model.eval()
    with torch.no_grad():
        pred = (torch.softmax(model(xt), 1) @ centers).numpy() * y_std + y_mean

    pd.DataFrame({"id": test["id"], "year": pred}).to_csv(DATA / "submission_cls.csv", index=False)


if __name__ == "__main__":
    main()
