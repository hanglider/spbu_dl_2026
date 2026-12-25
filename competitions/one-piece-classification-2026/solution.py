import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parent


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.layers(x) + self.skip(x))


class SmallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 3, 2, 1, bias=False), nn.BatchNorm2d(24), nn.SiLU(),
            Block(24, 32), Block(32, 64, 2), Block(64, 112, 2), Block(112, 160, 2),
            nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(.25), nn.Linear(160, 18))

    def forward(self, x):
        return self.head(self.features(x))


class Images(Dataset):
    def __init__(self, images, labels, size, augment=False):
        self.images, self.labels = images, labels
        self.transform = T.Compose([
            T.RandomResizedCrop(size, scale=(.7, 1.), ratio=(.85, 1.18)),
            T.RandomHorizontalFlip(), T.RandomRotation(10),
            T.ColorJitter(.12, .12, .12, .025),
            T.ToTensor(), T.Normalize([.5]*3, [.5]*3),
            T.RandomErasing(p=.12, scale=(.02,.1))
        ] if augment else [T.Resize((size, size)), T.ToTensor(), T.Normalize([.5]*3, [.5]*3)])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), int(self.labels[i])


def load_images(paths):
    images, hashes = [], []
    for path in paths:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            hashes.append(hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest())
            im.thumbnail((192, 192))
            images.append(im.copy())
    return images, hashes


@torch.inference_mode()
def predict(model, loader, device, tta=True):
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device)
        p = model(x).softmax(1)
        if tta:
            p = (p + model(x.flip(-1)).softmax(1)) / 2
        out.append(p.cpu().numpy())
    return np.concatenate(out)


def fit(images, labels, indices, val_loader, args, device, epochs, tag):
    seed_all(args.seed)
    model = SmallNet().to(device)
    loader = DataLoader(Images([images[i] for i in indices], labels[indices], args.size, True),
                        batch_size=args.batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=.05)
    best, best_epoch, state, history = -1, 0, None, []
    for epoch in range(epochs):
        start = time.time()
        model.train()
        losses = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        record = dict(epoch=epoch+1, loss=float(np.mean(losses)))
        if val_loader is not None:
            probs = predict(model, val_loader, device)
            truth = val_loader.dataset.labels
            score = f1_score(truth, probs.argmax(1), average='macro')
            record.update(macro_f1=score, accuracy=accuracy_score(truth, probs.argmax(1)))
            if score > best:
                best, best_epoch = score, epoch+1
                state = copy.deepcopy({k:v.cpu() for k,v in model.state_dict().items()})
                torch.save(state, ROOT / 'artifacts' / 'validation_best.pt')
                np.save(ROOT / 'artifacts' / 'validation_probs.npy', probs)
        record['seconds'] = round(time.time()-start, 1)
        history.append(record)
        print(tag, json.dumps(record), flush=True)
        (ROOT/'artifacts'/f'{tag}_history.json').write_text(json.dumps(history, indent=2))
    if state is not None:
        model.load_state_dict(state)
    return model, best_epoch, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=45)
    ap.add_argument('--size', type=int, default=96)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--final-only', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    seed_all(args.seed)
    (ROOT/'artifacts').mkdir(exist_ok=True)
    train = pd.read_csv(ROOT/'train_annotations.csv')
    sample_path = ROOT/'sample_submission.csv'
    if not sample_path.exists():
        sample_path.write_bytes((ROOT/'submission.csv').read_bytes())
    sample = pd.read_csv(sample_path)
    assert list(sample.columns) == ['id', 'label'] and sample.id.is_unique
    labels = train.label.to_numpy()
    mapping = json.loads((ROOT/'labels.json').read_text())
    assert all(mapping[str(r.label)] == r['class'] for _, r in train.iterrows())
    paths = [ROOT/'splitted'/p.replace('\\','/') for p in train.image_path]
    images, hashes = load_images(paths)
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed)
    tr, va = next(splitter.split(np.zeros(len(labels)), labels, groups=hashes))
    assert not set(np.array(hashes)[tr]) & set(np.array(hashes)[va])
    pd.DataFrame({'id':train.id, 'fold':np.where(np.isin(np.arange(len(labels)),va),'validation','train'),
                  'sha256':hashes}).to_csv(ROOT/'artifacts'/'split.csv', index=False)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    print('Device:', device, 'Parameters:', sum(p.numel() for p in SmallNet().parameters()),
          'Train/validation:', len(tr),len(va), 'Duplicate images:',len(hashes)-len(set(hashes)), flush=True)
    val_loader = DataLoader(Images([images[i] for i in va], labels[va], args.size), batch_size=args.batch_size)
    if not args.final_only:
        model, best_epoch, history = fit(images, labels, tr, val_loader, args, device, args.epochs, 'validation')
        probs = predict(model, val_loader, device)
        pred = probs.argmax(1)
        metrics = dict(macro_f1=f1_score(labels[va],pred,average='macro'),
                       weighted_f1=f1_score(labels[va],pred,average='weighted'),
                       micro_f1=f1_score(labels[va],pred,average='micro'),
                       accuracy=accuracy_score(labels[va],pred), best_epoch=best_epoch,
                       config=vars(args), parameters=sum(p.numel() for p in model.parameters()),
                       classification_report=classification_report(labels[va], pred, output_dict=True, zero_division=0))
        (ROOT/'artifacts'/'metrics.json').write_text(json.dumps(metrics,indent=2))
    else:
        metrics = json.loads((ROOT/'artifacts'/'metrics.json').read_text())
        best_epoch = metrics['best_epoch']
    model, _, _ = fit(images, labels, np.arange(len(labels)), None, args, device, best_epoch, 'final')
    weights = ROOT/'artifacts'/'model.pt'
    torch.save({k:v.cpu() for k,v in model.state_dict().items()}, weights)
    assert weights.stat().st_size < 5_000_000, 'Weights exceed 5 MB'
    test_files = {p.stem:p for p in (ROOT/'splitted'/'test').iterdir() if p.is_file() and not p.name.startswith('.')}
    assert set(sample.id) == set(test_files), 'Test ID mismatch'
    test_images, _ = load_images([test_files[i] for i in sample.id])
    loader = DataLoader(Images(test_images, np.zeros(len(sample)), args.size), batch_size=args.batch_size)
    probs = predict(model, loader, device)
    np.save(ROOT/'artifacts'/'test_probs.npy', probs)
    sample['label'] = probs.argmax(1).astype(int)
    assert sample.label.between(0,17).all() and not sample.isna().any().any()
    sample.to_csv(ROOT/'submission.csv',index=False)
    print('SAVED submission.csv',len(sample),'rows; weights:',weights.stat().st_size, 'bytes',flush=True)


if __name__ == '__main__':
    main()
