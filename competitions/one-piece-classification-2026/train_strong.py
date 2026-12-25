import argparse
import contextlib
import gc
import hashlib
import json
import math
import random
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parent
MODELS = ['convnext_base.fb_in22k_ft_in1k', 'tf_efficientnetv2_s.in21k_ft_in1k']


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def save_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def save_weights(path, model):
    tmp = path.with_suffix('.tmp')
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp)
    tmp.replace(path)


def read_data():
    frame = pd.read_csv(ROOT/'train_annotations.csv')
    sample = pd.read_csv(ROOT/'sample_submission.csv')
    mapping = json.loads((ROOT/'labels.json').read_text())
    assert all(mapping[str(r.label)] == r['class'] for _, r in frame.iterrows())
    assert frame.id.is_unique and sample.id.is_unique
    paths = [ROOT/'splitted'/p.replace('\\', '/') for p in frame.image_path]
    hashes = []
    for path in paths:
        with Image.open(path) as raw:
            im = ImageOps.exif_transpose(raw).convert('RGB')
            hashes.append(hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest())
    tr, va = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
        paths, frame.label, hashes))
    assert not set(np.array(hashes)[tr]) & set(np.array(hashes)[va])
    files = {p.stem: p for p in (ROOT/'splitted/test').iterdir() if not p.name.startswith('.')}
    assert set(files) == set(sample.id)
    return frame, sample, paths, [files[i] for i in sample.id], hashes, tr, va


class Pictures(Dataset):
    def __init__(self, paths, labels, size, config, augment=False):
        self.paths, self.labels = paths, labels
        ops = [T.RandomResizedCrop(size, scale=(.75, 1.), ratio=(.8, 1.25)),
               T.RandomHorizontalFlip(), T.RandomRotation(8), T.ColorJitter(.12, .12, .1, .02)] if augment else [
                   T.Resize((size, size))]
        self.transform = T.Compose(ops + [T.ToTensor(), T.Normalize(config['mean'], config['std'])])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as raw:
            im = ImageOps.exif_transpose(raw).convert('RGB')
            return self.transform(im), int(self.labels[i])


def loader(paths, labels, args, config, augment=False):
    return DataLoader(Pictures(paths, labels, args.size, config, augment),
                      batch_size=args.batch_size, shuffle=augment, num_workers=args.workers,
                      persistent_workers=args.workers > 0, pin_memory=args.device == 'cuda')


def make_model(name, pretrained):
    import timm
    from timm.data import resolve_model_data_config
    model = timm.create_model(name, pretrained=pretrained, num_classes=18, drop_rate=.2)
    return model, resolve_model_data_config(model)


def amp(device):
    return torch.autocast('cuda', dtype=torch.float16) if device == 'cuda' else contextlib.nullcontext()


@torch.inference_mode()
def probabilities(model, batches, device):
    model.eval()
    result = []
    for x, _ in batches:
        x = x.to(device)
        with amp(device):
            p = (model(x).float().softmax(1) + model(x.flip(-1)).float().softmax(1)) / 2
        result.append(p.cpu().numpy())
    return np.concatenate(result)


def fit(model, batches, args, epochs, deadline, directory, tag, val=None):
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    head = [p for p in model.parameters() if id(p) in head_ids]
    optimizer = torch.optim.AdamW([{'params': body, 'lr': args.lr},
                                  {'params': head, 'lr': args.lr*10}], weight_decay=.01)
    scaler = torch.amp.GradScaler('cuda', enabled=args.device == 'cuda')
    criterion = nn.CrossEntropyLoss(label_smoothing=.05)
    records, best, best_epoch = [], -1., 0
    checkpoint = directory/f'{tag}.pt'
    for epoch in range(epochs):
        estimate = max([r['seconds'] for r in records[-3:]], default=0)
        if records and time.monotonic()+estimate*1.1 > deadline:
            log(f'{tag}: time budget reached after {len(records)} epochs')
            break
        start = time.monotonic()
        warmup = epoch == 0
        for p in body:
            p.requires_grad_(not warmup)
        model.train()
        if warmup:
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        factor = .1 + .9 * (1+math.cos(math.pi*max(0,epoch-1)/max(1,epochs-2)))/2
        optimizer.param_groups[0]['lr'] = args.lr*factor
        optimizer.param_groups[1]['lr'] = (1e-3 if warmup else args.lr*10*factor)
        total, count, correct = 0., 0, 0
        for x, y in batches:
            x, y = x.to(args.device), y.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            with amp(args.device):
                logits = model(x)
                loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss; lower learning rate or disable mixed precision')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()*len(y)
            correct += (logits.argmax(1)==y).sum().item()
            count += len(y)
        record = {'epoch': epoch+1, 'loss': total/count, 'train_accuracy': correct/count}
        if val is not None:
            p = probabilities(model, val, args.device)
            truth = np.array(val.dataset.labels)
            score = f1_score(truth, p.argmax(1), average='macro')
            record.update(macro_f1=score, accuracy=accuracy_score(truth, p.argmax(1)))
            if score > best:
                best, best_epoch = float(score), epoch+1
                save_weights(checkpoint, model)
                np.save(directory/'val_probs.npy', p)
        else:
            save_weights(checkpoint, model)
        record['seconds'] = round(time.monotonic()-start, 2)
        records.append(record)
        save_json(directory/f'{tag}_history.json', records)
        log(f'{directory.name}/{tag}: {json.dumps(record)}')
        if val is not None and epoch+1-best_epoch >= args.patience:
            log('Validation early stopping')
            break
    return best_epoch, best, records


def run_model(name, minutes, args, paths, test_paths, labels, tr, va, output):
    directory = output/name
    directory.mkdir(exist_ok=True)
    seed(args.seed)
    log(f'Loading pretrained {name}; first run needs Internet')
    model, config = make_model(name, pretrained=True)
    model = model.to(args.device)
    start = time.monotonic()
    deadline = start+minutes*60
    train_loader = loader([paths[i] for i in tr], labels[tr], args, config, True)
    val_loader = loader([paths[i] for i in va], labels[va], args, config)
    best_epoch, best, history = fit(model, train_loader, args, args.epochs,
                                   start+minutes*60*.43, directory, 'validation', val_loader)
    del train_loader, val_loader, model
    gc.collect()
    if args.device == 'mps':
        torch.mps.empty_cache()
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    log(f'{name}: validation F1={best:.5f}, best epoch={best_epoch}; refitting on all data')
    seed(args.seed)
    model, _ = make_model(name, pretrained=True)
    model = model.to(args.device)
    all_loader = loader(paths, labels, args, config, True)
    _, _, final_history = fit(model, all_loader, args, best_epoch, deadline, directory, 'full')
    use_full = len(final_history) == best_epoch
    chosen = 'full.pt' if use_full else 'validation.pt'
    if not use_full:
        log(f'{name}: full fit incomplete; using best validation checkpoint for predictions')
    model.load_state_dict(torch.load(directory/chosen, map_location=args.device, weights_only=True))
    test_loader = loader(test_paths, np.zeros(len(test_paths)), args, config)
    p = probabilities(model, test_loader, args.device)
    np.save(directory/'test_probs.npy', p)
    report = {'model':name, 'macro_f1':best, 'best_epoch':best_epoch, 'inference_checkpoint':chosen,
              'full_training_completed':use_full, 'normalization':{'mean':config['mean'],'std':config['std']},
              'size':args.size, 'training_rows':len(labels) if use_full else len(tr)}
    save_json(directory/'report.json', report)
    del model, all_loader, test_loader
    gc.collect()
    if args.device == 'mps':
        torch.mps.empty_cache()
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    return report


def ensemble(reports, output, sample, truth):
    vp = [np.load(output/r['model']/'val_probs.npy') for r in reports]
    tp = [np.load(output/r['model']/'test_probs.npy') for r in reports]
    weights = [1.]
    score = f1_score(truth, vp[0].argmax(1), average='macro')
    if len(reports) == 2:
        candidates = [.5, 0., .25, .75, 1.]
        score = -1.
        for w in candidates:
            s = f1_score(truth, (w*vp[0]+(1-w)*vp[1]).argmax(1), average='macro')
            if s > score+1e-4:
                score, weights = float(s), [w, 1-w]
    prediction = sum(w*p for w,p in zip(weights,tp)).argmax(1)
    result = sample.copy()
    result['label'] = prediction.astype(int)
    assert len(result)==len(sample) and result.id.equals(sample.id)
    assert result.id.is_unique and not result.isna().any().any() and result.label.between(0,17).all()
    tmp = ROOT/'submission_strong.tmp'
    result.to_csv(tmp,index=False)
    tmp.replace(ROOT/'submission_strong.csv')
    info = {'models':reports, 'ensemble_weights':weights, 'selection_macro_f1':float(score),
            'note':'Same holdout selected epochs and ensemble weights; this is not an independent final score.',
            'rows':len(result), 'submission':str(ROOT/'submission_strong.csv')}
    save_json(output/'summary.json',info)
    log(f'SAVED submission_strong.csv; selection macro-F1={score:.5f}, weights={weights}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--minutes', type=float, default=120)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--size', type=int, default=224)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['auto','cpu','mps','cuda'], default='auto')
    parser.add_argument('--models', nargs='+', default=MODELS)
    parser.add_argument('--output', default='artifacts/strong')
    args = parser.parse_args()
    if len(args.models) not in (1,2) or args.minutes <= 0 or args.epochs < 2:
        parser.error('Choose 1 or 2 models, positive minutes, and at least 2 epochs')
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    torch.set_num_threads(args.threads)
    output = ROOT/args.output
    output.mkdir(parents=True, exist_ok=True)
    if (output/'config.json').exists():
        raise RuntimeError(f'{output} already contains a run. Choose --output artifacts/strong_v2')
    save_json(output/'config.json', vars(args))
    log(f'Device={args.device}; budget={args.minutes} min; models={args.models}')
    if args.device == 'cpu':
        log('WARNING: CPU only. Two hours may be insufficient; GPU/MPS is strongly recommended.')
    frame, sample, paths, test_paths, hashes, tr, va = read_data()
    pd.DataFrame({'id':frame.id,'sha256':hashes,'validation':np.isin(np.arange(len(frame)),va)}).to_csv(output/'split.csv',index=False)
    labels = frame.label.to_numpy()
    reports, errors = [], []
    shares = [1.] if len(args.models)==1 else [.55,.45]
    for name, share in zip(args.models, shares):
        try:
            report = run_model(name,args.minutes*share,args,paths,test_paths,labels,tr,va,output)
            reports.append(report)
            ensemble(reports,output,sample,labels[va])
        except Exception as error:
            traceback.print_exc()
            errors.append({'model':name,'error':str(error)})
            save_json(output/'errors.json',errors)
            gc.collect()
            if args.device == 'mps':
                torch.mps.empty_cache()
            if args.device == 'cuda':
                torch.cuda.empty_cache()
    if not reports:
        raise RuntimeError('No model completed; see errors.json and the log. No new submission was produced.')
    save_json(output/'DONE.json',{'status':'complete' if not errors else 'partial','models_completed':len(reports)})
    log('DONE. Read summary.json; original submission.csv has not been modified.')


if __name__ == '__main__':
    main()
