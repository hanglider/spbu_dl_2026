import argparse
import json

import numpy as np
import pandas as pd

from probe import folds, scores
from train_strong import ROOT, log, read_data, save_json


def blend(logs, weights):
    z = sum(w*l for w, l in zip(weights, logs) if w)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def loss(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean())


def select(logs, y, rows, rounds):
    counts = np.zeros(len(logs))
    best = np.inf
    for _ in range(rounds):
        trial = []
        for k in range(len(logs)):
            counts[k] += 1
            trial.append(loss(blend([l[rows] for l in logs], counts/counts.sum()), y[rows]))
            counts[k] -= 1
        k = int(np.argmin(trial))
        if trial[k] >= best - 1e-5:
            break
        best = trial[k]
        counts[k] += 1
    return counts/counts.sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probes', default='artifacts/probes')
    parser.add_argument('--include', nargs='*', help='model names to consider; default is all')
    parser.add_argument('--exclude', nargs='*', default=[])
    parser.add_argument('--rounds', type=int, default=20)
    parser.add_argument('--submission', default='submission_best.csv')
    args = parser.parse_args()
    frame, sample, paths, test_paths, hashes, tr, va = read_data()
    y = frame.label.to_numpy()
    split = folds(y, hashes)
    names = sorted(p.name[:-len('__oof.npy')] for p in (ROOT/args.probes).glob('*__oof.npy'))
    names = [n for n in names if (not args.include or n in args.include) and n not in args.exclude]
    oof = [np.log(np.clip(np.load(ROOT/args.probes/f'{n}__oof.npy'), 1e-6, 1)) for n in names]
    test = [np.log(np.clip(np.load(ROOT/args.probes/f'{n}__test.npy'), 1e-6, 1)) for n in names]
    for n, l in sorted(zip(names, oof), key=lambda t: -scores(y, t[1])['macro_f1']):
        s = scores(y, l)
        log(f'{n:42s} cv macro-F1={s["macro_f1"]:.4f} acc={s["accuracy"]:.4f} logloss={loss(blend([l], [1]), y):.4f}')
    everything = np.arange(len(y))
    weights = select(oof, y, everything, args.rounds)
    chosen = blend(oof, weights)
    nested = np.zeros_like(chosen)
    for fit, held in split:
        nested[held] = blend([l[held] for l in oof], select(oof, y, fit, args.rounds))
    uniform = blend(oof, np.ones(len(names))/len(names))
    report = {'weights': {n: round(float(w), 4) for n, w in zip(names, weights) if w},
              'selected_in_sample': scores(y, chosen), 'selected_nested_cv': scores(y, nested),
              'uniform_all': scores(y, uniform), 'errors_nested': int((nested.argmax(1) != y).sum()), 'rows': len(y)}
    log(json.dumps(report, indent=1))
    result = sample.copy()
    probabilities = blend(test, weights)
    result['label'] = probabilities.argmax(1).astype(int)
    assert result.id.equals(sample.id) and result.label.between(0, 17).all() and not result.isna().any().any()
    np.save(ROOT/args.probes/'_blend_test.npy', probabilities)
    np.save(ROOT/args.probes/'_blend_oof_nested.npy', nested)
    tmp = ROOT/(args.submission+'.tmp')
    result.to_csv(tmp, index=False)
    tmp.replace(ROOT/args.submission)
    save_json(ROOT/args.probes/'_blend.json', report)
    log(f'SAVED {args.submission}')


if __name__ == '__main__':
    main()
