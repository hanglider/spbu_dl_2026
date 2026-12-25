import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from train_strong import ROOT, log, read_data, save_json

warnings.filterwarnings('ignore')


def unit(x):
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def folds(labels, hashes, k=5, seed=42):
    splitter = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels, hashes))


def fit_predict(train, train_flip, y, evaluate, evaluate_flip, c):
    model = LogisticRegression(C=c, max_iter=2000)
    model.fit(np.concatenate([train, train_flip]), np.concatenate([y, y]))
    return (model.predict_proba(evaluate) + model.predict_proba(evaluate_flip)) / 2


def scores(y, p):
    pred = p.argmax(1)
    return {'macro_f1': float(f1_score(y, pred, average='macro')),
            'accuracy': float(accuracy_score(y, pred))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', default='artifacts/features')
    parser.add_argument('--output', default='artifacts/probes')
    parser.add_argument('--only', nargs='*', help='feature file stems; default is all')
    parser.add_argument('--cs', nargs='+', type=float, default=[1, 3, 10, 30, 100])
    parser.add_argument('--concat', nargs='+', metavar='NAME',
                        help='output name followed by feature stems to concatenate into one probe')
    args = parser.parse_args()
    output = ROOT/args.output
    output.mkdir(parents=True, exist_ok=True)
    frame, sample, paths, test_paths, hashes, tr, va = read_data()
    y = frame.label.to_numpy()
    split = folds(y, hashes)
    assert np.array_equal(split[0][1], va)
    if args.concat:
        jobs = [(args.concat[0], [ROOT/args.features/f'{stem}.npz' for stem in args.concat[1:]])]
    else:
        jobs = [(f.stem, [f]) for f in sorted((ROOT/args.features).glob('*.npz'))
                if '.tmp' not in f.name and (not args.only or f.stem in args.only)]
    for name, files in jobs:
        if (output/f'{name}.json').exists():
            continue
        parts = [np.load(f) for f in files]
        train, train_flip, test, test_flip = (
            np.concatenate([unit(d[k]) for d in parts], 1) / np.sqrt(len(parts))
            for k in ('train', 'train_flip', 'test', 'test_flip'))
        best = None
        for c in args.cs:
            oof = np.zeros((len(y), 18), dtype=np.float32)
            for fit, held in split:
                oof[held] = fit_predict(train[fit], train_flip[fit], y[fit], train[held], train_flip[held], c)
            result = scores(y, oof)
            log(f'{name}: C={c:g} cv macro-F1={result["macro_f1"]:.4f} acc={result["accuracy"]:.4f} '
                f'holdout F1={scores(y[va], oof[va])["macro_f1"]:.4f}')
            if best is None or result['macro_f1'] > best[1]['macro_f1']:
                best = (c, result, oof)
        c, result, oof = best
        np.save(output/f'{name}__oof.npy', oof)
        np.save(output/f'{name}__test.npy',
                fit_predict(train, train_flip, y, test, test_flip, c).astype(np.float32))
        save_json(output/f'{name}.json', {'C': c, **result, 'holdout': scores(y[va], oof[va]),
                                          'features': [f.stem for f in files]})


if __name__ == '__main__':
    main()
