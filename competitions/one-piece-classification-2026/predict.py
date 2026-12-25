import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from solution import ROOT, SmallNet, Images, load_images, predict


def main():
    torch.set_num_threads(4)
    config = json.loads((ROOT/'artifacts'/'metrics.json').read_text())['config']
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = SmallNet().to(device)
    model.load_state_dict(torch.load(ROOT/'artifacts'/'model.pt', map_location=device, weights_only=True))
    sample = pd.read_csv(ROOT/'sample_submission.csv')
    paths = {p.stem:p for p in (ROOT/'splitted'/'test').iterdir() if p.is_file() and not p.name.startswith('.')}
    assert sample.id.is_unique and set(paths) == set(sample.id)
    images, _ = load_images([paths[i] for i in sample.id])
    loader = DataLoader(Images(images, np.zeros(len(images)), config['size']), batch_size=config['batch_size'])
    sample['label'] = predict(model, loader, device).argmax(1)
    sample.to_csv(ROOT/'submission.csv', index=False)
    print(f'Saved {len(sample)} predictions to submission.csv')


if __name__ == '__main__':
    main()
