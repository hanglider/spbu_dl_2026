import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

import train_strong as pipeline


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Linear(4, 18)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))

    def get_classifier(self):
        return self.classifier


class PipelineTest(unittest.TestCase):
    def test_training_checkpoints_and_ensemble_submission(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for i in range(54):
                path = root/f'{i}.png'
                Image.new('RGB', (32, 32), (i*4, 100, 200)).save(path)
                paths.append(path)
            labels = np.arange(54)%18
            tr, va = np.arange(36), np.arange(36, 54)
            args = argparse.Namespace(seed=42, device='cpu', size=32, batch_size=6,
                                      workers=0, epochs=2, patience=3, lr=3e-5)
            factory = lambda *a, **kw: (TinyModel(), {'mean':(.5,)*3, 'std':(.5,)*3})
            sample = pd.DataFrame({'id':['c','a','b'], 'label':[0,0,0]})
            original = b'id,label\nkeep,1\n'
            (root/'submission.csv').write_bytes(original)
            with patch.object(pipeline,'ROOT',root), patch.object(pipeline,'make_model',factory):
                reports = [pipeline.run_model(name,1,args,paths,paths[:3],labels,tr,va,root)
                           for name in ['fake_one','fake_two']]
                pipeline.ensemble(reports,root,sample,labels[va])
            result = pd.read_csv(root/'submission_strong.csv')
            self.assertEqual(result.id.tolist(), sample.id.tolist())
            self.assertTrue(result.label.between(0,17).all())
            self.assertEqual((root/'submission.csv').read_bytes(), original)
            self.assertEqual(len(json.loads((root/'summary.json').read_text())['ensemble_weights']),2)
            for report in reports:
                self.assertTrue((root/report['model']/report['inference_checkpoint']).is_file())
                self.assertTrue(report['full_training_completed'])
                self.assertEqual(np.load(root/report['model']/'test_probs.npy').shape,(3,18))


if __name__ == '__main__':
    unittest.main()
