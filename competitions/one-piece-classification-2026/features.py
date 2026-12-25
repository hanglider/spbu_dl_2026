import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from train_strong import ROOT, log, read_data

warnings.filterwarnings('ignore', message='Palette images with Transparency')

BACKBONES = {
    'clip_l14_336_openai': ('vit_large_patch14_clip_336.openai', None),
    'clip_l14_dfn2b': ('vit_large_patch14_clip_224.dfn2b', None),
    'clip_h14_dfn5b': ('vit_huge_patch14_clip_224.dfn5b', None),
    'clip_b16_openai': ('vit_base_patch16_clip_224.openai', None),
    'eva02_l14_clip_336': ('eva02_large_patch14_clip_336.merged2b', None),
    'pe_core_l14_336': ('vit_pe_core_large_patch14_336.fb', None),
    'dinov3_l16': ('vit_large_patch16_dinov3.lvd1689m', 256),
    'convnext_l_clip_320': ('convnext_large_mlp.clip_laion2b_ft_soup_320', None),
}


def to_rgb(raw):
    im = ImageOps.exif_transpose(raw)
    if im.mode in ('P', 'LA', 'PA') or (im.mode == 'RGBA') or 'transparency' in im.info:
        im = im.convert('RGBA')
        background = Image.new('RGBA', im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(background, im)
    return im.convert('RGB')


class Pad:

    def __init__(self, fill):
        self.fill = tuple(int(round(255*v)) for v in fill)

    def __call__(self, im):
        side = max(im.size)
        canvas = Image.new('RGB', (side, side), self.fill)
        canvas.paste(im, ((side-im.width)//2, (side-im.height)//2))
        return canvas


def make_transform(size, mean, std, view):
    bicubic = T.InterpolationMode.BICUBIC
    if view == 'squash':
        ops = [T.Resize((size, size), interpolation=bicubic)]
    elif view == 'pad':
        ops = [Pad(mean), T.Resize((size, size), interpolation=bicubic)]
    elif view == 'crop':
        ops = [T.Resize(size, interpolation=bicubic), T.CenterCrop(size)]
    else:
        raise ValueError(view)
    return T.Compose(ops + [T.ToTensor(), T.Normalize(mean, std)])


class Pictures(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as raw:
            return self.transform(to_rgb(raw))


def pick_device(name):
    if name != 'auto':
        return name
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


@torch.inference_mode()
def embed(model, paths, transform, args, tag=''):
    batches = DataLoader(Pictures(paths, transform), batch_size=args.batch_size,
                         num_workers=args.workers)
    amp = torch.autocast(args.device, dtype=torch.float16, enabled=args.amp and args.device in ('cuda', 'mps'))
    plain, flipped, start = [], [], time.monotonic()
    for i, x in enumerate(batches):
        x = x.to(args.device)
        with amp:
            plain.append(model(x).float().cpu().numpy())
            flipped.append(model(x.flip(-1)).float().cpu().numpy())
        if i % 20 == 19:
            done = (i+1)*args.batch_size
            log(f'{tag}: {done}/{len(paths)} images, {done/(time.monotonic()-start):.1f} img/s')
        if args.limit and i+1 >= args.limit:
            break
    return np.concatenate(plain), np.concatenate(flipped)


def main():
    import timm
    from timm.data import resolve_model_data_config
    parser = argparse.ArgumentParser()
    parser.add_argument('--backbones', nargs='+', required=True, choices=sorted(BACKBONES))
    parser.add_argument('--views', nargs='+', default=['squash'], choices=['squash', 'pad', 'crop'])
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--output', default='artifacts/features')
    parser.add_argument('--amp', action='store_true', help='half-precision autocast (faster on GPU)')
    parser.add_argument('--limit', type=int, default=0, help='benchmark: stop after this many batches, save nothing')
    args = parser.parse_args()
    args.device = pick_device(args.device)
    output = ROOT/args.output
    output.mkdir(parents=True, exist_ok=True)
    frame, sample, paths, test_paths, hashes, tr, va = read_data()
    for tag in args.backbones:
        name, size = BACKBONES[tag]
        todo = [v for v in args.views if not (output/f'{tag}__{v}.npz').exists()]
        if not todo:
            log(f'{tag}: cached')
            continue
        extra = {'img_size': size} if size else {}
        try:
            model = timm.create_model(name, pretrained=True, num_classes=0, **extra).eval().to(args.device)
        except Exception as error:
            log(f'{tag}: SKIPPED, cannot load weights: {error!r}')
            continue
        config = resolve_model_data_config(model)
        size = size or config['input_size'][-1]
        for view in todo:
            start = time.monotonic()
            transform = make_transform(size, config['mean'], config['std'], view)
            train, train_flip = embed(model, paths, transform, args, f'{tag}/{view}/train')
            if args.limit:
                continue
            test, test_flip = embed(model, test_paths, transform, args, f'{tag}/{view}/test')
            tmp = output/f'{tag}__{view}.tmp.npz'
            np.savez(tmp, train=train.astype(np.float16), train_flip=train_flip.astype(np.float16),
                     test=test.astype(np.float16), test_flip=test_flip.astype(np.float16))
            tmp.replace(output/f'{tag}__{view}.npz')
            log(f'{tag}/{view}: size={size}, dim={train.shape[1]}, {time.monotonic()-start:.0f}s')
        del model
        if args.device == 'mps':
            torch.mps.empty_cache()


if __name__ == '__main__':
    main()
