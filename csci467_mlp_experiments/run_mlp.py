"""Compare digit MLPs on development data, then evaluate a frozen selection."""
import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'dataset_467'
RAW = HERE / 'raw'
SEEDS = (42, 43, 44)
VARIANTS = {
    'baseline': (False, 0.0, 0),
    'augmentation': (True, 0.0, 0),
    'dropout': (False, 0.10, 0),
    'augmentation_dropout': (True, 0.10, 0),
    'raw_pixels': (False, 0.0, 32),
    'raw_pixels_augmentation': (True, 0.0, 32),
}
REGULARIZATION = {'optdigits': 1e-4, 'pendigits': 1e-5}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
WRITERS = np.sort(np.random.default_rng(42).choice(np.arange(1, 31), 6, replace=False))

def official(dataset, split):
    return np.loadtxt(next(DATA.rglob(f'{dataset}.{split}')), delimiter=',', dtype=np.int64)

def raw_pixels(split):
    raw_path = RAW / f'optdigits-orig.{split}'
    if raw_path.exists():
        lines = raw_path.read_text().splitlines()
    else:
        if __package__:
            from .uncompress import decompress
        else:
            from uncompress import decompress
        archive = next(DATA.rglob(f'optdigits-orig.{split}.Z'))
        lines = decompress(archive.read_bytes()).decode('ascii').splitlines()
    payload = lines[next(i for i, s in enumerate(lines) if re.fullmatch('[01]{32}', s.strip())):]
    assert len(payload) % 33 == 0
    x = np.array([[int(c) for line in payload[i:i+32] for c in line.strip()]
                  for i in range(0, len(payload), 33)], dtype=np.float32)
    y = np.array([int(s) for s in payload[32::33]])
    assert x.shape == (len(y), 1024)
    return x, y

def opt_raw(alldata, split):
    sources = ('tra', 'cv', 'wdep') if split == 'tra' else ('windep',)
    pairs = [raw_pixels(name) for name in sources]
    x, y = (np.concatenate(parts) for parts in zip(*pairs))
    block_counts = x.reshape(-1, 8, 4, 8, 4).sum(axis=(2, 4)).reshape(-1, 64)
    assert np.array_equal(y, alldata[:, -1])
    assert np.array_equal(block_counts, alldata[:, :-1])
    return x, y

def dataset_arrays(dataset, size, split):
    data = official(dataset, split)
    if size == 32:
        return opt_raw(data, split)
    divisor = 16 if dataset == 'optdigits' else 100
    return data[:, :-1].astype(np.float32) / divisor, data[:, -1]

def development_indices(dataset):
    data = official(dataset, 'tra')
    if dataset == 'optdigits':
        return np.arange(1934), np.arange(1934, 2880)
    comments = re.findall(r'^\.COMMENT\s+(\d+)\s+(\d+)\s+(\d+)\s*$',
                          (RAW / 'pendigits-orig.tra').read_text(), re.M)
    metadata = np.array(comments, dtype=np.int64)
    assert np.array_equal(metadata[:, 0], data[:, -1])
    assert len(np.unique(metadata[:, 1])) == 30
    held_out = np.isin(metadata[:, 1], WRITERS)
    return np.flatnonzero(~held_out), np.flatnonzero(held_out)

def tensors(x, y):
    return torch.as_tensor(x, device=DEVICE), torch.as_tensor(y, device=DEVICE)

def perturb(x, size):
    def uniform():
        return torch.rand(len(x), device=x.device) * 2 - 1
    active = torch.rand(len(x), device=x.device) < .5
    if size:
        angle = uniform() * active * math.radians(8)
        dx = uniform() * active * .10
        dy = uniform() * active * .10
        c, s = angle.cos(), angle.sin()
        matrix = torch.stack((c, -s, dx, s, c, dy), dim=1).reshape(-1, 2, 3)
        images = x.reshape(-1, 1, size, size)
        grid = F.affine_grid(matrix, images.shape, align_corners=False)
        return F.grid_sample(images, grid, align_corners=False).flatten(1)
    points = x.reshape(-1, 8, 2)
    center = points.mean(dim=1, keepdim=True)
    angle = uniform() * active * math.radians(8)
    c, s = angle.cos(), angle.sin()
    matrix = torch.stack((c, -s, s, c), dim=1).reshape(-1, 2, 2)
    scale = 1 + uniform() * active * .08
    return ((points - center).bmm(matrix) * scale[:, None, None] + center).flatten(1)

def make_model(features, dropout):
    layers = [nn.Linear(features, 128), nn.ReLU()]
    if dropout:
        layers.append(nn.Dropout(dropout))
    layers.extend([nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10)])
    return nn.Sequential(*layers).to(DEVICE)

@torch.no_grad()
def metrics(model, x, y):
    model.eval()
    logits = model(x)
    prediction = logits.argmax(1)
    return F.cross_entropy(logits, y).item(), prediction.eq(y).float().mean().item()

def fit(dataset, variant, seed, inputs, epochs, dev=None):
    augment, dropout, size = VARIANTS[variant]
    if dataset == 'optdigits' and not size:
        size = 8
    torch.manual_seed(seed)
    x, y = inputs
    model = make_model(x.shape[1], dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    weights = [param for param in model.parameters() if param.ndim == 2]
    penalty = REGULARIZATION[dataset]
    best = (float('inf'), None, None)
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(perturb(x, size) if augment else x)
        loss = F.cross_entropy(logits, y) + penalty * sum(w.square().sum() for w in weights)
        loss.backward()
        optimizer.step()
        if dev is not None and (epoch % 5 == 0 or epoch == epochs):
            dev_loss, dev_accuracy = metrics(model, *dev)
            if dev_loss < best[0]:
                best = (dev_loss, dev_accuracy, epoch)
    return model, best

def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline='') as file:
        return list(csv.DictReader(file))

def append(path, row):
    fresh = not path.exists()
    with path.open('a', newline='') as file:
        writer = csv.DictWriter(file, row.keys())
        if fresh:
            writer.writeheader()
        writer.writerow(row)
    print(row, flush=True)

def choose(rows):
    values = {}
    for row in rows:
        values.setdefault(row['variant'], []).append(float(row['accuracy']))
    assert all(len(values[variant]) == len(SEEDS) for variant in values)
    return max(values, key=lambda key: np.mean(values[key]))

def run(dataset, stage):
    paths = {key: HERE / f'{dataset}_{key}.csv' for key in ('dev', 'test')}
    variants = list(VARIANTS) if dataset == 'optdigits' else list(VARIANTS)[:4]
    rows = read_rows(paths['dev'])
    if stage == 'dev':
        t, v = development_indices(dataset)
        print(dataset, DEVICE, 'train/dev', len(t), len(v), 'PenDigits holdout', WRITERS, flush=True)
        for variant in variants:
            x, y = dataset_arrays(dataset, VARIANTS[variant][2], 'tra')
            train, dev = tensors(x[t],y[t]), tensors(x[v],y[v])
            for seed in SEEDS:
                if any(r['variant']==variant and int(r['seed'])==seed for r in rows):
                    continue
                _, (loss, acc, epoch) = fit(dataset, variant, seed, train, 1000, dev)
                append(paths['dev'], dict(variant=variant, seed=seed, epoch=epoch, loss=loss, accuracy=acc))
        return
    assert len(rows) == len(variants)*len(SEEDS)
    winner = choose(rows)
    print(dataset, 'frozen selection:', winner, flush=True)
    existing = read_rows(paths['test'])
    for variant in dict.fromkeys(['baseline', winner]):
        size = VARIANTS[variant][2]
        train = tensors(*dataset_arrays(dataset, size, 'tra'))
        test = tensors(*dataset_arrays(dataset, size, 'tes'))
        for row in rows:
            if row['variant'] != variant:
                continue
            seed, epoch = int(row['seed']), int(row['epoch'])
            if any(r['variant']==variant and int(r['seed'])==seed for r in existing):
                continue
            model, _ = fit(dataset, variant, seed, train, epoch)
            loss, acc = metrics(model, *test)
            append(paths['test'], dict(variant=variant, seed=seed, epoch=epoch, loss=loss, accuracy=acc))


def selected_cli(dataset, variant, *, seed, epochs):
    """Fit one frozen configuration and optionally evaluate or save it."""
    parser = argparse.ArgumentParser(description=f'Train the selected {dataset} MLP.')
    parser.add_argument('--evaluate', action='store_true', help='Report official test accuracy.')
    parser.add_argument('--output', type=Path, help='Save a checkpoint to this path.')
    args = parser.parse_args()

    torch.set_num_threads(2)
    size = VARIANTS[variant][2]
    train = tensors(*dataset_arrays(dataset, size, 'tra'))
    print(f'Training {dataset} ({variant}) on {len(train[1])} samples for {epochs} epochs.', flush=True)
    model, _ = fit(dataset, variant, seed, train, epochs)
    if args.evaluate:
        test = tensors(*dataset_arrays(dataset, size, 'tes'))
        loss, accuracy = metrics(model, *test)
        print(f'Official test accuracy: {accuracy:.2%} ({len(test[1])} examples), loss: {loss:.4f}.')
    if args.output:
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        torch.save(dict(dataset=dataset, variant=variant, seed=seed, epochs=epochs,
                        input_features=train[0].shape[1], state_dict=state), args.output)
        print(f'Saved model to {args.output.resolve()}.')

if __name__ == '__main__':
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=REGULARIZATION)
    parser.add_argument('stage', choices=('dev','test'))
    args = parser.parse_args()
    run(args.dataset, args.stage)

