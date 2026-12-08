"""Fit one manuscript member from its checksum-verified frozen AE latents."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import training
from .training import predict, read, sha, write
from .data import make_data

HERE = Path(__file__).resolve().parent
LABELS = HERE.parent / 'evaluation/data/figure2_predictions.csv'


def dataset(recipe, split, fold, ae, part, bank, labels, normalizer=None):
    training = split['train'] if part == 'inner' else split['refit']
    names = training + split['validation'] if part == 'inner' else split[part]
    filename = 'refit/test_latents.npy' if part == 'test' else f'{part}/latents.npy'
    relative = f'fold{fold}/seed{ae}/{filename}'
    path = bank / relative
    if sha(path) != recipe['latent_sha256'][relative]:
        raise ValueError(f'Latents do not match the released recipe: {relative}')
    x = np.load(path, mmap_mode='r').reshape(len(names), 10, 2, recipe['frames_per_run'], 8)
    temps = recipe['temperatures']
    y = np.array([[labels[name, t] for t in temps] for name in names])
    # Frame energy is already encoded by the AE. The extra tensor arguments
    # preserve the archived trainer interface and do not provide model features.
    d = make_data(x, np.zeros(x.shape[:-1], np.float32), np.ones((*x.shape[:3], 2), np.float32),
                  y, 0 if part == 'test' else len(training), temps, None, normalizer)
    d['summary_descriptors'] = np.zeros((len(names), len(temps), 1), np.float32)
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--latents', type=Path, required=True, help='Directory containing fold0/seed0/inner/latents.npy and sibling partitions')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fold', type=int, choices=range(8), required=True)
    parser.add_argument('--ae-seed', type=int, choices=range(3), required=True)
    parser.add_argument('--head-seed', type=int, choices=range(3), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    recipe = read(HERE / 'recipe.json')
    with LABELS.open() as f:
        labels = {(row['mutant'], int(row['temperature_K'])): float(row['reference']) for row in csv.DictReader(f)}
    split = recipe['splits'][args.fold]
    config = recipe['recipes'][args.fold]
    def load(part, normalizer=None):
        return dataset(recipe, split, args.fold, args.ae_seed, part, args.latents, labels, normalizer)
    d = load('inner')
    _, epochs, history = training.fit(d, config, args.head_seed, maxepochs=recipe['max_epochs'], patience=recipe['patience'])
    del d
    d = load('refit')
    model, _, _ = training.fit(d, config, args.head_seed, fixed=epochs)
    norm = d['normalizer']
    del d
    out = args.output / f'fold{args.fold}/ae{args.ae_seed}/head{args.head_seed}'
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), config=config), out/'model.pt')
    write(out/'refit.json', dict(epochs=epochs, history=history, names=split['refit'],
          normalizer={k: v.tolist() if isinstance(v,np.ndarray) else v for k,v in norm.items()}))
    d = load('test', norm)
    predictions = predict(model, d, np.arange(len(split['test'])))
    np.savez_compressed(out/'test.npz', mutants=split['test'], truth=d['truth'], prediction=predictions)


if __name__ == '__main__':
    main()
