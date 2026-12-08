"""Fit one trajectory predictor. Splits, sweeps and HPC live outside this module."""
import copy
import numpy as np
import torch
from torch import nn
import hashlib
import json
from pathlib import Path
from .model import MomentPredictor
from .data import sample_training


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


@torch.no_grad()
def predict(model, data, mutant_ids):
    """Evaluate the predictor on every frame from both starts."""
    model.eval()
    frames = np.clip((data['latents'][mutant_ids] - data['mu']) / data['sd'], -10., 10.)
    y = model(torch.from_numpy(frames), data['query_t'][None].expand(len(mutant_ids), -1),
              summary_descriptors=torch.from_numpy(data['summary_descriptors'][mutant_ids]))
    return y.numpy() * data['scale'] + data['baseline']


def training_batch(data, mutant_ids, frames, rng):
    """Sample aligned frames and assemble the model's named inputs."""
    x, u, counts, *scores = sample_training(data, mutant_ids, frames, rng)
    descriptors = data.get('summary_descriptors')
    return dict(latents=torch.as_tensor(x),
                query_t=data['query_t'][None].expand(len(mutant_ids), -1),
                energies=torch.as_tensor(u), counts=torch.as_tensor(counts),
                hlda_projection=torch.as_tensor(scores[0]) if scores else None,
                summary_descriptors=None if descriptors is None else torch.as_tensor(descriptors[mutant_ids]))


def train_step(model, optimizer, batch, target, epoch):
    """One ordinary PyTorch gradient update, with the existing gradient clip."""
    prediction = model(**batch)
    loss = (prediction - target).square().mean()
    if not torch.isfinite(loss):
        raise FloatingPointError(f'Non-finite head training loss at epoch {epoch}')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 5.)
    optimizer.step()
    return loss


def fit(d, c, init, fixed=None, maxepochs=2000, patience=350):
    """Train with validation raw MSE checkpoints every 25 epochs."""
    if int(d['ntrain']) < 1:
        raise ValueError('Head training requires at least one training mutant')
    if fixed is None and int(d['ntrain']) >= len(d['truth']):
        raise ValueError('Validation MSE selection requires validation mutants')
    torch.manual_seed(init)
    rng = np.random.default_rng(init + 1000)
    latent_dim = int(d['latents'].shape[-1])
    if 'latent_dim' in c and int(c['latent_dim']) != latent_dim:
        raise ValueError(f"Config latent_dim={c['latent_dim']} does not match data width {latent_dim}")
    if c.get('energy_mode', d['energy_mode']) != d['energy_mode']:
        raise ValueError('Config energy_mode does not match data preprocessing mode')
    config = dict(c, latent_dim=latent_dim, energy_mode=d['energy_mode'])
    model = MomentPredictor(config, d['source_t'])
    opt = torch.optim.AdamW(model.parameters(), lr=c['lr'], weight_decay=c['weight_decay'])
    best, best_epoch, best_state, history = float('inf'), 0, None, []
    epochs = int(maxepochs if fixed is None else fixed)
    train_ids = np.arange(d['ntrain'])
    y = torch.as_tensor((d['truth'][:d['ntrain']] - d['baseline']) / d['scale'], dtype=torch.float32)
    for epoch in range(1, epochs + 1):
        model.train()
        batch = training_batch(d, train_ids, c['frames'], rng)
        loss = train_step(model, opt, batch, y, epoch)
        if fixed is None and (epoch == 1 or epoch % 25 == 0 or epoch == epochs):
            valid_ids = np.arange(d['ntrain'], len(d['truth']))
            prediction = predict(model, d, valid_ids)
            mse = float(np.square(prediction - d['truth'][valid_ids]).mean())
            if not np.isfinite(mse):
                raise FloatingPointError('Non-finite validation MSE')
            history.append(dict(epoch=epoch, validation_mse=mse,
                                sampled_train_mse=float(loss.detach())))
            if mse < best - 1e-7:
                best, best_epoch = mse, epoch
                best_state = copy.deepcopy(model.state_dict())
            if epoch - best_epoch >= patience:
                break
    if fixed is None:
        if best_state is None:
            raise RuntimeError('No validation checkpoint selected')
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs
    return model, best_epoch, history
