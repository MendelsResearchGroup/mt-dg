"""Normalize AE coordinates and sample frames within each trajectory."""
import numpy as np
import torch


def make_data(latents, truth, ntrain, temps, normalizer=None):
    if latents.ndim != 5 or latents.shape[2] != 2:
        raise ValueError('Expected [mutant, temperature, start, frame, coordinate] with two starts')
    if truth.shape != latents.shape[:2] or len(temps) != truth.shape[1]:
        raise ValueError('Label and trajectory dimensions must match')
    if not 0 <= ntrain <= len(truth) or (normalizer is None and ntrain == 0):
        raise ValueError('Invalid training count')
    if not np.isfinite(latents).all() or not np.isfinite(truth).all():
        raise ValueError('Inputs must be finite')
    if normalizer is None:
        frames = np.asarray(latents[:ntrain], dtype=np.float64).reshape(-1, latents.shape[-1])
        normalizer = dict(mu=frames.mean(0), sd=frames.std(0).clip(1e-6),
                          baseline=truth[:ntrain].mean(0), scale=truth[:ntrain].std(0).clip(1e-6))
    stats = {k: np.asarray(normalizer[k], dtype=np.float32) for k in ('mu', 'sd', 'baseline', 'scale')}
    grid = torch.as_tensor(temps, dtype=torch.float32)
    grid = (grid - grid.mean()) / grid.std(unbiased=False).clamp_min(1.)
    return dict(latents=latents, truth=truth, ntrain=ntrain, source_t=grid,
                query_t=grid, normalizer=stats, **stats)


def sample_training(data, mutant_ids, frames, rng):
    latents = data['latents']
    _, nt, starts, length, dim = latents.shape
    take = min(frames, length)
    sampled = np.empty((len(mutant_ids), nt, starts, take, dim), dtype=np.float32)
    for row, mutant in enumerate(mutant_ids):
        for temp in range(nt):
            for start in range(starts):
                indices = rng.choice(length, size=take, replace=False)
                sampled[row, temp, start] = latents[mutant, temp, start, indices]
    return np.clip((sampled - data['mu']) / data['sd'], -10., 10.)
