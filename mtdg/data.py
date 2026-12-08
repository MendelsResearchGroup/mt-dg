"""Training-only trajectory normalization and aligned frame sampling."""
import numpy as np
import torch



def query_temperatures(temps):
    """Standardize the supplied temperature grid, identically for source and query."""
    temps = torch.as_tensor(temps, dtype=torch.float32)
    center = float(temps.mean())
    scale = float(temps.std(unbiased=False).clamp_min(1.))
    return (temps - center) / scale


def _validate_inputs(latents, energies, counts, truth, ntrain, temps, normalizer=None):
    if latents.ndim != 5:
        raise ValueError('latents must have shape [mutant,temp,start,frame,latent]')
    n, nt, ns, nf, _ = latents.shape
    if ns != 2:
        raise ValueError('Expected exactly two matched starts per mutant/temperature')
    if np.shape(energies) != (n, nt, ns, nf):
        raise ValueError('energies must have shape [mutant,temp,start,frame] matching latents')
    if np.shape(counts) != (n, nt, ns, 2):
        raise ValueError('counts must have shape [mutant,temp,start,2] (natoms, SOL count)')
    counts = np.asarray(counts)
    if np.any(counts[..., 0] <= 0) or np.any(counts[..., 1] < 0):
        raise ValueError('natoms must be positive and SOL counts nonnegative')
    if not np.allclose(counts[:, :, 0], counts[:, :, 1]):
        raise ValueError('The two starts must have matching atom and SOL counts')
    if np.shape(truth)[0] != n or np.shape(truth)[1] != len(temps) or nt != len(temps):
        raise ValueError('truth/temperature dimensions do not match latents')
    if int(ntrain) < (0 if normalizer is not None else 1) or int(ntrain) > n:
        raise ValueError('ntrain is outside the valid range for this normalization mode')
    if not all(np.isfinite(np.asarray(x)).all() for x in (latents, energies, counts, truth)):
        raise ValueError('Inputs must be finite')


def make_data(latents, energies, counts, truth, ntrain, temps, mode, normalizer=None, hlda_projection=None, target_scaling='per_temperature'):
    """Prepare train-only normalization while retaining raw energy/count arrays.

    Energy scaling is per temperature, estimated over training mutants, starts,
    and frames.  ``per_atom`` divides potential by natom before estimating it.
    """
    if mode is not None:
        raise ValueError(f'Unknown energy mode {mode!r}')
    _validate_inputs(latents, energies, counts, truth, ntrain, temps, normalizer)
    if hlda_projection is not None:
        hlda_projection = np.asarray(hlda_projection, dtype=np.float32)
        if hlda_projection.shape != np.shape(energies) or not np.isfinite(hlda_projection).all():
            raise ValueError("HLDA projections must be finite and aligned with frame energies")
    latents = np.asarray(latents)
    energies = np.asarray(energies)
    counts = np.asarray(counts)
    truth = np.asarray(truth)
    nt = latents.shape[1]
    if normalizer is None:
        latent_train = np.asarray(latents[:ntrain], dtype=np.float64).reshape(-1, latents.shape[-1])
        mu = latent_train.mean(axis=0).astype('float32')
        sd = latent_train.std(axis=0).clip(1e-6).astype('float32')
        baseline = truth[:ntrain].mean(axis=0).astype('float32')
        scale = truth[:ntrain].std(axis=0).clip(1e-6).astype('float32')
        if target_scaling == 'global':
            baseline[:] = truth[:ntrain].mean()
            scale[:] = max(float(truth[:ntrain].std()), 1e-6)
        energy_values = energies[:ntrain].astype(np.float64)
        if mode == 'per_atom':
            energy_values = energy_values / np.maximum(counts[:ntrain, :, :, None, 0], 1.)
        energy_mu = energy_values.mean(axis=(0, 2, 3)).astype('float32')
        energy_sd = energy_values.std(axis=(0, 2, 3)).clip(1e-6).astype('float32')
        count_mu = counts[:ntrain].mean(axis=(0, 2)).astype('float32')
        count_sd = counts[:ntrain].std(axis=(0, 2)).clip(1e-6).astype('float32')
    else:
        if normalizer.get('mode') != mode:
            raise ValueError(f"Normalizer mode {normalizer.get('mode')!r} does not match {mode!r}")
        mu, sd, baseline, scale, energy_mu, energy_sd, count_mu, count_sd = [
            np.asarray(normalizer[k], dtype=np.float32) for k in
            ('mu', 'sd', 'baseline', 'scale', 'energy_mu', 'energy_sd', 'count_mu', 'count_sd')]
    if len(energy_mu) != nt or len(energy_sd) != nt:
        raise ValueError('Energy normalizer temperature count mismatch')
    normalizer_out = dict(mu=mu, sd=sd, baseline=baseline, scale=scale,
                          energy_mu=energy_mu, energy_sd=energy_sd,
                          count_mu=count_mu, count_sd=count_sd, mode=mode)
    return dict(latents=latents, energies=energies, counts=counts, truth=truth,
                hlda_projection=hlda_projection,
                ntrain=int(ntrain), mu=mu, sd=sd, baseline=baseline, scale=scale,
                energy_mu=energy_mu, energy_sd=energy_sd, count_mu=count_mu,
                count_sd=count_sd, source_t=query_temperatures(temps),
                query_t=query_temperatures(temps), temps=np.asarray(temps, dtype=np.float32),
                energy_mode=mode, normalizer=normalizer_out)


def sample_training(d, mutant_ids, frames, rng):
    """Paired sampling with raw values retained for per-atom preprocessing."""
    ids_mut = np.asarray(mutant_ids)
    x, u = np.asarray(d['latents'][ids_mut]), np.asarray(d['energies'][ids_mut])
    n, nt, ns, nf, dim = x.shape
    take = min(int(frames), nf)
    xs = np.empty((n, nt, ns, take, dim), dtype=np.float32)
    us = np.empty((n, nt, ns, take), dtype=np.float32)
    projection = d.get('hlda_projection')
    scores = np.empty_like(us) if projection is not None else None
    for mi in range(n):
        for ti in range(nt):
            for si in range(ns):
                ids = rng.choice(nf, size=take, replace=False)
                xs[mi, ti, si] = x[mi, ti, si, ids]
                us[mi, ti, si] = u[mi, ti, si, ids]
                if scores is not None:
                    scores[mi, ti, si] = projection[ids_mut[mi], ti, si, ids]
    xs = np.clip((xs - d['mu']) / d['sd'], -10., 10.)
    if d['energy_mode'] == 'per_atom':
        atom = d['counts'][ids_mut, :, :, 0].astype(np.float32)
        us = us / np.maximum(atom[..., None], 1.)
    us = (us - d['energy_mu'][None, :, None, None]) / d['energy_sd'][None, :, None, None]
    cs = ((d['counts'][ids_mut].astype(np.float32) - d['count_mu'][None, :, None, :]) /
          d['count_sd'][None, :, None, :])
    return (xs, us, cs, scores) if scores is not None else (xs, us, cs)


