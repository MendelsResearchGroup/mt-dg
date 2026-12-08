"""Circular representation and training-only scales for current-frame AEs."""
import numpy as np

TORSIONS = slice(28, 62)


def circular_features(raw: np.ndarray) -> np.ndarray:
    radians = np.deg2rad(raw[..., TORSIONS])
    pairs = np.stack([np.sin(radians), np.cos(radians)], axis=-1)
    pairs = pairs.reshape(*raw.shape[:-1], 68)
    return np.concatenate([raw[..., :28], pairs, raw[..., 62:]], axis=-1).astype('float32')


def bank_features(bank, raw):
    """Convert angles, then expose only the bank's selected AE coordinates."""
    if hasattr(bank, 'represent'):
        return bank.represent(raw)
    values = circular_features(raw)
    columns = getattr(bank, 'represented_columns', None)
    return values if columns is None else values[..., columns]


def scales(bank, ntrain):
    if hasattr(bank, 'scaling'):
        return bank.scaling(ntrain)
    values = bank.sample(range(ntrain * bank.nt * 2), 1024).astype(float)
    center = np.mean(values, axis=0)
    rad = np.deg2rad(values[:, TORSIONS])
    center[TORSIONS] = np.rad2deg(np.arctan2(np.sin(rad).mean(0), np.cos(rad).mean(0)))
    delta = values - center
    delta[..., TORSIONS] = (delta[..., TORSIONS] + 180) % 360 - 180
    spread = np.sqrt(np.square(delta).mean(0))
    represented = circular_features(values).astype(float)
    mean = represented.mean(0).astype('float32')
    scale = represented.std(0).clip(1e-6).astype('float32')
    loss_scale = np.r_[spread[:28], np.repeat(np.deg2rad(spread[28:62]), 2), spread[62:]].clip(1e-6).astype('float32')
    weight = np.r_[np.full(28, 1/28), np.full(68, 1/42), np.full(8, 1/42)]
    if values.shape[1] == 71:  # structural descriptors plus frame potential energy
        weight = np.r_[weight, 1.] / 3
    else:
        weight = np.r_[weight, np.full(12, 1/12)] / 3 if values.shape[1] == 82 else weight / 2
    weight = np.asarray(getattr(bank, 'reconstruction_weights', weight))
    columns = getattr(bank, 'represented_columns', None)
    if columns is not None:
        mean, scale, loss_scale = mean[columns], scale[columns], loss_scale[columns]
        # Preserve relative family weights and the full model's total loss weight.
        weight = weight[columns] * (getattr(bank, 'loss_weight_total', weight.sum()) / weight[columns].sum())
    return dict(mean=mean, scale=scale, loss_scale=loss_scale, weight=weight.astype('float32'))
