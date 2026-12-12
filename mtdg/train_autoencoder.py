"""Train, validate and encode current-frame autoencoders independently of ΔG heads."""
import copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .autoencoder import FrameAutoencoder
from .frame_features import bank_features, scales


def train_ae(bank, ntrain, seed, path, latent_dim, fixed=None, maxepochs=3000):
    """Train or fixed-schedule-refit a circular current-frame AE.

    ``fixed`` is the inner-fit checkpoint dictionary. Its selected epoch count
    and per-epoch learning-rate schedule are reused on the refit mutants, with
    fresh training-only scales and weights. The returned checkpoint preserves
    the established ``state/features/scaling/best_epoch/learning_rates/history``
    keys, and adds ``latent_dim``.
    """
    path = Path(path)
    checkpoint_path = path.with_suffix('.pt')
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if checkpoint.get('latent_dim', checkpoint['state']['encoder.4.weight'].shape[0]) != int(latent_dim):
            raise ValueError(f'Existing AE checkpoint has a different latent width: {checkpoint_path}')
        return checkpoint

    latent_dim = int(latent_dim)
    if latent_dim <= 0:
        raise ValueError('latent_dim must be positive')
    if fixed is not None:
        fixed_dim = int(fixed.get('latent_dim', fixed['state']['encoder.4.weight'].shape[0]))
        if fixed_dim != latent_dim:
            raise ValueError(f'Fixed AE latent width {fixed_dim} does not match requested width {latent_dim}')
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    order_rng = np.random.default_rng(seed + 1000)
    scaling = scales(bank, ntrain)
    mu = torch.tensor(scaling['mean'])
    sd = torch.tensor(scaling['scale'])
    loss_scale = torch.tensor(scaling['loss_scale'])
    weight = torch.tensor(scaling['weight'])
    model = FrameAutoencoder(len(mu), latent_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=10)

    train_rows = np.arange(ntrain * bank.nt * 2)
    valid_rows = np.arange(len(train_rows), len(bank.keys))
    valid = None
    if fixed is None:
        if not len(valid_rows):
            raise ValueError('AE selection requires validation mutants after the training mutants')
        v = bank_features(bank, bank.sample(valid_rows, 128))
        valid = (torch.tensor((v - scaling['mean']) / scaling['scale']), torch.tensor(v))

    best = float('inf')
    best_epoch = 0
    best_state = None
    history = []
    learning_rates = []
    if fixed is None:
        epochs = int(maxepochs)
    else:
        epochs = int(fixed['best_epoch'])
        schedule = fixed['learning_rates']
        if len(schedule) < epochs:
            raise ValueError('Fixed AE checkpoint has an incomplete learning-rate schedule')
    if epochs < 1:
        raise ValueError('AE training requires at least one epoch')

    for epoch in range(1, epochs + 1):
        if fixed is not None:
            for group in opt.param_groups:
                group['lr'] = float(schedule[epoch - 1])
        learning_rates.append(float(opt.param_groups[0]['lr']))
        values = bank_features(bank, bank.sample(train_rows, 64, rng))
        x = torch.tensor((values - scaling['mean']) / scaling['scale'])
        target = torch.tensor(values)
        model.train()
        training_loss_sum = 0.0
        for ids in torch.tensor(order_rng.permutation(len(x))).split(1024):
            reconstructed = model(x[ids]) * sd + mu
            loss = (((reconstructed - target[ids]) / loss_scale).square()
                    .mul(weight).sum(1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite AE training loss at epoch {epoch}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.)
            opt.step()
            training_loss_sum += loss.item() * len(ids)

        if fixed is None and (epoch == 1 or epoch % 10 == 0 or epoch == epochs):
            model.eval()
            total = 0.
            with torch.no_grad():
                for lo in range(0, len(valid[0]), 2048):
                    x_valid, y_valid = valid[0][lo:lo + 2048], valid[1][lo:lo + 2048]
                    reconstructed = model(x_valid) * sd + mu
                    total += float((((reconstructed - y_valid) / loss_scale).square()
                                    .mul(weight).sum()))
            score = total / len(valid[0])
            if not np.isfinite(score):
                raise FloatingPointError(f'Non-finite AE validation MSE at epoch {epoch}')
            scheduler.step(score)
            history.append(dict(epoch=epoch, reconstruction_mse=score,
                                training_mse=training_loss_sum / len(x)))
            if score < best - 1e-6:
                best, best_epoch = score, epoch
                best_state = copy.deepcopy(model.state_dict())
            if epoch - best_epoch >= 300:
                break
        if epoch % 100 == 0:
            print('AE', path.name, latent_dim, epoch, flush=True)

    if fixed is None:
        if best_state is None:
            raise RuntimeError('No validation checkpoint selected for AE')
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs
    checkpoint = dict(state=model.state_dict(), features=len(mu), scaling=scaling,
                      best_epoch=best_epoch, learning_rates=learning_rates,
                      history=history, latent_dim=latent_dim)
    checkpoint_tmp = checkpoint_path.with_suffix(checkpoint_path.suffix + '.partial')
    torch.save(checkpoint, checkpoint_tmp)
    checkpoint_tmp.replace(checkpoint_path)
    return checkpoint


def reconstruction_report(bank, checkpoint, ntrain):
    """Report selected-AE validation reconstruction error by temperature/family.

    Uses the same training-derived scales, feature weights, circular encoding,
    and evenly spaced 128-frame-per-run validation sample as AE selection.
    Validation mutants are ``bank.names[ntrain:]``; no other rows are read.
    """
    ntrain = int(ntrain)
    validation_mutants = len(bank.names) - ntrain
    if ntrain < 1 or validation_mutants < 1:
        raise ValueError('Reconstruction report requires training and validation mutants')
    expected_rows = len(bank.names) * bank.nt * 2
    if len(bank.keys) != expected_rows:
        raise ValueError('Bank rows must be ordered as mutant, temperature, then two starts')

    scaling = checkpoint['scaling']
    latent_dim = int(checkpoint.get('latent_dim', checkpoint['state']['encoder.4.weight'].shape[0]))
    model = FrameAutoencoder(checkpoint['features'], latent_dim)
    model.load_state_dict(checkpoint['state'])
    model.eval()
    mu = torch.as_tensor(scaling['mean'])
    sd = torch.as_tensor(scaling['scale'])
    loss_scale = torch.as_tensor(scaling['loss_scale'])
    weight = torch.as_tensor(scaling['weight'])
    columns = getattr(bank, 'represented_columns', None)
    if columns is None and len(mu) not in (104, 105):
        raise ValueError('Expected structural representation (104 columns) with optional energy (105)')
    groups = {'distance': slice(0, 28), 'torsion': slice(28, 96), 'bend': slice(96, 104)}
    if len(mu) == 105 or columns is not None:
        groups['energy'] = slice(104, 105)
    if columns is not None:
        if np.max(columns) >= 105:
            groups['water'] = slice(105, int(np.max(columns))+1)
        groups = {name: np.flatnonzero((columns >= cols.start) & (columns < cols.stop))
                  for name, cols in groups.items()}
        groups = {name: ids for name, ids in groups.items() if len(ids)}
    values_by_temperature = [[] for _ in range(bank.nt)]
    with torch.no_grad():
        for mutant in range(ntrain, len(bank.names)):
            for ti in range(bank.nt):
                for start in range(2):
                    row = (mutant * bank.nt + ti) * 2 + start
                    raw = bank.row(row)
                    ids = np.linspace(0, len(raw) - 1, min(128, len(raw)), dtype=int)
                    encoded = bank_features(bank, raw[ids])
                    x = torch.as_tensor((encoded - scaling['mean']) / scaling['scale'])
                    reconstructed = model(x) * sd + mu
                    target = torch.as_tensor(encoded)
                    normalized_squared = ((reconstructed - target) / loss_scale).square()
                    family = {name: normalized_squared[:, cols].mul(weight[cols]).sum(1)
                              for name, cols in groups.items()}
                    values_by_temperature[ti].append(
                        {name: contribution.cpu().numpy() for name, contribution in family.items()})

    by_temperature = []
    all_families = {name: [] for name in groups}
    for ti, rows in enumerate(values_by_temperature):
        if not rows:
            raise ValueError(f'No validation frames found at temperature index {ti}')
        family_values = {name: np.concatenate([r[name] for r in rows]) for name in groups}
        metrics = {name: float(values.mean()) for name, values in family_values.items()}
        all_families = {name: all_families[name] + [family_values[name]] for name in groups}
        by_temperature.append(dict(temperature=float(bank.temps[ti]),
                                   reconstruction_mse=float(sum(metrics.values())),
                                   family_contributions=metrics))
    family_totals = {name: float(np.concatenate(values).mean()) for name, values in all_families.items()}
    overall = float(sum(family_totals.values()))
    best_epoch = int(checkpoint['best_epoch'])
    selected_history = [row for row in checkpoint.get('history', [])
                        if int(row['epoch']) == best_epoch]
    if selected_history:
        selected_mse = float(selected_history[-1]['reconstruction_mse'])
        if not np.isclose(overall, selected_mse, rtol=1e-5, atol=1e-6):
            raise AssertionError(f'Reconstruction report MSE {overall} disagrees with selected '
                                 f'AE validation history {selected_mse} at epoch {best_epoch}')
    return dict(latent_dim=latent_dim, validation_mutants=bank.names[ntrain:],
                validation_reconstruction_mse=overall,
                history_validation_mse=(selected_history[-1]['reconstruction_mse']
                                         if selected_history else None),
                family_contributions=family_totals, by_temperature=by_temperature)


def encode(bank, checkpoint, path):
    """Encode all bank rows to a streamed ``[run, frame, latent_dim]`` array."""
    path = Path(path)
    if path.exists():
        encoded = np.load(path, mmap_mode='r')
        latent_dim = int(checkpoint.get('latent_dim', checkpoint['state']['encoder.4.weight'].shape[0]))
        expected = (len(bank.keys), bank.nf, latent_dim)
        if encoded.shape != expected:
            raise ValueError(f'Existing encoded array shape {encoded.shape} does not match {expected}')
        return encoded
    latent_dim = int(checkpoint.get('latent_dim', checkpoint['state']['encoder.4.weight'].shape[0]))
    model = FrameAutoencoder(checkpoint['features'], latent_dim)
    model.load_state_dict(checkpoint['state'])
    model.eval()
    scaling = checkpoint['scaling']
    temp = path.with_name(path.stem + '_partial.npy')
    out = np.lib.format.open_memmap(temp, mode='w+', dtype='float32',
                                    shape=(len(bank.keys), bank.nf, latent_dim))
    with torch.no_grad():
        for row in range(len(bank.keys)):
            values = bank.row(row)
            if len(values) != bank.nf:
                raise ValueError(f'Inconsistent frame count for bank row {row}')
            for lo in range(0, bank.nf, 4096):
                raw = bank_features(bank, values[lo:lo + 4096])
                x = torch.tensor((raw - scaling['mean']) / scaling['scale'])
                out[row, lo:lo + 4096] = model.encode(x).numpy()
    out.flush()
    del out
    temp.replace(path)
    return np.load(path, mmap_mode='r')

