"""Rebuild Figure S3 from matched out-of-fold predictions for 37 mutants."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_style import BLUE, GREY, INK, PURPLE, RUST, TEAL, print_style

here = Path(__file__).resolve().parent
bench = here / 'data' / 'benchmark'
folder = bench / 'position_holdout_340K'
site = pd.read_csv(folder / 'predictions.csv')
mt = pd.read_csv(folder / 'mutant_holdout_mtdg.csv')
published = pd.read_csv(bench / 'predictions.csv')
published = published[(published.temperature == 340) & (published.method != 'MT-dG')].copy()
published.method = published.method.str.replace(' / ', ' ', regex=False)
site.method = site.method.replace('MT-dG folding', 'MT-dG')
original = pd.concat([published, mt], ignore_index=True)
splits = json.loads((here / 'data' / 'position_holdout_protocol.json').read_text())['splits']
test_fold = {n: i for i, s in enumerate(splits) for n in s['test']}
assert len(test_fold) == 37 and site.fold.eq(site.mutant.map(test_fold)).all()

# The two MT-dG refits use 91 inputs. The Table 1 fits use the original inputs.
def scores(target):
    def select(data):
        rows = data[(data.target == target) & (data.mutant != 'WT')]
        return rows.set_index(['method', 'mutant'], verify_integrity=True).sort_index()
    held = select(site)
    base = select(original).loc[held.index]
    assert all(set(g.index.get_level_values('mutant')) == set(test_fold)
               for _, g in held.groupby(level='method'))
    np.testing.assert_allclose(base.truth, held.truth, atol=1e-5, rtol=0)
    def mae(df):
        assert np.isfinite(df[['prediction', 'truth']]).all().all()
        return (df.prediction - df.truth).abs().groupby(level='method').mean()
    return pd.concat([mae(base), mae(held)], axis=1)

# Spread nearby text labels vertically without moving the points.
def offsets(y, gap):
    order = np.argsort(y)
    z = y[order].copy()
    for i in range(1, len(z)):
        z[i] = max(z[i], z[i - 1] + gap)
    z -= np.mean(z - y[order])
    return z[np.argsort(order)]

styles = {
    'MT-dG': ('MT-dG', TEAL, '-'),
    'IFUM fine-tuned': ('IFUM, fine-tuned', RUST, '-'),
    'IFUM fresh task network': ('IFUM, fresh task network', PURPLE, '--'),
    'ThermoMPNN fine-tuned': ('ThermoMPNN, fine-tuned', '#a0466f', '-'),
    'ThermoMPNN fresh task network': ('ThermoMPNN, fresh task network', PURPLE, '--'),
    'PROSTATA notebook': ('PROSTATA, notebook', RUST, '-'),
    'PROSTATA fixed recipe': ('PROSTATA, fixed recipe', '#677631', (0, (2, 1.5))),
    'PROSTATA end-to-end': ('PROSTATA, end-to-end', BLUE, '--'),
    'RaSP locally trained': ('RaSP, locally trained', GREY, '-'),
}

print_style()
fig, axes = plt.subplots(2, 1, figsize=(8.6, 7.05))
fig.subplots_adjust(left=.01, right=.99, bottom=.055, top=.94, hspace=.27)
for ax, target, title in zip(axes, ['dG', 'ddG'],
                             ['(a)  Folding free energy (ΔG)', '(b)  Mutation effect (ΔΔG)']):
    ax.set(xlim=(-.40, 2.62), ylim=(.85, 5.03))
    ax.axis('off')
    ax.text(-.37, 5.08, title, size=12, weight='bold', va='bottom')
    ax.text(2.54, 5.08, 'MAE (kJ/mol)', size=11, ha='right', va='bottom')
    for x in (0, 1):
        ax.plot([x, x], [1, 4.95], c='#bbcad3', lw=.85)
    values = scores(target)
    y = values.to_numpy()
    left = offsets(y[:, 0], .239)
    right = offsets(y[:, 1], .239)
    for i, method in enumerate(values.index):
        label, color, line = styles[method]
        highlight = method == 'MT-dG'
        a, b = y[i]
        ax.plot([0, 1], [a, b], color=color, ls=line, lw=2.4 if highlight else 1.5,
                marker='o', ms=6 if highlight else 4.6, mec='white', mew=.45)
        ax.plot([-.098, -.018], [left[i], a], color=color, lw=.65)
        ax.plot([1.018, 1.098], [b, right[i]], color=color, lw=.65)
        text = dict(va='center', color=color, size=10.3, weight='bold' if highlight else 'normal')
        ax.text(-.115, left[i], f'{a:.3f}', ha='right', **text)
        ax.text(1.115, right[i], f'{b:.3f}', **text)
        ax.text(1.36, right[i], label, **text)
    for x, label in [(0, 'Mutant holdout'), (1, 'Position holdout')]:
        ax.text(x, .58, label, ha='center', size=11)

dest = here / 'figures' / 'position_holdout.pdf'
dest.parent.mkdir(exist_ok=True)
fig.savefig(dest, metadata={'CreationDate': None})
