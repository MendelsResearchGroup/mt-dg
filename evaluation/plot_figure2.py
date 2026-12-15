"""Render Figure 2 from the held-out predictions and training-size scores."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_style import BLUE, RUST, TEAL, PURPLE, GREY, print_style

print_style()
here = Path(__file__).resolve().parent
data = here / 'data'
pred = pd.read_csv(data / 'figure2_predictions.csv').merge(pd.read_csv(data / 'figure2_static_target_label.csv'),
                  on=['mutant', 'temperature_K'], validate='one_to_one')
assert len(pred) == 380
temps = np.sort(pred.temperature_K.unique())

def values(column):
    return pred.pivot(index='mutant', columns='temperature_K', values=column)[temps].to_numpy()

y = values('reference')
assert y.shape == (38, 10)
matrix = pd.read_csv(data / 'aligned_matrix.csv').pivot(
    index=['initial_training_mutants', 'source_temperatures'], columns='metric', values='value'
).rename(columns={'mean_within_temperature_r2': 'R2', 'mae': 'MAE'})
top_height, heatmap_height = 7.4 / 2.1, 3.1
fig=plt.figure(figsize=(7.5, 6.2),layout='constrained')
top,bottom=fig.subfigures(2,1,height_ratios=[top_height, heatmap_height])
axes=top.subplots(1,3)
trajectory_styles = {
    'multi': dict(color=BLUE, linewidth=2.6),
    'same': dict(color=RUST, marker='o', markersize=3.8, markeredgewidth=0),
}
series = [
    ('Static structure', 'static_target_label', dict(color=PURPLE, marker='^', markersize=4)),
    ('Target-temp. trajectories', 'target_temperature_target_label', trajectory_styles['same']),
    ('MT-dG', 'ten_temperatures_target_label', trajectory_styles['multi']),
]
# Pair the models and all ten temperatures in each peptide resample.
# Index zero is the observed cohort, excluded when computing percentiles.
def bootstrap_scores(reference, predictions):
    n = len(reference)
    draws = np.random.default_rng(42).integers(n, size=(10000, n))
    indices = np.vstack([np.arange(n), draws])
    truth = reference[indices]
    denominator = ((truth - truth.mean(axis=1, keepdims=True))**2).sum(axis=1)
    scores = []
    for prediction in predictions:
        errors = prediction[indices] - truth
        scores.append([np.abs(errors).mean(axis=1),
                       1 - (errors**2).sum(axis=1) / denominator])
    return np.asarray(scores)


predictions = np.stack([values(column) for _, column, _ in series])
scores = bootstrap_scores(y, predictions)
for (label, _, style), metrics in zip(series, scores):
    for ax, metric in zip(axes[:2], metrics):
        lo, hi = np.quantile(metric[1:], [.025, .975], axis=0)
        ax.fill_between(temps, lo, hi, color=style['color'], alpha=.10, lw=0, zorder=1)
        ax.plot(temps, metric[0], label=label, **style)
axes[1].axhline(0, color=GREY, lw=.8, ls='--', zorder=1)
axes[1].set_yticks([-.8, -.4, 0, .4, .8])
axes[0].set_ylabel('MAE (kJ/mol)')
axes[1].set_ylabel('Within-temperature R²')
for ax in axes[:2]:
    ax.set(xlabel='Target temperature (K)', xticks=[340,420,520])
legend = top.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center',
           ncol=3, fontsize=12, frameon=False)
for label in legend.get_texts():
    if label.get_text() == 'MT-dG':
        label.set_fontweight('bold')
examples = {'D2N':PURPLE, 'T7R':RUST, 'Y9V':BLUE, 'T5Y':TEAL, 'P3C':GREY}
for (name, color), marker in zip(examples.items(), ['o','s','^','D','v']):
    curve = pred.loc[pred.mutant == name].sort_values('temperature_K')
    axes[2].plot(temps, curve.reference, color=color, lw=1.4)
    axes[2].plot(temps, curve.ten_temperatures_target_label, color=color, lw=1.1,
                 label=name, ls='--', marker=marker, ms=3.8)
axes[2].set_ylim(-6.5, 21)
axes[2].set_yticks([-5, 0, 5, 10, 15, 20])
axes[2].legend(ncol=3, loc='lower right', bbox_to_anchor=(1, 1.14),
               borderaxespad=0, handlelength=.8, handletextpad=.2, columnspacing=.45,
               fontsize=11.5, frameon=False)
axes[2].set(xlabel='Target temperature (K)', ylabel='Folding ΔG (kJ/mol)', xticks=[340,420,520])
teal = matplotlib.colors.LinearSegmentedColormap.from_list(
    'teal', ['#eff8f6', '#b9dfd7', '#73b9ae', '#328779', '#09554e', '#053832'])
lower=bottom.subplots(1,2)
for ax,metric,title in zip(lower,['R2','MAE'],['Mean within-temperature R²','MAE (kJ/mol)']):
    vals=matrix[metric].unstack().loc[['4','8','12','16','20','full'],[1,2,5,10]].to_numpy()
    im=ax.imshow(vals,aspect='auto',cmap=teal if metric=='R2' else teal.reversed())
    for (i,j),v in np.ndenumerate(vals):
        rgb = np.array(im.cmap(im.norm(v))[:3])
        linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
        color = 'black' if linear @ [.2126,.7152,.0722] > .179 else 'white'
        ax.text(j,i,f'{v:.2f}',ha='center',va='center',color=color,fontsize=10.5)
    ax.set(xticks=range(4),xticklabels=[1,2,5,10],yticks=range(6),yticklabels=[12,16,20,24,28,'33–34'],xlabel='Source temperatures',ylabel='Final training size')
    bottom.colorbar(im,ax=ax,shrink=.8, ticks=matplotlib.ticker.MaxNLocator(4))
    ax.set_title(('(d) ' if metric=='R2' else '(e) ') + title, fontsize=12, loc='left', fontweight='bold')
for ax,letter in zip(axes,'abc'):ax.set_title('('+letter+')',loc='left',fontweight='bold')
fig.savefig(here/'figures/matched_temperature_comparison.pdf', bbox_inches='tight')


# SI comparison of training-label access with identical multitemperature inputs.
supp, panels = plt.subplots(1, 2, figsize=(7.3,3.1), layout='constrained')
for column, label, style in [
    ('ten_temperatures_target_label', 'Target-temperature labels', dict(color=BLUE, marker='o')),
    ('ten_temperatures_all_labels', 'All ten label temperatures', dict(color=RUST, marker='s', ls='--')),
]:
    error = values(column) - y
    metrics = [np.abs(error).mean(axis=0), 1 - (error**2).sum(axis=0)/((y-y.mean(axis=0))**2).sum(axis=0)]
    for ax, metric in zip(panels, metrics):
        ax.plot(temps, metric, label=label, markersize=3, **style)
for ax, ylabel in zip(panels, ['MAE (kJ/mol)', 'Within-temperature R²']):
    ax.set(xlabel='Target temperature (K)', ylabel=ylabel, xticks=[340,380,420,460,500])
supp.legend(*panels[0].get_legend_handles_labels(), loc='outside upper center',
            ncol=2, frameon=False, fontsize=11.5)
supp.savefig(here/'figures/multitemperature_label_comparison.pdf', bbox_inches='tight')
