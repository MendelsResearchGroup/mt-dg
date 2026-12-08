"""Render Figure 2 from the held-out predictions and training-size scores."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
data = here / 'data'
pred = pd.read_csv(data / 'figure2_predictions.csv').merge(pd.read_csv(data / 'figure2_static_geometry_energy.csv'),
                  on=['mutant', 'temperature_K'], validate='one_to_one')
assert len(pred) == 380
temps = np.sort(pred.temperature_K.unique())

def values(column):
    return pred.pivot(index='mutant', columns='temperature_K', values=column)[temps].to_numpy()

y = values('reference')
multi = values('ten_temperatures_all_labels')
assert y.shape == (38, 10)
curves = pd.read_csv(data / 'figure2_curves.csv')
matrix = pd.read_csv(data / 'aligned_matrix.csv').pivot(
    index=['initial_training_mutants', 'source_temperatures'], columns='metric', values='value'
).rename(columns={'mean_within_temperature_r2': 'R2', 'mae': 'MAE'})
top_height, heatmap_height = 7.4 / 2.1, 3.1
fig=plt.figure(figsize=(10, top_height + heatmap_height),layout='constrained')
top,bottom=fig.subfigures(2,1,height_ratios=[top_height, heatmap_height])
axes=top.subplots(1,3)
trajectory_styles = {
    'multi': dict(color='#24577A'),
    'same': dict(color='#AD622F', marker='o', markersize=3.8, markeredgewidth=0),
}
for condition, line in [('All targets', '-'), ('Target only', '--')]:
    for arm, style in trajectory_styles.items():
        rows = curves[(curves.label_temperatures == condition) & (curves.source_temperatures == arm)].sort_values('temperature_K')
        np.testing.assert_array_equal(rows.temperature_K, temps)
        axes[0].plot(temps, rows.MAE, line, **style)
        axes[1].plot(temps, rows.R2, line, **style)
single_error = values('static_geometry_energy') - y
single_style = dict(color='#81489A', marker='^', markersize=4)
axes[0].plot(temps, np.abs(single_error).mean(axis=0), '-', **single_style)
axes[1].plot(temps, 1 - (single_error**2).sum(axis=0) / ((y-y.mean(axis=0))**2).sum(axis=0),
             '-', **single_style)
axes[0].set_ylabel('MAE (kJ/mol)');axes[1].set_ylabel('Within-temperature R²')
for ax in axes[:2]:ax.set_xlabel('Target temperature (K)')
from matplotlib.lines import Line2D
top.legend(handles=[
    Line2D([], [], **trajectory_styles['multi'], label='Trajectories at 10 temperatures'),
    Line2D([], [], **trajectory_styles['same'], label='Trajectories at target temperature'),
    Line2D([], [], **single_style, label='Static structure + energy'),
    Line2D([], [], color='.25', ls='-', label='Labels at all 10 temperatures'),
    Line2D([], [], color='.25', ls='--', label='Labels at target temperature only')],
    loc='outside upper center',ncol=2,fontsize=9,frameon=False)
def parity(ax,y,v,point_colors=None):
    lo,hi=min(y.min(),v.min()),max(y.max(),v.max())
    ax.plot([lo,hi],[lo,hi],'--',color='.6',lw=.8)
    if point_colors is None:
        point_colors = dict(color='#2368a0', alpha=.65)
    points = ax.scatter(y, v, s=8, **point_colors)
    ax.set_aspect('equal',adjustable='box')
    return points

temperature_cmap = 'cividis'
temperature_norm = matplotlib.colors.Normalize(temps.min(), temps.max())
points = parity(axes[2], y.ravel(), multi.ravel(), dict(
    c=np.broadcast_to(temps, y.shape).ravel(), cmap=temperature_cmap, norm=temperature_norm,
    linewidths=0, alpha=.9))
scale = axes[2].inset_axes([.48, .12, .46, .034])
bar = top.colorbar(points, cax=scale, orientation='horizontal', ticks=[340, 420, 520])
bar.ax.tick_params(labelsize=7, length=2, pad=1)
scale.set_title('Target temperature (K)', fontsize=7, pad=3)
axes[2].set(xlabel='Reference ΔG (kJ/mol)',ylabel='Predicted ΔG (kJ/mol)')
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
        ax.text(j,i,f'{v:.2f}',ha='center',va='center',color=color)
    ax.set(xticks=range(4),xticklabels=[1,2,5,10],yticks=range(6),yticklabels=[12,16,20,24,28,'33–34'],xlabel='Source temperatures',ylabel='Entries in final refit')
    bottom.colorbar(im,ax=ax,label=title,shrink=.8)
for ax,letter in zip([*axes,*lower],'abcde'):ax.set_title('('+letter+')',loc='left',fontweight='bold')
fig.savefig(here/'figures/matched_temperature_comparison.pdf', bbox_inches='tight')
