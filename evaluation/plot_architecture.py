"""Compact frame-encoding and multitemperature-prediction overview."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Rectangle

from figure_style import BLUE, RUST as ORANGE, TEAL, INK, GREY, print_style

ROOT = Path(__file__).resolve().parent


def draw():
    print_style()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 4.65), gridspec_kw={'height_ratios':[1.25,1]})
    for panel, limits, vertical in [(top, (0,7.5), (.04,4.8)), (bottom, (7.4,14.5), (1,4.8))]:
        panel.set(xlim=limits, ylim=vertical)
        panel.axis('off')
    ax = top

    def text(x, y, label, size=11, color=INK, weight='normal'):
        ax.text(x, y, label, ha='center', va='center', fontsize=max(11.4, size + .5),
                color=color, fontweight=weight, linespacing=1.14)

    def arrow(start, end, color=GREY, width=1.5, style='-'):
        ax.annotate('', xy=end, xytext=start, arrowprops=dict(
            arrowstyle='-|>', mutation_scale=12, color=color, lw=width,
            linestyle=style, shrinkA=3, shrinkB=3))

    def box(x, y, width, height, face='white', edge='#D8E0E5'):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
            boxstyle='round,pad=0.04,rounding_size=0.07', fc=face, ec=edge))

    def vector(x, y, width=.10, height=.44):
        for i in range(8):
            ax.add_patch(Rectangle((x+i*(width+.025), y), width, height,
                fc=TEAL, ec='white', lw=.5, alpha=.35+.65*((i*3)%7)/6))

    raw = json.loads((ROOT/'data/architecture_structures.json').read_text())
    folded = np.array(raw['folded']['ca_coordinates_angstrom'][0])
    folded -= folded.mean(0)
    _, _, basis = np.linalg.svd(folded, full_matrices=False)

    def peptide(start, x, y, color):
        if start == 'unfolded':
            # An illustrative extended chain, as requested; not sampled coordinates.
            xx = np.linspace(-.60, .60, 10)
            xy = np.column_stack((xx, .055*np.sin(np.linspace(0, 3*np.pi, 10))))
        else:
            xy = folded@basis[:2].T
            xy -= (xy.max(0)+xy.min(0))/2
            xy *= .84/max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]))
        xy = .82*xy + np.array([x, y])
        ax.plot(*xy.T, color=color, lw=3, solid_capstyle='round', zorder=3)
        ax.scatter(*xy.T, s=14, color=color, edgecolors='white', linewidths=.5, zorder=4)

    def panel_heading(panel, letter, title):
        panel.text(.025, .94, letter, transform=panel.transAxes, va='center',
                   ha='center', fontsize=12, fontweight='bold', color='white',
                   bbox=dict(boxstyle='round,pad=.16', fc=INK, ec='none'))
        panel.text(.065, .94, title, transform=panel.transAxes, va='center',
                   fontsize=13, fontweight='bold', color=INK)

    panel_heading(top, 'a', 'Encode frames and summarize each trajectory pair')

    for start, y, color, label in [('folded', 3.45, BLUE, 'Folded-start'),
                                  ('unfolded', 1.95, ORANGE, 'Unfolded-start')]:
        for offset in [.12, .06, 0]:
            box(.40+offset, y-.38+offset, 1.26, .76, face='#FAFCFD')
        peptide(start, 1.03, y, color)
        ax.text(1.03, y-.62, label, ha='center', va='center', fontsize=10.5, color=color)
    arrow((1.83, 3.45), (2.50, 2.90), BLUE)
    arrow((1.83, 1.95), (2.50, 2.59), ORANGE)
    for col, color in enumerate([BLUE, TEAL, ORANGE]):
        for row in range(6):
            ax.add_patch(Rectangle((2.54+col*.14, 2.38+row*.13), .11, .10,
                                  fc=color, alpha=.45+.07*row, ec='none'))
    text(2.83, 1.71, 'Distances\nAngles · energy', 9)
    arrow((3.01, 2.76), (3.25, 2.76))
    ax.add_patch(Polygon([[3.28, 3.48], [3.28, 2.04], [4.35, 2.42], [4.35, 3.10]],
                        fc='#DBEFED', ec=TEAL, lw=1.5))
    ax.text(3.78, 2.76, 'Frozen\nencoder', ha='center', va='center',
            fontsize=10.5, linespacing=1.06, color=TEAL)
    vector(4.51, 2.54, width=.075)
    text(4.91, 2.12, '8D / frame', 10)
    arrow((4.50, 2.47), (3.78, 1.58), TEAL, style='--')
    text(4.55, 1.24, 'Reconstruction\nAE training only', 9, TEAL)

    # Pooling occupies one small step; its detailed equations remain in the SI.
    arrow((5.35, 2.76), (5.69, 2.76))
    box(5.70, 2.16, 1.54, 1.20, face='#FAFCFD')
    for y, label, color, weight in [(3.09, 'Frame MLP', INK, 'bold'),
                                    (2.75, 'Mean, variance', TEAL, 'normal'),
                                    (2.41, 'over both starts', INK, 'normal')]:
        ax.text(6.47, y, label, ha='center', va='center', fontsize=10.5,
                color=color, fontweight=weight)
    ax.plot([.22, .22, 7.10, 7.10], [.77, .61, .61, .77], c=GREY, lw=1)
    text(3.66, .32, 'Repeat for each trajectory pair', 10)

    ax = bottom
    panel_heading(bottom, 'b', 'Combine trajectory-pair summaries at the target temperature')
    bottom.plot([.01, .99], [1.07, 1.07], transform=bottom.transAxes,
                color='#CED7DB', lw=.8, clip_on=False)

    colors = matplotlib.colors.LinearSegmentedColormap.from_list('temperature', [BLUE, '#BCCACB', ORANGE])(np.linspace(0,1,10))
    for k, color in enumerate(colors):
        for j in range(5):
            ax.add_patch(Rectangle((7.77+k*.22, 2.38+j*.17), .17, .13,
                                  fc=color, alpha=.5+.1*j, ec='white', lw=.3))
    text(7.84, 2.13, '340 K', 9)
    text(9.85, 2.13, '520 K', 9)
    text(8.84, 1.50, 'One vector per\ntrajectory pair', 10)
    arrow((10.00, 2.76), (10.51, 2.76))

    for k, color in enumerate(colors):
        y = 2.19+k*.126
        ax.add_patch(Circle((10.64, y), .052, fc=color, ec='none'))
        ax.plot([10.72, 11.55], [y, 2.76], c=color, lw=.5+1.6*(k+1)/10, alpha=.75)
    ax.add_patch(Circle((11.73, 2.76), .22, fc='#E8EFF3', ec=GREY))
    text(11.73, 2.76, 'Σ', 15)
    text(11.50, 3.66, 'Requested T*', 10, ORANGE)
    arrow((11.50, 3.42), (11.69, 3.03), ORANGE)
    arrow((12.02, 2.76), (12.95, 2.76))
    text(13.60, 2.80, 'ΔG(T*)', 17, TEAL, 'bold')
    text(13.60, 2.34, 'kJ/mol', 10)

    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99, hspace=.14)
    fig.savefig(ROOT/'figures/architecture.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return fig


if __name__ == '__main__':
    draw()
