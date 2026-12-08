"""Render a prespecified example from the saved main-result training history."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent

def main():
    data = json.loads((HERE/'data/training_history_example.json').read_text())
    history = data['history']
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    for ax, key, ylabel in zip(axes, ['sampled_train_mse', 'validation_mse'],
                              ['Training MSE (standardized)', 'Validation MSE ((kJ/mol)²)']):
        ax.plot([r['epoch'] for r in history], [r[key] for r in history], color='#286b93', linewidth=1.7)
        ax.axvline(data['epochs'], color='0.4', linestyle='--', linewidth=1)
        ax.set(xlabel='Epoch', ylabel=ylabel)
        ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE/'figures/training_history_example.pdf', bbox_inches='tight')
    fig.savefig(HERE/'figures/training_history_example.png', dpi=180, bbox_inches='tight')

if __name__ == '__main__':
    main()
