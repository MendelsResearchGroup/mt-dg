"""Refit the Figure 2 static ensemble for one fold and target temperature."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "data/static"
GROUPS = {
    "geometry": range(104), "full": range(105), "distances": range(28),
    "angles": range(28, 104), "distances_energy": [*range(28), 104],
    "angles_energy": range(28, 105),
}
GRID = [(group, (width,), alpha, "tanh") for group in ("geometry", "full")
        for width in (8, 16) for alpha in (.1, 1., 10.)]
GRID += [(group, width, alpha, activation) for group in GROUPS for width, alpha, activation in
         [((4,), 1., "tanh"), ((16, 8), 1., "tanh"), ((16,), .1, "relu"), ((8, 4), .1, "relu")]]


def ensemble(features, labels, train, query, config):
    group, width, alpha, activation = config
    x = features[:, GROUPS[group]]
    x = (x - x[train].mean(0)) / x[train].std(0).clip(1e-8)
    x /= max(np.sqrt((x[train] ** 2).sum(1).mean()), 1e-8)
    y = labels[train]
    scale = max(y.std(), 1e-8)
    predictions = []
    for seed in range(9):
        model = MLPRegressor(hidden_layer_sizes=width, activation=activation, alpha=alpha,
                             random_state=seed, max_iter=3000, learning_rate_init=.003)
        model.fit(x[train], (y-y.mean())/scale)
        predictions.append(model.predict(x[query])*scale + y.mean())
    return np.mean(predictions, axis=0)


def refit(fold, target, search=False):
    recipe = json.loads((ROOT / "mtdg/recipe.json").read_text())
    split = recipe["splits"][fold]
    names = [row["name"] for row in json.loads((STATIC / "structures.json").read_text())]
    index = {k: [names.index(name) for name in split[k]] for k in ("train","validation","refit","test")}
    features = np.load(STATIC / "features.npy")
    labels = pd.read_csv(ROOT / "evaluation/data/figure2_predictions.csv")
    y = labels[labels.temperature_K == target].set_index("mutant").loc[names, "reference"].to_numpy()
    if search:
        validation = index["validation"]
        score = [np.mean((ensemble(features, y, index["train"], validation, cfg)-y[validation])**2)
                 for cfg in GRID]
        winner = int(np.argmin(score))
    else:
        choices = json.loads((STATIC / "choices.json").read_text())
        winner = choices[recipe["temperatures"].index(target)*len(recipe["splits"]) + fold]
    pred = ensemble(features, y, index["refit"], index["test"], GRID[winner])
    return pd.DataFrame({"mutant": split["test"], "temperature_K": target, "prediction": pred})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, type=int, choices=range(8))
    parser.add_argument("--target", required=True, type=int, choices=range(340,521,20))
    parser.add_argument("--search", action="store_true", help="Repeat all 36 settings on validation mutants")
    args = parser.parse_args()
    print(refit(args.fold, args.target, args.search).to_csv(index=False), end="")
