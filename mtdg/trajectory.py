"""Predict or refit a Figure 2 member from the released physical frame descriptors."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .autoencoder import FrameAutoencoder
from .frame_features import circular_features
from .model import MomentPredictor
from .training import fit, predict

ROOT = Path(__file__).resolve().parents[1]
TEMPS = np.arange(340, 521, 20)


class Trajectories:
    def __init__(self, directory, target, fold, ae):
        self.directory = Path(directory)
        self.frames = np.load(self.directory / "frames.npy", mmap_mode="r")
        self.names = json.loads((self.directory / "mutants.json").read_text())
        self.multi = self.frames.ndim == 5
        expected = (38,10,2,1001,71) if self.multi else (38,2,10000,71)
        if self.frames.shape != expected or len(set(self.names)) != len(self.names):
            raise ValueError("Unexpected descriptor bank or mutant names")
        self.target = target
        self.weights = self.directory / f"fold{fold}/ae{ae}"
        configs = json.loads((self.directory / "settings.json").read_text())
        self.recipe = json.loads((ROOT / "mtdg/recipe.json").read_text())
        if target is None and not self.multi:
            raise ValueError("The all-label checkpoint requires the multitemperature bank")
        self.config = self.recipe["recipes"][fold] if target is None else configs[f"fold{fold}/T{target}"]
        self.split = self.recipe["splits"][fold]
        refs = pd.read_csv(ROOT / "evaluation/data/figure2_predictions.csv")
        self.labels = refs.pivot(index="mutant", columns="temperature_K", values="reference")
        if target is not None:
            self.labels = self.labels[[target]]
        grid = torch.as_tensor((TEMPS-430.)/TEMPS.std(), dtype=torch.float32)
        self.query = grid if target is None else grid[TEMPS.tolist().index(target)].reshape(1)
        self.sources = grid if self.multi else self.query.repeat(10)

    @torch.no_grad()
    def encode(self, names, stage):
        model = FrameAutoencoder(105).encoder.eval()
        with np.load(self.weights / f"{stage}.npz") as ck:
            model.load_state_dict({k:torch.from_numpy(ck["encoder."+k]) for k in model.state_dict()})
            center, scale = ck["mean"], ck["scale"]
        nf = 1001 if self.multi else 1000
        z = np.empty((len(names), 10, 2, nf, 8), dtype=np.float32)
        for i, name in enumerate(names):
            raw = self.frames[self.names.index(name)]
            if not self.multi:
                raw = raw.reshape(2, 10, nf, 71).transpose(1, 0, 2, 3)
            for pair in range(10):
                for start in range(2):
                    features = circular_features(raw[pair, start])
                    z[i, pair, start] = model(torch.from_numpy((features-center)/scale)).numpy()
        return z

    def data(self, stage, norm=None):
        names = self.split["train"] + self.split["validation"] if stage == "inner" else self.split[stage]
        z = self.encode(names, "inner" if stage == "inner" else "refit")
        ntrain = len(self.split["train"]) if stage == "inner" else len(names) if stage == "refit" else 0
        y = self.labels.loc[names].to_numpy()
        if norm is None:
            if not ntrain:
                raise ValueError("Test scoring requires the refit normalizer")
            train = z[:ntrain].reshape(-1, 8).astype(np.float64)
            norm = dict(mu=train.mean(0), sd=train.std(0).clip(1e-6),
                        baseline=y[:ntrain].mean(0), scale=y[:ntrain].std(0).clip(1e-6))
        norm = {k:np.asarray(v, dtype=np.float32) for k,v in norm.items()}
        return dict(latents=z, truth=y, ntrain=ntrain, source_t=self.sources,
                    query_t=self.query, normalizer=norm, **norm)

    def evaluate(self, head, refit=False):
        if refit:
            inner = self.data("inner")
            _, epochs, _ = fit(inner, self.config, head, maxepochs=self.recipe["max_epochs"],
                               patience=self.recipe["patience"])
            del inner
            training = self.data("refit")
            model, _, _ = fit(training, self.config, head, fixed=epochs)
            norm = training["normalizer"]
            del training
        else:
            model = MomentPredictor(self.config, self.sources)
            folder = "all" if self.target is None else f"T{self.target}"
            with np.load(self.weights / folder / f"head{head}.npz") as ck:
                model.load_state_dict({k:torch.from_numpy(ck[k]) for k in model.state_dict()})
                torch.testing.assert_close(model.source_t, self.sources)
                norm = {k:ck[k] for k in ("mu","sd","baseline","scale")}
                for key in ("baseline","scale"):
                    if self.target is not None and norm[key].size == len(TEMPS):
                        norm[key] = norm[key][TEMPS == self.target]
        test = self.data("test", norm)
        values = predict(model, test, np.arange(len(test["truth"])))
        return pd.DataFrame(values, index=pd.Index(self.split["test"], name="mutant"),
                            columns=self.labels.columns).stack().rename("prediction").reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="Unpacked multi or single-temperature archive")
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--target", type=int, choices=TEMPS)
    task.add_argument("--all-labels", action="store_true", help="Multitemperature model trained on all ten labels")
    parser.add_argument("--fold", required=True, type=int, choices=range(8))
    parser.add_argument("--ae-seed", required=True, type=int, choices=range(3))
    parser.add_argument("--head-seed", required=True, type=int, choices=range(3))
    parser.add_argument("--refit", action="store_true", help="Repeat validation stopping and supervised refit")
    args = parser.parse_args()
    torch.set_num_threads(2)
    bank = Trajectories(args.inputs, args.target, args.fold, args.ae_seed)
    print(bank.evaluate(args.head_seed, args.refit).to_csv(index=False), end="")
