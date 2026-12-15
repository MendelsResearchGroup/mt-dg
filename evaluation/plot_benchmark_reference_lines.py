"""Rebuild Table 1, the SI benchmark table and paired comparisons from the supplement."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PANELS = {
    (340, "dG"): ["IFUM / fine-tuned", "IFUM / fresh task network"],
    (340, "ddG"): ["ThermoMPNN / fine-tuned", "ThermoMPNN / fresh task network",
                   "PROSTATA / notebook", "PROSTATA / end-to-end", "RaSP / locally trained"],
    (300, "ddG"): ["PROSTATA / notebook", "PROSTATA / end-to-end", "RaSP / locally trained", "PROSTATA / released",
                   "RaSP / released", "FoldX", "Rosetta Cartesian-ddG"],
}


def reference_values(grid, temp, target):
    values = {}
    for name, rows in grid.groupby("mutant"):
        rows = rows.sort_values("T_K")
        t, y = rows.T_K.to_numpy(), rows["DeltaG (kJ/mol)"].to_numpy()
        if len(t) != 25 or t[0] != 340 or np.any(np.diff(t) <= 0):
            raise ValueError(f"Unexpected reference temperatures for {name}")
        if temp == 340:
            values[name] = y[0]
        else:
            def design(t):
                return np.column_stack([np.ones_like(t), (t-400)/100, ((t-400)-t*np.log(t/400))/10])
            coeff = np.linalg.lstsq(design(t), y, rcond=None)[0]
            values[name] = (design(np.array([temp])) @ coeff).item()
    ref = pd.Series(values)
    return ref if target == "dG" else (ref - ref.WT).drop("WT")


def score(data):
    pred = pd.read_csv(data / "predictions.csv")
    grid = pd.read_csv(data / "reference_grid.csv")
    schemes = json.loads((data / "splits.json").read_text())
    for splits in schemes.values():
        assert len(splits) == 8
        for fold in splits:
            train, val, test, refit = (set(fold[k]) for k in ["train", "validation", "test", "refit"])
            assert not train & val and not refit & test and refit == train | val
    results, paired = [], []
    for (temp, target), shown in PANELS.items():
        expected = reference_values(grid, temp, target).sort_index()
        for scheme in (["absolute"] if target == "dG" else ["known_wt", "point"]):
            held = sorted(m for fold in schemes[scheme] for m in fold["test"])
            assert held == list(expected.index)
        group = pred[(pred.temperature == temp) & (pred.target == target)]
        predictions = group.pivot(index="mutant", columns="method", values="prediction").sort_index()
        truth = group.pivot(index="mutant", columns="method", values="truth").sort_index()
        assert list(predictions.index) == list(expected.index) and np.isfinite(predictions).all().all()
        for col in truth:
            np.testing.assert_allclose(truth[col], expected, rtol=0, atol=1e-6)
        required = {"MT-dG", *shown}
        if temp == 340:
            required.add(("IFUM" if target == "dG" else "ThermoMPNN") + " / validation-selected init.")
        if target == "ddG":
            required.update(["PROSTATA / notebook", "PROSTATA / fixed recipe"])
        assert set(predictions) == required
        error = predictions - truth
        indices = np.random.default_rng(temp).integers(len(expected), size=(10000, len(expected)))
        for method in predictions:
            ae = error[method].abs().to_numpy()
            low, high = np.quantile(ae[indices].mean(axis=1), [.025, .975])
            r2 = 1 - error[method].pow(2).sum() / (truth[method]-truth[method].mean()).pow(2).sum()
            results.append(dict(temperature=temp, target=target, method=method, n=len(ae),
                                mae=ae.mean(), r2=r2, low=low, high=high))
            if method != "MT-dG":
                delta = error["MT-dG"].abs().to_numpy() - ae
                lo, hi = np.quantile(delta[indices].mean(axis=1), [.025, .975])
                paired.append(dict(temperature=temp, target=target, comparator=method,
                                   mae_difference=delta.mean(), low=lo, high=hi))
    return pd.DataFrame(results), pd.DataFrame(paired)


def write_outputs(output, scores, paired):
    figures, tables = output / "figures", output / "tables"
    for directory in [figures, tables]:
        directory.mkdir(parents=True, exist_ok=True)
    scores.to_csv(tables / "benchmark_scores.csv", index=False)
    paired.to_csv(tables / "benchmark_paired.csv", index=False)
    layout = (HERE / "data/benchmark/figure_layout.tex.in").read_text()
    differences = paired.set_index(["temperature", "target", "comparator"], verify_integrity=True)
    rows = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Benchmark scores and paired MAE differences by target. "
        r"All 340~K comparisons used only 340~K labels for training. "
        r"$\Delta$MAE is the MAE of MT-dG minus that of the comparator. "
        r"Negative values favor MT-dG. MAEs, differences and their 95\% mutant-bootstrap "
        r"intervals are in kJ mol$^{-1}$.}\label{tab:allbench}",
        r"\fontsize{11}{14.5}\selectfont",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrcrc@{}}",
        r"\toprule",
        r"Model & $R^2$ & MAE & 95\% interval & $\Delta$MAE & 95\% interval\\",
    ]
    for (temp, target), methods in PANELS.items():
        frame = scores[(scores.temperature == temp) & (scores.target == target)].set_index("method")
        latex = r"\Delta G" if target == "dG" else r"\Delta\Delta G"
        task = "Folding" if target == "dG" else "Mutation"
        title = f"{temp} K, {task} " + "$" + latex + "$"
        if temp == 300:
            title += " (extrapolated)"
        rows.extend([r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\textbf{{{title}}}}}\\[2pt]"])
        for method, row in frame.sort_values("mae", kind="stable").iterrows():
            if method == "MT-dG":
                delta, interval = "---", "---"
            else:
                pair = differences.loc[(temp, target, method)]
                delta = f"${pair.mae_difference:.2f}$"
                interval = f"$[{pair.low:.2f}, {pair.high:.2f}]$"
            rows.append(f"{method} & ${row.r2:.3f}$ & {row.mae:.3f} & "
                        f"$[{row.low:.2f}, {row.high:.2f}]$ & {delta} & {interval}" + r"\\")
        lines = [rf"\benchtarget{{{title}}}"]
        for method, mae in frame.loc[["MT-dG", *methods], "mae"].sort_values(kind="stable").items():
            label = method.replace(" / ", ", ").replace("fresh task network", "fresh task weights")
            value = f"{mae:.2f}"
            if method == "MT-dG":
                value = rf"\textbf{{{value}}}"
            lines.append(f"{label} & {value}" + r"\\")
        layout = layout.replace(f"%ROWS_{temp}_{target}%", "\n".join(lines))
    (figures / "benchmark_comparison.tex").write_text(layout)
    rows.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table}"])
    (tables / "all_benchmark_scores.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data/benchmark")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    write_outputs(args.output, *score(args.data))
