# MT-dG

**[Read the preprint on bioRxiv](https://www.biorxiv.org/content/10.64898/2026.12.15.774273v1)**

Code and data for *Learning Conformational Free-Energy Differences from Short Multitemperature Molecular Dynamics Simulations*. The dataset covers CLN025 and 37 point mutants at 340–520 K.

The reference folding free energies (ΔG) come from the parallel tempering MD simulations reported by [Medaparambath, Zhilkin and Mendels (2026)](https://doi.org/10.1021/acs.jcim.6c00674), with linear interpolation between temperatures where needed.

| Figure 2 predictor | Input per sequence | Mean R² | MAE (kJ/mol) |
|---|---|---:|---:|
| [Static MLP](mtdg/static.py) | One energy-minimized folded structure, reused at every target temperature. | 0.250 | 2.078 |
| [Single-temperature MT-dG](mtdg/trajectory.py) | Ten independent folded/extended trajectory pairs at the target temperature. | 0.476 | 1.655 |
| [Multitemperature MT-dG](mtdg/trajectory.py) | One folded/extended trajectory pair at each of ten temperatures. | 0.737 | 1.147 |

Both trajectory models use the same [predictor](mtdg/model.py). It encodes each frame, computes the mean and variance of the learned frame features within each pair, and uses attention over the ten pair summaries. Each uses 200 ns per sequence. Figure 2a,b uses target-temperature labels only. Scores are computed across held-out peptides at each temperature and averaged over the ten temperatures. They describe the supplied trajectories.

Figure 2d,e uses all ten label temperatures. Each source contributes one original pair plus enough independent pairs to give ten separate summaries per sequence. The [refit records](evaluation/data/heatmap_refits.csv) cover the 1, 2 and 5 source columns. They retain the selected settings and use validation MSE for stopping (2,000 epochs maximum, patience 350). The ten-source column uses only the original pairs.

[Figure 2 predictions (CSV)](evaluation/data/figure2_predictions.csv) contains 380 rows, one per sequence and temperature. For the fixed-budget comparison, use the two columns ending in `_target_label`. Compute R² and mean absolute error (kJ/mol) at each temperature, then average each metric over the ten temperatures.

[SI Section 2.3 position holdout](evaluation/data/position_holdout) compares the three predictors on seven held-out positions using labels at all ten temperatures.

## Licensing

The original MT-dG code is available under the [PolyForm Noncommercial License 1.0.0](LICENSES/PolyForm-Noncommercial-1.0.0.txt).
The project's original data, trained MT-dG weights and documentation are available under [CC BY-NC 4.0](LICENSES/CC-BY-NC-4.0.txt), including the data and weights in the [paper-inputs-v1 release](https://github.com/MendelsResearchGroup/mt-dg/releases/tag/paper-inputs-v1).
Third-party materials retain their own terms. See [LICENSE](LICENSE) for the scope, attribution and RaSP exception.

## Citation

Alexander Zhilkin, Liad Habot and Dan Mendels. *Learning Conformational Free-Energy Differences from Short Multitemperature Molecular Dynamics Simulations*. bioRxiv, 2026. [doi:10.64898/2026.12.15.774273](https://doi.org/10.64898/2026.12.15.774273).

See [CITATION.cff](CITATION.cff) for the author ORCID identifiers and preferred citation. Please include the commit or release used in your analysis.

## Reproduce the figures and scores
Open [the worked notebook](evaluation/paper_figures.ipynb) in JupyterLab to follow one 340 K training example and reproduce Figures 1–2 and Table 1. Set `RETRAIN = True` to train both networks with the released multitemperature inputs.

The pinned environment uses CPython 3.10.13 on Linux x86-64 and includes JupyterLab and CPU-only PyTorch. Run these commands from the repository root to reproduce the main and SI figures and benchmark tables.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-linux-cpu.txt
mkdir -p evaluation/figures evaluation/tables
python evaluation/verify_trajectory_results.py
python evaluation/verify_members.py
for script in evaluation/plot_*.py; do python "$script"; done
```

The [evaluation data](evaluation/data) include the reference grid, held-out predictions and Supporting Data S1 inputs. The [WT PDB](data/WT.pdb), [38 minimized structures and descriptors](data/static), and [eight folds](mtdg/recipe.json) are included. To refit the static nine-seed ensemble for one fold, run `python -m mtdg.static --target 340 --fold 0`. Add `--search` to repeat the 36-setting validation search.

## Run MT-dG from frame descriptors

Download the desired archive from [paper inputs v1](https://github.com/MendelsResearchGroup/mt-dg/releases/tag/paper-inputs-v1). Each contains the original sampled geometry and whole-system energy values, mutant ordering, frozen encoders, and fitted predictor weights. For example:

```sh
unzip single-340.zip -d inputs/single-340
python -m mtdg.trajectory --inputs inputs/single-340 --target 340 --fold 0 --ae-seed 0 --head-seed 0
```

Use `multi.zip` for the ten-temperature trajectories. Add `--refit` to repeat validation stopping and supervised refitting. For the all-label multitemperature comparison in the SI, replace `--target 340` with `--all-labels`. Each held-out prediction averages three encoder seeds × three predictor seeds. The [data notes](data/README.md) describe the array layouts and checksums.
