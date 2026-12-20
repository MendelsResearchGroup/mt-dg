# Reproduce the CLN025 protein-stability comparison

Run the following commands from the repository root. Both commands use NumPy and pandas (tested with 2.2.6 and 2.3.0).

```bash
python evaluation/plot_benchmark_reference_lines.py
python evaluation/verify_members.py
```

The first command rebuilds Table 1, the SI table and paired bootstrap intervals. The second checks fold membership, initialization choices, MT-dG settings and stopping epochs, ensemble predictions and raw FoldX and Rosetta scores.

## Training and prediction

Each folder contains a step-by-step protocol and `settings.json`. Grid indices and folds start at zero. Epochs follow the listed member order.

| Method | Target | Runs |
|---|---|---|
| [IFUM](ifum/) | 340 K ΔG | Fine-tuned, fresh task network, validation-selected start |
| [ThermoMPNN](thermompnn/) | 340 K ΔΔG | Fine-tuned, fresh task network, validation-selected start |
| [PROSTATA](prostata/) | 340 and 300 K ΔΔG | Notebook, end-to-end, fixed, released at 300 K |
| [RaSP](rasp/) | 340 and 300 K ΔΔG | Fresh stability networks, released at 300 K |
| [FoldX](foldx/) | 300 K ΔΔG | Repair and paired energy calculation |
| [Rosetta](rosetta/) | 300 K reference ΔΔG | WT relaxation and Cartesian ΔΔG |
| [MT-dG](mt-dg/) | All three tasks | Nine-member trajectory ensemble |

1. Use folding ΔG for WT and 37 mutants or ΔΔG = ΔG(mutant) − ΔG(WT) for the 37 mutants. Positive ΔΔG indicates destabilization. For 300 K, fit a constant-heat-capacity curve to each peptide’s 25 [reference values](reference_grid.csv), evaluate at 300 K and subtract WT.
2. Use the [eight sequence folds](splits.json) and only the target temperature’s labels. For tuned models, choose each member’s epoch and the ensemble settings by validation MSE. Refit on training plus validation before predicting the held-out peptides.
3. Pool one [prediction](predictions.csv) per peptide per method and task. Report R² and MAE in kJ/mol. Mutation IDs start at zero and structure residue numbers at one.

We did not exhaustively screen upstream pretraining sets for homologs.

## Inputs, weights and full model reruns

[Refit materials](refit_materials.zip) includes the paper’s training records, method adapters, structures, prepared features, reference labels and raw FoldX and Rosetta outputs. [Prediction sources](prediction_sources.json) lists the source hashes. Some original scripts use cluster paths. The archive supports score verification. Full retraining also needs the inputs below.

| Method | Version or external requirement |
|---|---|
| IFUM | [Author source and weights at the frozen revision](https://github.com/HParklab/IFUM/tree/383d8233990c899b3bb88e276a90375dea4b0311). Use the 340 K adaptation in the frozen runner. Prepared embeddings and their hashes are included. |
| ThermoMPNN | [Frozen author implementation](https://github.com/Kuhlman-Lab/ThermoMPNN/tree/370f76ec62bd929f7425e311d8df04a0d094990f). Supply the released task and ProteinMPNN weights specified by the protocol. |
| PROSTATA | [Frozen author notebook](https://github.com/AIRI-Institute/PROSTATA/tree/81b109f155ddde67b778fec169d1048e6a060213). The archive includes URLs and SHA-256 hashes for the five released weights and the end-to-end environment and base-weight manifest. Each final fitted model has a saved hash. Fresh fits require the upstream ESM-2 weights. |
| RaSP | [Released method and implementation](https://elifesciences.org/articles/82593). The protocol pins revision f587f0dfe1fd7526bbb51874e9287051b7178271. Cavity and task weight hashes are recorded in the RaSP input provenance. The archive includes the upstream downstream-network source and its license. |
| FoldX | Supply the FoldX executable and resources. The archive contains mutation inputs, commands and paired differences. [BuildModel documentation](https://foldxsuite.crg.eu/command/BuildModel) |
| Rosetta | Supply Rosetta and its database. The archive contains the selected WT structure, relaxation script, commands, seeds and scores. [Cartesian-ddG documentation](https://docs.rosettacommons.org/docs/latest/cartesian-ddG) |

To refit one RaSP member from the prepared features, run either command with CPU PyTorch. The 340 K RaSP and PROSTATA notebook fits use `native_stability_340K/code/run.py` to switch the shared trainer to the direct `ddg` labels.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python evaluation/data/benchmark/refit_rasp.py --temperature 300 --fold 0 --member 0
python evaluation/data/benchmark/refit_rasp.py --temperature 340 --fold 0 --member 0
```

The script verifies fold membership and training duration, then reports the largest absolute difference from archived predictions. CPU refits of this member differed by 0.0071 kJ/mol at 300 K and 0.1473 kJ/mol at 340 K. Use `--atol` to enforce a tolerance.

Training all trajectory comparators from scratch additionally requires the original MD descriptor banks and fold-specific encoder artifacts. The scoring bundle includes member predictions and fold settings. Rebuilding the original population-derived ΔG grid itself also requires its upstream sampling and population-analysis provenance. The exact grid used for every score is included.
