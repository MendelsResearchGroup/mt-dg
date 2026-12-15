# Reproduce the CLN025 protein-stability comparison

Run the following commands from the repository root. Both commands use NumPy and pandas (tested with 2.2.6 and 2.3.0).

```bash
python evaluation/plot_benchmark_reference_lines.py
python evaluation/verify_members.py
```

The first command reconstructs all 21 ensemble scores, checks the reference for every mutant, and writes the editable LaTeX for Table 1 (`evaluation/figures/benchmark_comparison.tex`), the SI table, full-precision scores and paired differences (MT-dG minus each comparator). Each bootstrap sample draws mutants with replacement, using the same indices for every method within a panel. It conditions on the fitted models and reference curves. The second command verifies the training-plus-validation and test identities in the saved refits, the fold-by-fold initialization choices, and each ensemble prediction. It also reads the five original FoldX differences and three Rosetta WT/mutant rounds for every mutation.

## Which comparisons answer which question?

| Task | Variants | Method inputs and labels |
|---|---:|---|
| Absolute folding ΔG at 340 K | 38 including WT | IFUM receives a folded structure and sequence for each variant and trains on 340 K. MT-dG uses multitemperature MD trajectories and only 340 K training labels. |
| Folding ΔΔG at 340 K | 37 point mutants | Locally fitted methods use 340 K labels and the same held-out mutants. ThermoMPNN includes the known WT with zero effect in training. The other mutation-effect fits omit it. |
| Folding ΔΔG at 300 K | 37 point mutants | Extrapolate each variant's 25-point simulation reference, then subtract WT. Released neural predictors, FoldX and Rosetta use no local labels. Locally trained models fit this extrapolated target. |

The mutation IDs index the sequence from zero (T7G is residue 8 in the structure). The supplied mutation manifest gives both conventions. Positive ΔΔG denotes destabilization. PROSTATA notebook and end-to-end are distinct local training protocols. The fixed-recipe control uses three epochs and no validation search over settings. Generalization is within CLN025. Upstream pretraining sets have not been exhaustively screened for homologs across all methods.

## Inputs, weights and full model reruns

`refit_materials.zip` preserves the project-relative paths of the frozen protocols, selection and refit records, author-side adapters, mutation mapping, reference labels, WT and mutant structures, prepared IFUM embeddings and RaSP features. It includes per-member results and raw FoldX/Rosetta outputs with command arguments. `prediction_sources.json` identifies each source prediction file by SHA-256. The per-method READMEs and frozen protocols in the archive specify the fitting command, software inputs and seeds. The original cluster launchers contain absolute project, interpreter and scheduler paths that require mapping on another machine.

| Method | Version or external requirement |
|---|---|
| IFUM | [Author source and weights at the frozen revision](https://github.com/HParklab/IFUM/tree/383d8233990c899b3bb88e276a90375dea4b0311). Use the 340 K adaptation in the frozen runner. Prepared embeddings and their hashes are included. |
| ThermoMPNN | [Frozen author implementation](https://github.com/Kuhlman-Lab/ThermoMPNN/tree/370f76ec62bd929f7425e311d8df04a0d094990f). Supply the released task and ProteinMPNN weights specified by the protocol. |
| PROSTATA | [Frozen author notebook](https://github.com/AIRI-Institute/PROSTATA/tree/81b109f155ddde67b778fec169d1048e6a060213). The archive includes URLs and SHA-256 hashes for the five released weights and the end-to-end environment and base-weight manifest. Each final fitted model has a saved hash. Fresh fits require the upstream ESM-2 weights. |
| RaSP | [Released method and implementation](https://elifesciences.org/articles/82593). The protocol pins revision f587f0dfe1fd7526bbb51874e9287051b7178271. Cavity and task weight hashes are recorded in the RaSP input provenance. The archive includes the upstream downstream-network source and its license. |
| FoldX | Supply the authors' FoldX 5.1 executable and resources. RepairPDB precedes five BuildModel runs at 300 K. The per-mutation inputs, command lines and paired raw differences are archived. [BuildModel documentation](https://foldxsuite.crg.eu/command/BuildModel) |
| Rosetta | Supply Rosetta 3.15 and its database. The archive includes the selected WT structure, relaxation script, commands, seeds and score files for three forced rounds per mutant. Divide the mutant-minus-WT difference by 2.94 before converting to kJ/mol. [Cartesian-ddG documentation](https://docs.rosettacommons.org/docs/latest/cartesian-ddG) |

To repeat one actual 300 K RaSP training run, use the published prepared features and frozen recipe. The command uses CPU PyTorch (original version 2.8.0) and requires no downloaded model weights.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python evaluation/data/benchmark/refit_rasp.py --fold 0 --member 0
```

On a fresh CPU refit of fold 0, member 0, the largest absolute deviation from the archived predictions was 0.0071 kJ/mol across four mutants. The command reports this difference; an optional `--atol` enforces a user-specified tolerance.

Training all trajectory comparators from scratch additionally requires the original MD descriptor banks and fold-specific encoder artifacts. The scoring bundle contains the trajectory predictions and fold records. Rebuilding the original population-derived ΔG grid itself also requires its upstream sampling and population-analysis provenance. The exact grid used for every score is included.
