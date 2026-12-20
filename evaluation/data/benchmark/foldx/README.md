# FoldX 5.1 · ΔΔG at 300 K

**Input** — Use the folded WT PDB and one mutation at a time. No training or validation labels are used.

1. Run `RepairPDB` once on WT. Use 300 K, pH 7, ionic strength 0.05 M and `--water=-IGNORE` throughout.
2. Write the mutation from [settings.json](settings.json) to `individual_list.txt`. Run `BuildModel` on the repaired structure with `--numberOfRuns=5`.
3. For each run, subtract the paired WT total energy from the mutant total energy. Check the difference against `Dif_WT_Repair.fxout`.

**Prediction** — Average the five differences and multiply by 4.184 to obtain kJ/mol. Score the same value whenever that mutant is held out.

[Exact settings](settings.json) · [Benchmark protocol](../README.md) · [Saved predictions](../predictions.csv)

[Archive](../refit_materials.zip) under `artifacts/results/` — `extrapolated_300K/foldx/`.
