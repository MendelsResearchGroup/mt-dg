# Rosetta 3.15 · Cartesian ΔΔG

**Input** — Use the folded WT PDB and each substitution. Rosetta receives no labels or temperature. The 300 K designation comes from the comparison reference.

1. Run 20 unconstrained Cartesian WT relaxations with the archived `cart2.script`. Use `ref2015_cart` and a 9 Å cutoff throughout.
2. Keep the WT structure with the lowest total Rosetta score. The archived run selected seed 1001.
3. Write each substitution with its one-based residue number to `mutation.txt`. Run `cartesian_ddg` for three forced rounds with the mutation’s recorded seed.
4. Read the three mutant and three WT total scores from `mutation.ddg`.

**Prediction** — Compute (mean mutant score − mean WT score) × 4.184 / 2.94 in kJ/mol. Score the same value whenever that mutant is held out.

[Exact settings](settings.json) · [Benchmark protocol](../README.md) · [Saved predictions](../predictions.csv)

[Archive](../refit_materials.zip) under `artifacts/results/` — `extrapolated_300K/rosetta/`.
