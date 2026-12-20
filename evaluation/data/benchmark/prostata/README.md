# PROSTATA · ΔΔG at 340 and 300 K

**Input** — Use WT and mutant sequences and the substitution position. Fit each temperature separately on the [point folds](../splits.json).

1. Divide ΔΔG by −4.184 to obtain unfolding kcal/mol. Start all five architectures from pretrained ESM-2 with fresh prediction heads. Run steps 2–4 independently with Adam and squared error, one mutant at a time.
2. **Notebook.** Update only the last three transformer blocks in the outer-product model and all blocks in the other four. Test six settings with OneCycleLR and clip gradient norms at 0.1.
3. **End-to-end.** Update all blocks in all five models. Test 12 settings with 30% linear warmup followed by linear decay. Select member epochs and ensemble settings independently for steps 2 and 3. Restart and refit on training plus validation, retaining the original schedule horizon.
4. **Fixed.** Train all layers on training plus validation for three epochs at a peak rate of 10⁻⁵ with the same warmup and decay, skipping validation selection.
5. **Released, 300 K only.** Load the five published models unchanged. Skip local fitting.

**Prediction** — For each protocol, predict the held-out mutations, multiply by −4.184 and average the five outputs. Fresh heads still use pretrained ESM-2.

[Exact settings](settings.json) · [Benchmark protocol](../README.md) · [Saved predictions](../predictions.csv)

[Archive](../refit_materials.zip) under `artifacts/results/` — `native_stability_{340,300}K/` and `prostata_end_to_end_20261112/`.
