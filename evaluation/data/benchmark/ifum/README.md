# IFUM · folding ΔG at 340 K

**Input** — Use each peptide’s sequence and one folded structure. Freeze ProtT5 and ESM-IF1. Use the [absolute folds](../splits.json), including WT.

1. Convert folding ΔG to unfolding kcal/mol by dividing by −4.184. Build training ensemble targets from carbonyl carbon coordinates using RT at 340 K.
2. **Fine-tune.** Load the published IFUM weights and update all 11 task layers.
3. **Train fresh.** In a separate run, initialize the same 11 layers at random. Keep the same embeddings and loss.
4. For each initialization, test 20 settings × nine seeds. Use AdamW, batches of eight, cosine restarts every 20 epochs and the published loss (Gaussian ΔG loss, 100× ensemble loss and sequence cross-entropy).
5. Select each seed’s epoch, including zero, and each start’s settings by validation MSE. Restart each seed from its original initialization and refit on training plus validation for its selected duration.

**Prediction** — Run the held-out inputs through each refit. Multiply the predicted unfolding means by −4.184 and average the nine values per start. Report both starts. For the validation-selected row, use the predictions from the start with lower ensemble validation MSE. In fold 0, train on 25 peptides, validate on eight, refit on 33 and predict five. The released start won on validation MSE (6.14 vs 6.86).

[Exact settings](settings.json) · [Benchmark protocol](../README.md) · [Saved predictions](../predictions.csv)

[Archive](../refit_materials.zip) under `artifacts/results/` — `ifum_published_340/` and `static_initialization_340/ifum/`.
