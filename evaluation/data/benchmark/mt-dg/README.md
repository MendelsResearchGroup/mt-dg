# MT-dG · folding ΔG and mutation ΔΔG

**Input** — Use ten folded/extended trajectory pairs per peptide, one per simulation temperature from 340 to 520 K. See the [model code](../../../../mtdg/model.py).

1. Use the [absolute folds](../splits.json) for ΔG at 340 K and the point folds for direct ΔΔG fits at 340 and 300 K. For 300 K, train on extrapolated mutation effects using the same trajectories.
2. Encode the frames with three frozen 8D autoencoders. Train three independently initialized predictors per encoder using labels only at the target temperature.
3. Reuse settings selected in earlier validation on the same folds. For ΔG, the Figure 2 search screened 17 settings and compared three finalists. For ΔΔG, the search compared six settings per temperature.
4. Select each final predictor’s stopping epoch by validation MSE. Restart and refit on training plus validation for that duration.

**Prediction** — Query the target temperature and average the nine predictions in kJ/mol. The ΔΔG predictors return the mutation effect directly. Epochs in the settings file follow the listed encoder and predictor seed pairs.

[Exact settings](settings.json) · [Benchmark protocol](../README.md) · [Saved predictions](../predictions.csv)

MT-dG member predictions are in [340 K ΔG](../mt_dg_340_dG.npz), [340 K ΔΔG](../mt_dg_340_ddG.npz) and [300 K ΔΔG](../mt_dg_300_ddG.npz).

[Refit materials](../refit_materials.zip) under `artifacts/results/mt_dg/` pairs each task’s earlier selection scores with the final members’ validation histories, refit epochs, checkpoint hashes and held-out predictions.
