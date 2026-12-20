# ThermoMPNN · ΔΔG at 340 K

**Input** — Use the folded WT structure and substitution identity. Freeze ProteinMPNN. In the [known_wt folds](../splits.json), include WT with ΔΔG = 0 in training.

1. Convert ΔΔG to kcal/mol by dividing by 4.184.
2. **Fine-tune.** Load the published task weights and update the light-attention and output layers.
3. **Train fresh.** In a separate run, initialize those layers at random. Keep the same frozen ProteinMPNN weights.
4. For each initialization, test 20 settings × nine seeds. Use AdamW and full-batch MSE. Halve the learning rate when validation MSE plateaus.
5. Select each seed’s epoch, including zero, and each start’s settings by validation MSE. Restart from the respective initialization and replay each seed’s selected learning-rate schedule on training plus validation.

**Prediction** — Score each held-out substitution, multiply by 4.184 and average the nine predictions per start. Report both starts and the one with lower ensemble validation MSE. Each refit record contains its learning rates.

[Exact settings](settings.json) · [Benchmark protocol](../README.md) · [Saved predictions](../predictions.csv)

[Archive](../refit_materials.zip) under `artifacts/results/` — `thermompnn_known_wt_340/thermompnn/` and `static_initialization_340/thermompnn/`.
