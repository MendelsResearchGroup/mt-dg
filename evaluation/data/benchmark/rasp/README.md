# RaSP · ΔΔG at 340 and 300 K

**Input** — Encode the WT environment of the mutated residue with the frozen cavity encoder. Append WT and mutant residue identities. Use the [point folds](../splits.json).

1. Divide ΔΔG by 4.184 to get x in kcal/mol. Transform the target with sigmoid(0.4 × (x − 3)).
2. **Train fresh.** For each temperature, initialize ten stability networks at random. Test six Adam settings using full-batch absolute error on the transformed targets.
3. Select each network’s epoch and the ensemble setting by validation MSE in kJ/mol. Restart the ten networks and refit on training plus validation for their selected durations.
4. **Released, 300 K only.** Use the ten published networks unchanged. Skip local fitting.

**Prediction** — Invert the transform for each output and multiply by 4.184. Sort the ten predictions for each mutant and take the fifth smallest, the lower median. The [refit script](../refit_rasp.py) repeats one member.

[Exact settings](settings.json) · [Benchmark protocol](../README.md) · [Saved predictions](../predictions.csv)

[Archive](../refit_materials.zip) under `artifacts/results/` — `native_stability_{340,300}K/rasp/` and `native_stability_300K/rasp_published_members.npz`.
