# SI Section 2.3 — position holdout

[Predictions](predictions.csv) contains the reference and nine-member mean folding ΔG (kJ/mol) for each of 37 mutants at ten temperatures. All models trained on labels at all ten temperatures. The [seven folds](../position_holdout_protocol.json) hold out every substitution at one zero-based position, validate on the next position and include WT in training. We refit on training plus validation. The [340 K benchmark](../benchmark/position_holdout_340K) is a separate experiment.

| Column | Input | Mean within-temperature R² | MAE (kJ/mol) |
|---|---|---:|---:|
| static | One minimized folded structure | −0.244 | 2.624 |
| single | Ten trajectory pairs at the target temperature | −0.114 | 2.526 |
| multi | One pair at each of ten temperatures | 0.488 | 1.668 |

These scores describe the archived ensemble reported in the manuscript. Run `python evaluation/verify_trajectory_results.py` from the repository root. It averages predictions before scoring across mutants at each temperature, then averages the ten scores.

[Members](members.npz) stores `static` and `single` arrays in member × mutant × temperature order (9 × 37 × 10), with axes `mutants` and `temperatures`. [MT-dG members](../position_holdout_predictions.npz) use the same order in `individual_predictions`.

[Settings](settings.csv) lists the validation-selected controls. Each static MLP predicts all ten values jointly, with per-temperature label scaling. Its recipe indexes [GRID](../../../mtdg/static.py) and members use seeds 0–8. Each single-temperature fit predicts all ten values from one source temperature. Only its matching target enters the table. Its recipe indexes the fold’s 17 settings in the fold file. The nine refit durations follow member order (3 × encoder seed + predictor seed, both 0–2). Recipe indices start at zero.
