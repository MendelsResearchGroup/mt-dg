# MT-dG Chignolin

Code for *Learning Conformational Free-Energy Differences from Short Multitemperature Molecular Dynamics Simulations*. MT-dG predicts folding free energy for CLN025 and 37 point mutants. Its frame autoencoder encodes residue distances, angles and whole-system potential energy into eight coordinates. The predictor summarizes the learned frame features by their mean and variance across both starting conformations, then pools across simulation temperatures with attention conditioned on the requested temperature.

## Reproduce the paper figures and scores

Use Python 3.10 or later. Obtain the paper's **Supporting Data S1** archive, named `MT-dG-supporting-data-S1.zip`. Its SHA-256 for this release is `3b5b95dcc5ad2b4f8993a039c80df596275dc3e24b84bbd11fa4c1900c2da252`. The commands below use its data with the evaluation code in this repository. Run them from the repository root.

```sh
python -m pip install -r requirements.txt
unzip /path/to/MT-dG-supporting-data-S1.zip 'data/*' -d evaluation
mkdir -p evaluation/figures
python evaluation/verify_trajectory_results.py
python evaluation/verify_members.py
python evaluation/plot_figure2.py
python evaluation/plot_benchmark_reference_lines.py
python evaluation/plot_melting_temperatures.py
python evaluation/plot_starting_conditions.py
python evaluation/plot_training_history.py
```

Figure 2 compares one folded structure, trajectories at the target temperature, and the original multitemperature trajectories. Both trajectory designs use 200 ns of production per sequence. The target-temperature design uses independent replicas with additional pre-production relaxation. The original multitemperature ensemble reached mean within-temperature R² of 0.759 and MAE of 1.101 kJ/mol. The trajectory verifier also checks the temperature/label-budget heat map, site-selection draws, and descriptor controls.

The benchmark verifier checks member predictions, train/test membership and FoldX/Rosetta energy differences. The Figure 3 script writes a LaTeX figure and tables to `evaluation/figures/` and `evaluation/tables/`. The 300 K mutation-effect references are extrapolated.

## Refit the multitemperature predictor

The supervised refit starts from the original frozen AE latent banks. These are external inputs, separate from Supporting Data S1. The [recipe](mtdg/recipe.json) specifies the split membership, temperatures, head settings and expected SHA-256 for each latent file. A full evaluation uses eight folds, three encoder seeds and three predictor seeds. To fit a single member:

```sh
python -m mtdg.train_member --latents /path/to/tuned_energy_latents/all \
  --output refits --fold 1 --ae-seed 0 --head-seed 0
```

The command selects the stopping epoch using validation MSE, refits on the training and validation sequences, and saves held-out predictions in kJ/mol. The model is in [model.py](mtdg/model.py). The [autoencoder](mtdg/autoencoder.py), [descriptor preprocessing](mtdg/frame_features.py), and [encoder training and encoding routines](mtdg/train_autoencoder.py) operate upstream on the original structural descriptor and frame-energy banks. Refitting third-party stability predictors requires their upstream software and inputs. Their saved predictions are scored here.
