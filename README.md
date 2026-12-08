# MT-dG Chignolin

MT-dG predicts folding free energies for CLN025 and its point mutants from short molecular dynamics trajectories. The [autoencoder](mtdg/autoencoder.py) encodes frame geometry and potential energy. The [predictor](mtdg/model.py) summarizes frames and combines temperatures using attention.

**Reproduce the manuscript scores and main figures** with Python 3.10+ and Supporting Data S1:

```sh
python -m pip install -r requirements.txt
unzip /path/to/MT-dG-supporting-data-S1.zip 'data/*' -d evaluation
mkdir -p evaluation/figures
python evaluation/verify_trajectory_results.py
python evaluation/verify_members.py
python evaluation/plot_figure2.py
python evaluation/plot_benchmark_reference_lines.py
```

Figure 2 compares original multitemperature trajectories with independently relaxed, single-temperature replicas at 200 ns of production per sequence.

**Refit one ensemble member** with the original frozen autoencoder latents and the [training recipe](mtdg/recipe.json):

```sh
python -m mtdg.train_member --latents /path/to/tuned_energy_latents/all \
  --output refits --fold 1 --ae-seed 0 --head-seed 0
```
