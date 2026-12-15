"""Validate released MT-dG ensemble predictions and regenerate matched control scores."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def scores(y, prediction):
    error = prediction - y
    r2 = 1 - np.square(error).sum(axis=-2) / np.square(y - y.mean(axis=0)).sum(axis=0)
    return r2, np.abs(error).mean(axis=-2)


def main():
    data = HERE / 'data'
    figure = pd.read_csv(data / 'figure2_predictions.csv').pivot(index='mutant', columns='temperature_K')
    refs = figure['reference']
    # Figure 2 uses separate pairs. The older pooled controls have different scores.
    with np.load(HERE.parent / 'data/single_temperature_members.npz') as single:
        single_mean = single['predictions'].mean(0)
        expected = figure['target_temperature_target_label'].loc[single['mutants'], single['temperatures']]
        np.testing.assert_allclose(single_mean, expected, rtol=0, atol=2e-6)
    for column in ('target_temperature_target_label', 'ten_temperatures_target_label', 'ten_temperatures_all_labels'):
        r2, mae = scores(refs.to_numpy(), figure[column].to_numpy())
        print(f'{column}: mean R² {r2.mean():.3f}, MAE {mae.mean():.3f} kJ/mol')
    rows = []
    panels = json.loads((data / 'panel_splits.json').read_text())
    for path in sorted((data / 'trajectory_controls').glob('*.npz')):
        name = path.stem
        with np.load(path) as z:
            names = list(z['mutants'])
            y = z['truth']
            prediction = z['prediction']
            members = z['individual_predictions']
        assert len(names) == len(set(names))
        assert members.shape == ((3 if name in panels else 9), *y.shape)
        assert np.isfinite(members).all()
        np.testing.assert_allclose(members.mean(axis=0), prediction, rtol=0, atol=2e-6)
        if name.startswith('target_only_multi_'):
            target = int(name.split('_')[-1])
            expected = figure['ten_temperatures_target_label'].loc[names, target]
            np.testing.assert_allclose(prediction.ravel(), expected, rtol=0, atol=2e-6)
        if name == 'main':
            np.testing.assert_allclose(prediction, figure['ten_temperatures_all_labels'].loc[names], rtol=0, atol=2e-6)
        if name in panels:
            split = panels[name]
            assert set(names) == set(split['test'])
            assert set(names).isdisjoint(split['refit'])
            assert len(split['refit']) == 8 and set(split['refit']) == set(split['train'] + split['validation'])
        ref = refs.loc[names]
        if name.startswith('mutation_'):
            temp = int(name.rsplit('_', 1)[1])
            benchmark = pd.read_csv(data / 'benchmark/predictions.csv')
            subset = benchmark[(benchmark.temperature == temp) & (benchmark.target == 'ddG') & (benchmark.method == 'MT-dG')].set_index('mutant')
            expected = subset.loc[names, ['truth']].to_numpy()
            targets = [temp]
        else:
            targets = [int(name.rsplit('_', 1)[1])] if y.shape[1] == 1 else list(ref.columns)
            expected = ref[targets].to_numpy()
        np.testing.assert_allclose(expected, y, rtol=0, atol=2e-6)
        r, m = scores(y, prediction)
        ri, mi = scores(y, members)
        for j, temp in enumerate(targets):
            rows.append([name, temp, len(names), len(members), r[j], m[j], ri[:, j].mean(), mi[:, j].mean()])
    result = pd.DataFrame(rows, columns=['condition','temperature_K','sequences','members','R2','MAE','mean_member_R2','mean_member_MAE'])
    supplied = pd.read_csv(data / 'trajectory_scores.csv')
    pd.testing.assert_frame_equal(result, supplied, check_exact=False, atol=2e-6, rtol=1e-6)
    panel_rows = result[result.condition.isin(panels)].groupby('condition')[['R2','MAE']].mean()
    assert len(panel_rows) == len(panels) == 72
    for draw in range(24):
        groups = [panels[f'panel_{draw}_{policy}']['test'] for policy in ['random','site_balanced','site_representative']]
        assert groups[0] == groups[1] == groups[2] and 20 <= len(groups[0]) <= 24
    grid = pd.read_csv(data / 'aligned_matrix.csv', dtype={'initial_training_mutants':str})
    ensemble = result.groupby('condition')[['R2','MAE']].mean()
    for row in grid.itertuples():
        n, k = row.initial_training_mutants, row.source_temperatures
        arms = [f'k{k}_n{n}_draw{i}' for i in range(1 if n == 'full' else 2)]
        if n == 'full' and k == 10:
            arms = ['main']
        metric = 'MAE' if row.metric == 'mae' else 'R2'
        np.testing.assert_allclose(ensemble.loc[arms,metric].mean(), row.value, atol=2e-6, rtol=0)
    print(f'Verified {len(ensemble)} conditions, 24 heat-map cells and 24 matched panel draws.')
    for policy in ['random','site_balanced','site_representative']:
        print(policy, panel_rows[panel_rows.index.str.endswith("_"+policy)].mean().round(3).to_dict())


if __name__ == '__main__':
    main()
