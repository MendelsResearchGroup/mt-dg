"""Check disjoint refit/test memberships and recover ensembles and energy differences."""
from pathlib import Path
from zipfile import ZipFile
import io
import json

import numpy as np
import pandas as pd


def verify(folder):
    scores = pd.read_csv(folder / "predictions.csv").set_index(["temperature", "target", "method", "mutant"])
    splits = json.loads((folder / "splits.json").read_text())
    with ZipFile(folder / "refit_materials.zip") as archive:
        prefix = "artifacts/results/"
        def read(path):
            return archive.read(prefix + path)

        def record(path):
            return json.loads(read(path))

        def compare(temp, target, method, names, prediction):
            keys = [(temp, target, method, n) for n in names]
            np.testing.assert_allclose(scores.loc[keys, "prediction"], prediction, atol=2e-6, rtol=0)

        init = record("static_initialization_340/initialization_selection.json")["choices"]
        for f in range(8):
            for arm, name, target, scheme, release in [
                ("ifum", "IFUM", "dG", "absolute", "ifum_published_340"),
                ("thermompnn", "ThermoMPNN", "ddG", "known_wt", "thermompnn_known_wt_340/thermompnn")
            ]:
                split = splits[scheme][f]
                choice = init[arm][str(f)]
                assert choice["initialization"] == min(choice["ensemble_validation_mse"],
                                                      key=choice["ensemble_validation_mse"].get)
                for key, label, base in [("released", "fine-tuned", release),
                                         ("fresh", "fresh task network", "static_initialization_340/" + arm)]:
                    members = []
                    for seed in range(9):
                        worker = f"{base}/fold{f}/seed{seed}"
                        assert record(worker + "/refit.json")["fitted_mutants"] == split["refit"]
                        with np.load(io.BytesIO(read(worker + "/test.npz"))) as z:
                            assert list(z["mutants"]) == split["test"]
                            members.append(z["prediction"].ravel())
                    value = np.mean(members, axis=0)
                    compare(340, target, name + " / " + label, split["test"], value)
                    if key == choice["initialization"]:
                        compare(340, target, name + " / validation-selected init.", split["test"], value)

            for temp in [340, 300]:
                split = splits["point"][f]
                for base, file, method, count in [
                    (f"native_stability_{temp}K/prostata", "refit", "PROSTATA / notebook", 5),
                    (f"native_stability_{temp}K/rasp", "refit", "RaSP / locally trained", 10),
                    (f"prostata_end_to_end_20261112/{temp}", "refit_selected", "PROSTATA / end-to-end", 5),
                    (f"prostata_end_to_end_20261112/{temp}", "refit_paper_recipe", "PROSTATA / fixed recipe", 5)
                ]:
                    members = []
                    for member in range(count):
                        row = record(f"{base}/fold{f}/member{member}/{file}.json")
                        assert row["fitted_mutants"] == split["refit"] and row["test_mutants"] == split["test"]
                        members.append(row["prediction"])
                    ensemble = np.sort(members, axis=0)[4] if count == 10 else np.mean(members, axis=0)
                    compare(temp, "ddG", method, split["test"], np.asarray(ensemble).ravel())
        settings = json.loads((folder / "mt-dg/settings.json").read_text())
        pairs = settings["seed_pairs"]
        assert pairs == [[ae, head] for ae in range(3) for head in range(3)]
        for temp, target, scheme in [(340, "dG", "absolute"), (340, "ddG", "point"), (300, "ddG", "point")]:
            task = f"{temp}_{target}"
            selection = record(f"mt_dg/{task}/selection.json")["folds"]
            with np.load(folder / f"mt_dg_{task}.npz") as z:
                names = list(z["mutants"])
                assert sorted(names) == sorted(n for fold in splits[scheme] for n in fold["test"])
                members = z["individual_predictions"]
                assert members.shape == (9, len(names), 1)
                for f, split in enumerate(splits[scheme]):
                    row = record(f"mt_dg/{task}/fold{f}.json")
                    for part in ("train", "validation", "refit", "test"):
                        assert row[part] == split[part]
                    choice = selection[str(f)]
                    losses = choice["validation_mse"]
                    winner = choice["grid_index"]
                    assert winner == int(min(losses, key=losses.get))
                    cfg = settings["tasks"][task]["folds"][str(f)]
                    assert row["settings"] == choice["grid"][winner] == {
                        k: v for k, v in cfg.items() if k != "epochs"
                    }
                    idx = [names.index(n) for n in row["test"]]
                    assert len(row["members"]) == len(pairs)
                    for i, member in enumerate(row["members"]):
                        assert member["seed_pair"] == pairs[i]
                        best, stop = np.inf, None
                        for epoch, mse in member["validation_epoch_mse"]:
                            if mse < best - 1e-7:
                                best, stop = mse, epoch
                        assert stop == member["epochs"] == cfg["epochs"][i]
                        np.testing.assert_allclose(member["prediction"], members[i, idx, 0], atol=2e-6, rtol=0)
                np.testing.assert_allclose(members.mean(0), z["prediction"], atol=2e-6, rtol=0)
                compare(temp, target, "MT-dG", names, z["prediction"][:, 0])

        native = "native_stability_300K"
        released = [record(f"{native}/prostata_native/member{i}.json") for i in range(5)]
        assert all(row["names"] == released[0]["names"] for row in released)
        compare(300, "ddG", "PROSTATA / released", released[0]["names"],
                np.mean([row["prediction"] for row in released], axis=0))
        with np.load(io.BytesIO(read(native + "/rasp_published_members.npz"))) as z:
            compare(300, "ddG", "RaSP / released", z["mutants"], np.sort(z["prediction"], axis=0)[4])

        for fold in splits["point"]:
            for n in fold["test"]:
                base = "extrapolated_300K"
                diff = read(f"{base}/foldx/{n}/Dif_WT_Repair.fxout").decode().splitlines()
                repeats = [float(line.split()[1]) for line in diff if line.startswith("WT_Repair_")]
                assert len(repeats) == 5
                compare(300, "ddG", "FoldX", [n], [np.mean(repeats)*4.184])
                raw = read(f"{base}/rosetta/{n}/mutation.ddg").decode().splitlines()
                scores_by_state = [[float(row.split()[3]) for row in raw
                                    if row.startswith("COMPLEX:") and row.split()[2].startswith(state)]
                                   for state in ["WT_", "MUT_"]]
                wt, mut = scores_by_state
                assert len(mut) == len(wt) == 3
                compare(300, "ddG", "Rosetta Cartesian-ddG", [n], [(np.mean(mut)-np.mean(wt))*4.184/2.94])
    print("Verified all ensemble predictions, refit memberships and raw FoldX/Rosetta differences.")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
