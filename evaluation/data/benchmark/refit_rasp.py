"""Refit one 300 or 340 K RaSP member on CPU from the distributed prepared inputs."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch


def run(fold, member, atol, temperature=300):
    data = Path(__file__).resolve().parent
    campaign = f"artifacts/results/native_stability_{temperature}K"
    job = f"rasp/fold{fold}/member{member}"
    with TemporaryDirectory() as temp, ZipFile(data / "refit_materials.zip") as archive:
        root = Path(temp)
        work = root / campaign
        selection = json.loads(archive.read(campaign + "/rasp/selection.json"))
        recipe = selection["winners"][str(fold)]
        needed = ["protocol.json", "rasp/selection.json", "rasp_features.npz", "labels.csv",
                  f"{job}/inner{recipe}.json", "code/stability_benchmark.py",
                  "code/stability_models.py", "code/stability_uncertainty.py"]
        if temperature == 340:
            needed.append("code/run.py")
        for item in needed:
            archive.extract(campaign + "/" + item, root)
        archive.extract("paper_one/external/rasp/colab_additonals/cavity_model.py", root)
        expected = json.loads(archive.read(f"{campaign}/{job}/refit.json"))
        sys.path.insert(0, str(work / "code"))
        if temperature == 340:
            # The original wrapper switches the shared trainer to direct 340 K labels.
            from run import core as bench
            assert bench.TARGET_TEMPERATURE == 340 and bench.LABEL_COLUMN == "ddg"
        else:
            import stability_benchmark as bench
        bench.OUT = work
        bench.models.ROOT = root
        protocol = json.loads((work / "protocol.json").read_text())
        assert protocol["target"].startswith(f"{temperature} K ")
        assert bench.digest(work / "labels.csv") == protocol["inputs"]["labels.csv"]
        torch.set_num_threads(1)
        result = {}
        # Collect the final record without persisting a second set of refit artifacts.
        bench.write = lambda path, record: result.update(record)
        bench.fit(dict(arm="rasp", fold=fold, member=member), "refit")
        assert result["epochs"] == expected["epochs"]
        assert result["fitted_mutants"] == expected["fitted_mutants"]
        assert result["test_mutants"] == expected["test_mutants"]
        assert np.isfinite(result["prediction"]).all()
        print(f"{temperature} K, fold {fold}, member {member}, {result['epochs']} epochs. "
              f"Maximum held-out difference {np.max(np.abs(np.subtract(result['prediction'], expected['prediction']))):.6g} kJ/mol.")
        if atol is not None:
            np.testing.assert_allclose(result["prediction"], expected["prediction"], atol=atol, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperature", type=int, choices=(300, 340), default=300)
    parser.add_argument("--fold", type=int, choices=range(8), default=0)
    parser.add_argument("--member", type=int, choices=range(10), default=0)
    parser.add_argument("--atol", type=float, help="Optional absolute agreement threshold in kJ/mol")
    args = parser.parse_args()
    run(args.fold, args.member, args.atol, args.temperature)
