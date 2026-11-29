import json, pathlib, subprocess, sys
import numpy as np
import pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import dental_cli as cli, compare_curves as cc, dental_history as dh
from fake_engine import FakeEngine

V3 = ROOT.parent / "scripts_last_version" / "augmentation_and_split_paperlike_v3.py"


def test_check_fixed_split_ok_and_fail(fixed_aug, merged, tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "05_check_fixed_split.py"), "--data_dir", str(fixed_aug)], capture_output=True, text=True)
    assert r.returncode == 0 and "RESULTADO: OK" in r.stdout, r.stdout
    rep = json.load(open(fixed_aug / "artifacts" / "check_fixed_split.json")); assert rep["fails"] == []
    bad = tmp_path / "bad"
    subprocess.run([sys.executable, str(V3), "--dataset_dir", str(merged), "--out_dir", str(bad), "--N", "512", "--use_augmentation", "--augment_times", "2"],
                   check=True, capture_output=True)
    subprocess.run([sys.executable, str(ROOT / "04_attach_index_to_existing_fixed_split.py"), "--source_dir", str(merged), "--target_dir", str(bad), "--augment_times", "2"],
                   check=True, capture_output=True)
    r2 = subprocess.run([sys.executable, str(ROOT / "05_check_fixed_split.py"), "--data_dir", str(bad)], capture_output=True, text=True)
    assert r2.returncode == 1 and "DESALINEADAS" in r2.stdout
    nonidx = tmp_path / "noidx"; nonidx.mkdir()
    for f in fixed_aug.glob("[XY]_*.npz"): (nonidx / f.name).write_bytes(f.read_bytes())
    r3 = subprocess.run([sys.executable, str(ROOT / "05_check_fixed_split.py"), "--data_dir", str(nonidx)], capture_output=True, text=True)
    assert r3.returncode == 1 and "index" in r3.stdout


def test_compare_curves_new_and_legacy_runs(fixed_aug, tmp_path):
    runs = []
    for i, m in enumerate(("pointnet", "dgcnn")):
        o = tmp_path / m
        cli.run(m, ["--data_dir", str(fixed_aug), "--out_dir", str(o), "--epochs", "3", "--bootstrap", "10", "--train_eval_n", "8"],
                engine_factory=lambda a, C, i=i: FakeEngine(C, seed=i))
        runs.append(f"{m}={o}")
    leg = tmp_path / "legacy"; leg.mkdir()                          # corrida estilo patch_v2: solo history.json + test_metrics_filtered.json
    json.dump({"train_loss": [2, 1.5, 1.2], "val_loss": [2.1, 1.7, 1.5], "train_d21_f1": [.1, .3, .5], "val_d21_f1": [.1, .25, .4],
               "train_f1_macro": [.1, .2, .3], "val_f1_macro": [.1, .2, .25]}, open(leg / "history.json", "w"))
    json.dump({"f1_macro": 0.5, "d21_f1": 0.6, "n_valid_samples": 89}, open(leg / "test_metrics_filtered.json", "w"))
    runs.append(f"antiguo={leg}")
    out = tmp_path / "cmp"
    rows = cc.main(["--runs", *runs, "--out_dir", str(out), "--metrics", "d21_f1,f1_macro,loss"])
    assert {r["run"] for r in rows} == {"pointnet", "dgcnn", "antiguo"}
    assert [r["scripts"] for r in rows] == ["definitivo", "definitivo", "legado"]
    for f in ("overlay_val_d21_f1.png", "overlay_val_loss.png", "comparison.csv", "comparison.md"):
        assert (out / f).exists(), f
    assert "legado" in (out / "comparison.md").read_text()
    assert len(list((out / "per_model").glob("*_d21_f1.png"))) == 3


def test_smoke_script_plumbing_without_torch(tmp_path):
    import smoke_test_torch as st
    d = st.make_dataset(tmp_path / "d")
    import dental_engine as de
    data = de.load_data(d, log=lambda m: None)
    assert len(data["train"]) == 24 and len(data["val"]) == 4 and de.class_info(data)["C"] == 15
    assert len(data["train"].original_ids()) == 8
    r = subprocess.run([sys.executable, str(ROOT / "smoke_test_torch.py"), "--dry", "--models", "pointnet,dgcnn"], capture_output=True, text=True)
    assert r.returncode == 0 and "TODO OK" in r.stdout, r.stdout[-1500:] + r.stderr[-800:]
