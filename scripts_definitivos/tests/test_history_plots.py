import sys, pathlib, json, csv
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import dental_history as dh, dental_plots as dp


def fake_metrics(rng, base, neigh):
    m = {k: float(base + 0.1 * rng.random()) for k in dh.BASE_METRICS}
    m["loss"] = float(2 - base)
    for n in neigh:
        for x in dh.NEIGHBOR_METS:
            m[f"{n}_{x}"] = float(base * rng.random())
    m.update({"f1_macro_withbg": 0.5, "d21_f1_withbg": 0.4, "n_valid_samples": 89})
    return m


def test_logger_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    lg = dh.HistoryLogger(tmp_path, ["d11", "d22"])
    for e in range(1, 6):
        va = fake_metrics(rng, 0.1 * e, ["d11", "d22"])
        lg.log(e, fake_metrics(rng, 0.12 * e, ["d11", "d22"]), va, 1e-3, 3.0,
               train_eval=fake_metrics(rng, 0.11 * e, ["d11", "d22"]) if e % 2 else None)
        lg.update_best(e, va["d21_f1"])
    lg.finalize()
    h = json.load(open(tmp_path / "history.json"))
    assert len(h["val_loss"]) == 5 and len(h["train_loss"]) == 5
    assert len(h["train_eval_loss"]) == 5                       # épocas sin train_eval repiten el último valor
    assert len(h["val_d11_f1"]) == 5
    rows = list(csv.DictReader(open(tmp_path / "metrics_epoch.csv")))
    assert {r["split"] for r in rows} == {"train", "val", "train_eval"}
    assert rows[0]["epoch"] == "1" and "d22_bin_acc_all" in rows[0] and "n_valid_samples" in rows[0]
    base_cols = ["epoch", "split", "loss", "acc_all", "acc_no_bg", "f1_macro", "iou_macro", "d21_acc",
                 "d21_f1", "d21_iou", "d21_bin_acc_all", "pred_bg_frac", "lr", "sec"]
    assert list(rows[0].keys())[:14] == base_cols               # mismo prefijo que patch_v2
    assert (tmp_path / "plots" / "d21_f1.png").stat().st_size > 2000
    assert (tmp_path / "plots" / "d11_f1.png").exists() and (tmp_path / "plots" / "loss.png").exists()
    assert len((tmp_path / "history_epoch.jsonl").read_text().strip().splitlines()) == 5
    assert lg.best_epoch >= 1
    h2 = dh.load_history(tmp_path); assert h2["val_loss"] == h["val_loss"]


def test_load_history_from_csv_only(tmp_path):
    (tmp_path / "metrics_epoch.csv").write_text(
        "epoch,split,loss,f1_macro,lr,sec\n1,train,1.0,0.1,0.001,2\n1,val,1.1,0.2,0.001,2\n"
        "2,train,0.9,0.3,0.001,2\n2,val,1.0,0.4,0.001,2\n")
    h = dh.load_history(tmp_path)
    assert h["val_f1_macro"] == [0.2, 0.4] and h["train_loss"] == [1.0, 0.9]


def test_resume_appends(tmp_path):
    rng = np.random.default_rng(1)
    lg = dh.HistoryLogger(tmp_path, [])
    for e in (1, 2):
        lg.log(e, fake_metrics(rng, 0.3, []), fake_metrics(rng, 0.3, []), 1e-3, 1.0)
    lg.finalize()
    lg2 = dh.HistoryLogger(tmp_path, [], resume=True)
    assert lg2.n_epochs == 2
    lg2.log(3, fake_metrics(rng, 0.4, []), fake_metrics(rng, 0.4, []), 1e-3, 1.0)
    assert lg2.n_epochs == 3
    assert len(list(csv.DictReader(open(tmp_path / "metrics_epoch.csv")))) == 6


def test_3d_plots_render(tmp_path):
    rng = np.random.default_rng(2)
    xyz = rng.normal(size=(500, 3)).astype(np.float32)
    gt = rng.integers(0, 15, size=500); pr = gt.copy(); pr[:50] = 8
    dp.plot_pointcloud_all_classes(xyz, gt, pr, tmp_path / "a.png", 15, "t")
    dp.plot_errors(xyz, gt, pr, tmp_path / "b.png", 0, "t")
    dp.plot_d21_focus(xyz, gt, pr, tmp_path / "c.png", 8, 0, "t")
    for n in "abc":
        assert (tmp_path / f"{n}.png").stat().st_size > 5000


def test_overlay(tmp_path):
    dp.plot_models_overlay("d21_f1", {"A": [0.1, 0.5, 0.7], "B": [0.2, 0.4, 0.6]}, tmp_path / "o.png", best={"A": 3, "B": 3})
    assert (tmp_path / "o.png").exists()


def test_resume_after_crash_truncates_extra_rows(tmp_path):
    rng = np.random.default_rng(3)
    lg = dh.HistoryLogger(tmp_path, ["d11"])
    for e in (1, 2, 3):
        lg.log(e, fake_metrics(rng, 0.3, ["d11"]), fake_metrics(rng, 0.3, ["d11"]), 1e-3, 1.0)
    # simula caída: last.pt quedó en la época 2, pero el log llegó a la 3
    lg2 = dh.HistoryLogger(tmp_path, ["d11"], resume=True)
    assert lg2.n_epochs == 3
    lg2.truncate_to(2)
    assert lg2.n_epochs == 2 and len(list(csv.DictReader(open(tmp_path / "metrics_epoch.csv")))) == 4
    assert len((tmp_path / "history_epoch.jsonl").read_text().strip().splitlines()) == 2
    lg2.log(3, fake_metrics(rng, 0.4, ["d11"]), fake_metrics(rng, 0.4, ["d11"]), 1e-3, 1.0)
    assert lg2.n_epochs == 3 and len(json.load(open(tmp_path / "history.json"))["val_loss"]) == 3
