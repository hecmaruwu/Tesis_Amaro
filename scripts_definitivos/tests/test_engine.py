import csv, json, pathlib, sys, argparse
import numpy as np
import pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import dental_engine as de, dental_metrics as dm, dental_trace as dt
from fake_engine import FakeEngine
import ref_torchlike as ref

C, BG, D21 = 15, 0, 8


def cfg(**kw):
    d = dict(model="fake", epochs=5, batch_size=8, lr=1e-3, weight_decay=0.0, seed=42, bg_weight=0.03, grad_clip=1.0, use_amp=False,
             select_metric="d21_f1", no_normalize=False, d21_internal=D21, bg_index=BG, arch={}, resume=False,
             train_eval_n=16, eval_batch_size=1, eval_seed=1234, early_stop_patience=0, bootstrap=100)
    d.update(kw)
    return argparse.Namespace(**d)


def mc():
    return de.MetricCfg(C, BG, D21, dm.parse_teeth("d11:1,d22:9"))


def test_normalization_matches_torch_formula():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 3, (4, 100, 3)).astype(np.float32)
    n = de.normalize_unit_sphere_np(x)
    for b in range(4):
        z = x[b] - x[b].mean(0, keepdims=True)
        assert np.allclose(n[b], z / np.linalg.norm(z, axis=1).max(), atol=1e-6)
    assert np.allclose(np.linalg.norm(n, axis=2).max(1), 1.0, atol=1e-6)


def test_load_data_strict_index_and_flag(fixed_aug, tmp_path):
    d = de.load_data(fixed_aug)
    assert all(d[s].rows is not None and len(d[s].rows) == len(d[s]) for s in d)
    assert len(d["train"].original_ids()) * 3 == len(d["train"])
    import shutil
    bare = tmp_path / "bare"; bare.mkdir()
    for f in fixed_aug.glob("[XY]_*.npz"): shutil.copy(f, bare)
    with pytest.raises(SystemExit) as e:
        de.load_data(bare)
    assert "TRAZABILIDAD" in str(e.value)
    d2 = de.load_data(bare, allow_no_index=True, log=lambda m: None)
    assert d2["test"].rows is None and d2["test"].row_meta(3) == {}


@pytest.fixture()
def run_fit(fixed_aug, tmp_path):
    def go(out=None, engine=None, **kw):
        out = out or tmp_path / "run"
        out.mkdir(parents=True, exist_ok=True)
        data = de.load_data(fixed_aug)
        eng = engine or FakeEngine(C)
        c = cfg(**kw)
        res = de.fit(eng, data, mc(), c, out, log=lambda m: None)
        return out, eng, data, c, res
    return go


def test_fit_produces_comparable_curves_and_best_checkpoint(run_fit):
    out, eng, data, c, (be, bv) = run_fit()
    h = json.load(open(out / "history.json"))
    assert len(h["val_d21_f1"]) == 5 and len(h["train_eval_d21_f1"]) == 5 and len(h["val_d11_f1"]) == 5
    assert (out / "best.pt").exists() and (out / "last.pt").exists()
    assert be == int(np.argmax(h["val_d21_f1"])) + 1 and abs(bv - max(h["val_d21_f1"])) < 1e-12
    rows = list(csv.DictReader(open(out / "metrics_epoch.csv")))
    assert {r["split"] for r in rows} == {"train", "val", "train_eval"} and len(rows) == 15
    for m in ("loss", "f1_macro", "d21_f1", "d11_f1", "d22_iou"):
        assert (out / "plots" / f"{m}.png").exists()
    assert h["val_f1_macro"][-1] > h["val_f1_macro"][0] - 1e-9                    # el motor falso aprende
    lrs = [float(r["lr"]) for r in rows if r["split"] == "val"]
    assert lrs == sorted(lrs, reverse=True)


def test_curves_do_not_depend_on_batch_size_of_eval(run_fit, tmp_path):
    o1, *_ = run_fit(out=tmp_path / "a", eval_batch_size=1)
    o2, *_ = run_fit(out=tmp_path / "b", eval_batch_size=7)
    h1 = json.load(open(o1 / "history.json")); h2 = json.load(open(o2 / "history.json"))
    for k in ("val_d21_f1", "val_f1_macro", "val_loss", "train_eval_f1_macro"):
        assert np.allclose(h1[k], h2[k], atol=1e-12), k


def test_fit_is_deterministic(run_fit, tmp_path):
    o1, *_ = run_fit(out=tmp_path / "a"); o2, *_ = run_fit(out=tmp_path / "b")
    assert json.load(open(o1 / "history.json")) == json.load(open(o2 / "history.json"))


def test_resume_after_crash_gives_same_history_as_uninterrupted(run_fit, tmp_path, fixed_aug):
    ref_out, *_ = run_fit(out=tmp_path / "ref", epochs=6)
    crash = tmp_path / "crash"
    nb = -(-len(de.load_data(fixed_aug)["train"]) // 8)                                    # lotes por época
    with pytest.raises(RuntimeError):
        run_fit(out=crash, epochs=6, engine=FakeEngine(C, crash_at_batch=3 * nb + 2))      # cae dentro de la época 4
    assert (crash / "last.pt").exists()
    out, eng, data, c, res = run_fit(out=crash, epochs=6, resume=True)
    h_ref = json.load(open(ref_out / "history.json")); h = json.load(open(out / "history.json"))
    assert h == h_ref
    assert len(list(csv.DictReader(open(out / "metrics_epoch.csv")))) == 18 and res[0] == int(np.argmax(h["val_d21_f1"])) + 1


def test_resume_refuses_other_config(run_fit, tmp_path):
    out, *_ = run_fit(out=tmp_path / "r", epochs=3)
    with pytest.raises(SystemExit) as e:
        run_fit(out=out, epochs=3, resume=True, lr=5e-3)
    assert "otra configuración" in str(e.value)


def test_early_stopping(run_fit, tmp_path):
    out, eng, data, c, (be, bv) = run_fit(out=tmp_path / "es", epochs=30, early_stop_patience=2,
                                          engine=FakeEngine(C, freeze_after=2))
    h = json.load(open(out / "history.json"))
    assert len(h["val_loss"]) < 30 and len(h["val_loss"]) == be + 2 if be >= 2 else True
    assert len(h["val_loss"]) <= 6


def test_bad_select_metric(run_fit):
    with pytest.raises(SystemExit):
        run_fit(select_metric="nope", epochs=1)


def test_final_reports_match_independent_bruteforce(run_fit, tmp_path):
    out, eng, data, c, (be, _) = run_fit(out=tmp_path / "rep", epochs=3)
    de.final_reports(eng, data, mc(), c, out, be, log=lambda m: None)
    for f in ("test_metrics.json", "test_metrics_filtered.json", "test_report.json", "test_per_sample.csv", "test_predictions.npz",
              "ignored_test_samples.json", "val_metrics_filtered.json"):
        assert (out / f).exists(), f
    filt = json.load(open(out / "test_metrics_filtered.json"))
    old_keys = {"loss", "acc_all", "acc_no_bg", "f1_macro", "iou_macro", "d21_acc", "d21_f1", "d21_iou", "d21_bin_acc_all",
                "pred_bg_frac", "n_valid_samples", "ignored_rows"}
    assert old_keys <= set(filt) and filt["best_epoch"] == be
    # recomputa desde predicciones guardadas con la réplica literal de las fórmulas torch
    P = np.load(out / "test_predictions.npz")
    X, Y = data["test"].X, data["test"].Y
    exp = ref.thesis_filtered(list(P["pred"].astype(np.int64)), list(Y[P["row_i"]]), C, D21, BG)
    for k in ("acc_all", "acc_no_bg", "f1_macro", "iou_macro", "d21_acc", "d21_f1", "d21_iou", "d21_bin_acc_all", "pred_bg_frac"):
        assert abs(filt[k] - exp[k]) < 1e-9, k
    assert filt["n_valid_samples"] == exp["n_valid_samples"] and filt["ignored_rows"] == exp["ignored_rows"]
    rep = json.load(open(out / "test_report.json"))
    assert set(rep) >= {"thesis", "unfiltered", "con_bg", "standard", "per_class", "ci95_bootstrap"}
    ps = list(csv.DictReader(open(out / "test_per_sample.csv")))
    names = [r["sample_name"] for r in dt.read_index(dt.index_path(tmp_path.parent, "x"))] if False else None
    idx = data["test"].rows
    assert [r["sample_name"] for r in ps] == [r["sample_name"] for r in idx]
    assert [r["row_i"] for r in ps] == [r["row_i"] for r in idx]


def test_export_inference_names_and_manifest(run_fit, tmp_path):
    out, eng, data, c, (be, _) = run_fit(out=tmp_path / "inf", epochs=2)
    man = de.export_inference(eng, data["test"], mc(), c, out, "test", max_examples=3, log=lambda m: None)
    assert len(man) == 3
    idx = data["test"].rows
    for r in man:
        assert r["sample_name"] == idx[r["row_i"]]["sample_name"] and r["sample_name"] in r["tag"]
        for k in ("png_all", "png_errors", "png_d21", "xyz_npy", "gt_npy", "pred_npy"):
            assert (out / "inference" / r[k]).exists()
        gt = np.load(out / "inference" / r["gt_npy"]); assert np.array_equal(gt, data["test"].Y[r["row_i"]])
    head = open(out / "inference" / "inference_manifest.csv").readline().strip()
    assert head == "row_i,tag,sample_name,jaw,path,png_all,png_errors,png_d21,xyz_npy,gt_npy,pred_npy"   # igual que patch_v2
    man2 = de.export_inference(eng, data["test"], mc(), c, out, "test", rows=[3, 2], subdir="inf_rows", log=lambda m: None, png=False)
    assert [r["row_i"] for r in man2] == [3, 2]
    with pytest.raises(ValueError):
        de.export_inference(eng, data["test"], mc(), c, out, "test", rows=[99], subdir="x", log=lambda m: None, png=False)


def test_export_skips_only_background_rows(run_fit, tmp_path):
    out, eng, data, c, _ = run_fit(out=tmp_path / "bg", epochs=1)
    data["test"].Y[1, :] = 0
    man = de.export_inference(eng, data["test"], mc(), c, out, "test", max_examples=4, log=lambda m: None, png=False)
    assert 1 not in [r["row_i"] for r in man]
    ig = json.load(open(out / "inference" / "ignored_inference_samples.json"))
    assert 1 in ig["ignored_rows"]


def test_single_nan_batch_is_tolerated_and_excluded_from_loss(run_fit, tmp_path):
    out, eng, data, c, (be, bv) = run_fit(out=tmp_path / "nan1", epochs=2, engine=FakeEngine(C, nan_batches=[1]))
    h = json.load(open(out / "history.json"))
    assert len(h["train_loss"]) == 2 and all(np.isfinite(h["train_loss"])) and all(np.isfinite(h["val_loss"]))


def test_all_nan_batches_abort_before_saving_anything(run_fit, tmp_path):
    out = tmp_path / "nanall"
    with pytest.raises(SystemExit) as e:
        run_fit(out=out, epochs=3, engine=FakeEngine(C, nan_batches=["all"]))
    assert "[NaN]" in str(e.value) and "--use_amp" in str(e.value)
    assert not (out / "best.pt").exists() and not (out / "last.pt").exists()      # nunca se guarda un checkpoint corrupto


def test_nonfinite_validation_loss_aborts(run_fit, tmp_path):
    class BadEval(FakeEngine):
        def eval_batch(self, xyz, y, seed):
            pred, ls, ws = super().eval_batch(xyz, y, seed)
            return pred, float("nan"), ws
    out = tmp_path / "nanval"
    with pytest.raises(SystemExit) as e:
        run_fit(out=out, epochs=3, engine=BadEval(C))
    assert "validación" in str(e.value) and not (out / "best.pt").exists()
