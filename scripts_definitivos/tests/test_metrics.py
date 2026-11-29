import numpy as np, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dental_metrics as dm
import ref_torchlike as ref

C, BG, D21 = 15, 0, 8
TEETH = [("d11", 1), ("d22", 9)]


def make_case(rng, B, N=600, bg_frac=0.5, err=0.2, only_bg_rows=(), absent_cls=()):
    gt = np.zeros((B, N), dtype=np.int64)
    for b in range(B):
        is_bg = rng.random(N) < bg_frac
        cls = rng.integers(1, C, size=N)
        for a in absent_cls:
            cls = np.where(cls == a, 1, cls)
        gt[b] = np.where(is_bg, 0, cls)
    for b in only_bg_rows:
        gt[b] = 0
    pred = gt.copy()
    flip = rng.random((B, N)) < err
    pred[flip] = rng.integers(0, C, size=int(flip.sum()))
    return pred, gt


def test_equivalence_per_sample_against_torch_formulas():
    rng = np.random.default_rng(0)
    for trial in range(30):
        B = int(rng.integers(1, 6))
        pred, gt = make_case(rng, B, bg_frac=float(rng.uniform(0.1, 0.9)), err=float(rng.uniform(0, 0.6)),
                             absent_cls=[3, 5] if trial % 3 == 0 else ())
        m, _ = dm.sample_metrics_batch(pred, gt, C, BG, D21, TEETH)
        for b in range(B):
            r = ref.compute_metrics(pred[b], gt[b], C, D21, BG)
            for k, v in r.items():
                assert abs(m[k][b] - v) < 1e-9, (trial, b, k, m[k][b], v)
            # dientes vecinos: mismo cálculo binario que d21 pero con otro índice
            for name, idx in TEETH:
                a, f, i = ref.d21_metrics_binary(pred[b], gt[b], idx, BG, False)
                ab, _, _ = ref.d21_metrics_binary(pred[b], gt[b], idx, BG, True)
                assert abs(m[f"{name}_f1"][b] - f) < 1e-9 and abs(m[f"{name}_iou"][b] - i) < 1e-9
                assert abs(m[f"{name}_acc"][b] - a) < 1e-9 and abs(m[f"{name}_bin_acc_all"][b] - ab) < 1e-9


def test_epoch_summary_equals_thesis_filtered_for_any_batch_size():
    rng = np.random.default_rng(1)
    pred, gt = make_case(rng, 11, only_bg_rows=(2, 7), err=0.3)
    expected = ref.thesis_filtered(list(pred), list(gt), C, D21, BG)
    for bs in (1, 2, 3, 4, 8, 11):                      # el resultado NO depende del batch
        acc = dm.EpochAccumulator(C, BG, D21, TEETH)
        for s in range(0, 11, bs):
            acc.add(pred[s:s + bs], gt[s:s + bs], row_ids=range(s, min(s + bs, 11)))
        got = acc.summary(filtered=True)
        for k in ("acc_all", "acc_no_bg", "f1_macro", "iou_macro", "d21_acc", "d21_f1", "d21_iou",
                  "d21_bin_acc_all", "pred_bg_frac"):
            assert abs(got[k] - expected[k]) < 1e-9, (bs, k, got[k], expected[k])
        assert got["n_valid_samples"] == expected["n_valid_samples"] == 9
        assert got["ignored_rows"] == expected["ignored_rows"] == [2, 7]


def test_old_batch_pooled_metric_depends_on_batch_size_new_does_not():
    """Documenta el problema que se corrige: la métrica antigua mezcla puntos de varias muestras."""
    rng = np.random.default_rng(2)
    pred, gt = make_case(rng, 8, err=0.35)
    pooled = {bs: np.mean([ref.compute_metrics(pred[s:s + bs], gt[s:s + bs], C, D21, BG)["f1_macro"]
                           for s in range(0, 8, bs)]) for bs in (1, 4, 8)}
    assert max(pooled.values()) - min(pooled.values()) > 1e-4          # antes dependía del batch
    new = []
    for bs in (1, 4, 8):
        acc = dm.EpochAccumulator(C, BG, D21)
        for s in range(0, 8, bs):
            acc.add(pred[s:s + bs], gt[s:s + bs])
        new.append(acc.summary()["f1_macro"])
    assert max(new) - min(new) < 1e-12                                   # ahora no


def test_withbg_penalises_background_false_positives_thesis_does_not():
    N = 1000
    gt = np.zeros((1, N), dtype=np.int64); gt[0, :100] = 8
    pred = gt.copy(); pred[0, 500:700] = 8          # 200 FP sobre fondo real
    m, _ = dm.sample_metrics_batch(pred, gt, C, BG, D21)
    assert m["d21_f1"][0] > 0.999                     # la tesis no los ve
    assert m["d21_f1_withbg"][0] < 0.5                # la métrica estricta sí


def test_loss_is_exact_weighted_mean_independent_of_batches():
    acc_a = dm.EpochAccumulator(C, BG, D21); acc_b = dm.EpochAccumulator(C, BG, D21)
    pred = np.zeros((4, 10), dtype=np.int64); gt = np.ones((4, 10), dtype=np.int64)
    for i in range(4):
        acc_a.add(pred[i:i + 1], gt[i:i + 1], loss_sum=2.0 * (i + 1), w_sum=1.0 * (i + 1))
    acc_b.add(pred, gt, loss_sum=2.0 * 10, w_sum=1.0 * 10)
    assert abs(acc_a.summary()["loss"] - 2.0) < 1e-12 and abs(acc_b.summary()["loss"] - 2.0) < 1e-12


def test_report_sections_and_standard_metrics_sane():
    rng = np.random.default_rng(3)
    pred, gt = make_case(rng, 10, err=0.1)
    acc = dm.EpochAccumulator(C, BG, D21, TEETH)
    acc.add(pred, gt)
    rep = acc.report(bootstrap=200)
    assert set(rep) >= {"thesis", "unfiltered", "con_bg", "standard", "per_class", "ci95_bootstrap"}
    assert 0.8 < rep["standard"]["oa_all"] <= 1.0
    lo, hi = rep["ci95_bootstrap"]["f1_macro"]
    assert lo <= rep["thesis"]["f1_macro"] <= hi
    assert len(rep["per_class"]) == C
    ps = acc.per_sample(); assert ps["row_i"].tolist() == list(range(10))


def test_perfect_and_empty_cases():
    gt = np.random.default_rng(4).integers(0, C, size=(3, 200)); 
    m, conf = dm.sample_metrics_batch(gt, gt, C, BG, D21)
    assert np.allclose(m["acc_all"], 1.0) and conf.sum() == 3 * 200
    assert np.allclose(m["f1_macro"][m["valid"]], 1.0)
    z = np.zeros((1, 50), dtype=np.int64)
    m0, _ = dm.sample_metrics_batch(z, z, C, BG, D21)                  # only-bg: inválida, métricas 0
    assert (not m0["valid"][0]) and m0["f1_macro"][0] == 0.0 and m0["d21_f1"][0] == 0.0


def test_out_of_range_labels_raise():
    import pytest
    with pytest.raises(ValueError):
        dm.confusion_batch(np.array([[0, 99]]), np.array([[0, 1]]), C)


def test_parse_teeth():
    assert dm.parse_teeth("d11:1,d22:9,d11:2") == [("d11", 2), ("d22", 9)]
    assert dm.parse_teeth("") == [] and dm.parse_teeth("x") == []
