"""
Réplica LITERAL (en numpy) de las funciones de métricas de los scripts patch_v2 originales
(macro_metrics_no_bg, d21_metrics_binary, _compute_metrics_from_logits). Se usa solo como
referencia independiente para probar dental_metrics.py. Cada función sigue línea por línea
el código torch original.
"""
import numpy as np


def macro_metrics_no_bg(pred, gt, C, bg=0):
    pred = pred.reshape(-1); gt = gt.reshape(-1)
    m = (gt != int(bg)); pred = pred[m]; gt = gt[m]
    if gt.size == 0:
        return 0.0, 0.0
    f1s, ious = [], []
    for c in range(1, int(C)):
        tp = ((pred == c) & (gt == c)).sum()
        fp = ((pred == c) & (gt != c)).sum()
        fn = ((pred != c) & (gt == c)).sum()
        denom = tp + fp + fn
        if denom == 0:
            continue
        f1s.append((2.0 * tp) / (2.0 * tp + fp + fn + 1e-8))
        ious.append(tp / (tp + fp + fn + 1e-8))
    if not f1s:
        return 0.0, 0.0
    return float(np.mean(f1s)), float(np.mean(ious))


def d21_metrics_binary(pred, gt, d21_idx, bg=0, include_bg=False):
    pred = pred.reshape(-1); gt = gt.reshape(-1)
    if not include_bg:
        m = (gt != int(bg)); pred = pred[m]; gt = gt[m]
        if gt.size == 0:
            return 0.0, 0.0, 0.0
    t_pos = (gt == int(d21_idx)); p_pos = (pred == int(d21_idx))
    tp = (p_pos & t_pos).sum(); fp = (p_pos & (~t_pos)).sum()
    fn = ((~p_pos) & t_pos).sum(); tn = ((~p_pos) & (~t_pos)).sum()
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    return float(acc), float(f1), float(iou)


def compute_metrics(pred, y, C, d21_idx, bg):
    acc_all = float((pred == y).mean())
    mask = (y != int(bg))
    acc_no_bg = float((pred[mask] == y[mask]).mean()) if mask.any() else 0.0
    f1m, ioum = macro_metrics_no_bg(pred, y, C=C, bg=bg)
    d_acc, d_f1, d_iou = d21_metrics_binary(pred, y, d21_idx, bg, include_bg=False)
    d_bin_all, _, _ = d21_metrics_binary(pred, y, d21_idx, bg, include_bg=True)
    return {"acc_all": acc_all, "acc_no_bg": acc_no_bg, "f1_macro": f1m, "iou_macro": ioum,
            "d21_acc": d_acc, "d21_f1": d_f1, "d21_iou": d_iou, "d21_bin_acc_all": d_bin_all,
            "pred_bg_frac": float((pred.reshape(-1) == int(bg)).mean())}


def thesis_filtered(preds, ys, C, d21, bg=0):
    """Réplica de run_epoch_filtered_only_bg con batch 1: ignora muestras con una sola clase == bg."""
    sums = {}; n = 0; ign = []
    for i, (p, y) in enumerate(zip(preds, ys)):
        vals = np.unique(y)
        if len(vals) == 1 and int(vals[0]) == int(bg):
            ign.append(i); continue
        m = compute_metrics(p, y, C, d21, bg)
        for k, v in m.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
    n = max(1, n)
    out = {k: v / n for k, v in sums.items()}
    out["n_valid_samples"] = n if sums else 0
    out["ignored_rows"] = ign
    return out
