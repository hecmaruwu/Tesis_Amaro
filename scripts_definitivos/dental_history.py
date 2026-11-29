#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dental_history.py  (sin torch)

Registro de entrenamiento con el MISMO esquema de archivos que los scripts patch_v2:
  metrics_epoch.csv   columnas: epoch,split,loss,acc_all,acc_no_bg,f1_macro,iou_macro,d21_acc,d21_f1,
                      d21_iou,d21_bin_acc_all,pred_bg_frac,lr,sec,<vecino>_acc/_f1/_iou/_bin_acc_all
                      (+ columnas extra *_withbg y n_valid_samples al final)
  history.json        {"train_<m>": [...], "val_<m>": [...], ("train_eval_<m>": [...])}
  history_epoch.jsonl una línea por época
  plots/<metrica>.png curvas train / val / train_eval con ejes comparables

Cambio respecto a los scripts antiguos (documentado en README_DEFINITIVOS.md):
  * Todas las métricas son promedios por muestra (ver dental_metrics.py) => no dependen del batch.
  * Se agrega la curva `train_eval` (subconjunto de train evaluado en modo eval) para comparar
    train y val en las mismas condiciones.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import dental_plots as dp

BASE_METRICS = ("loss", "acc_all", "acc_no_bg", "f1_macro", "iou_macro", "d21_acc", "d21_f1",
                "d21_iou", "d21_bin_acc_all", "pred_bg_frac")
EXTRA_METRICS = ("f1_macro_withbg", "d21_f1_withbg")
NEIGHBOR_METS = ("acc", "f1", "iou", "bin_acc_all")


# ---------------- utilidades de log / json ----------------
def save_json(obj: Any, path) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:  # noqa: BLE001
        pass
    return str(o)


def append_jsonl(obj: Any, path) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=_json_default) + "\n")


def log_line(msg: str, log_path: Optional[Path] = None, also_print: bool = True) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    if also_print:
        print(line, flush=True)
    if log_path is not None:
        log_path = Path(log_path); log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def fmt_hms(seconds: float) -> str:
    s = int(round(seconds)); h, r = divmod(s, 3600); m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ---------------- logger ----------------
class HistoryLogger:
    def __init__(self, out_dir, neighbor_names: Sequence[str] = (), resume: bool = False):
        self.out_dir = Path(out_dir); self.out_dir.mkdir(parents=True, exist_ok=True)
        self.neighbors = list(neighbor_names)
        self.csv_path = self.out_dir / "metrics_epoch.csv"
        self.jsonl_path = self.out_dir / "history_epoch.jsonl"
        self.json_path = self.out_dir / "history.json"
        self.history: Dict[str, List[float]] = defaultdict(list)
        self.best_epoch = -1
        self.best_value = float("-inf")
        self.columns = (["epoch", "split"] + list(BASE_METRICS[:1]) + list(BASE_METRICS[1:]) + ["lr", "sec"]
                        + [f"{n}_{m}" for n in self.neighbors for m in NEIGHBOR_METS]
                        + list(EXTRA_METRICS) + ["n_valid_samples"])
        if resume and self.json_path.exists():
            self._load_existing()
        else:
            for p in (self.csv_path, self.jsonl_path):
                if p.exists():
                    p.unlink()
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.columns)

    def _load_existing(self):
        h = json.load(open(self.json_path, encoding="utf-8"))
        for k, v in h.items():
            self.history[k] = list(v)
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.columns)

    def truncate_to(self, epoch: int) -> None:
        """Descarta todo lo posterior a `epoch` (por si el proceso cayó entre escribir el log y guardar last.pt)."""
        epoch = int(epoch)
        for k in list(self.history.keys()):
            self.history[k] = self.history[k][:epoch]
        if self.csv_path.exists():
            with open(self.csv_path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            keep = [rows[0]] + [r for r in rows[1:] if r and int(r[0]) <= epoch]
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(keep)
        if self.jsonl_path.exists():
            lines = [ln for ln in self.jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            lines = [ln for ln in lines if json.loads(ln)["epoch"] <= epoch]
            self.jsonl_path.write_text("".join(ln + "\n" for ln in lines), encoding="utf-8")
        save_json({k: v for k, v in self.history.items()}, self.json_path)

    @property
    def n_epochs(self) -> int:
        return len(self.history.get("val_loss", []))

    def _push(self, prefix: str, m: Dict[str, float], epoch: int):
        keys = list(BASE_METRICS) + list(EXTRA_METRICS) + [f"{n}_{x}" for n in self.neighbors for x in NEIGHBOR_METS]
        for k in keys:
            key = f"{prefix}_{k}"
            lst = self.history[key]
            v = float(m.get(k, lst[-1] if lst else 0.0))     # si falta, se repite el último (curvas parejas)
            while len(lst) < epoch - 1:
                lst.append(lst[-1] if lst else 0.0)
            if len(lst) == epoch - 1:
                lst.append(v)
            else:
                lst[epoch - 1] = v

    def log(self, epoch: int, train: Dict[str, float], val: Dict[str, float], lr: float, sec: float,
            train_eval: Optional[Dict[str, float]] = None) -> None:
        self._push("train", train, epoch)
        self._push("val", val, epoch)
        if train_eval is not None:
            self._push("train_eval", train_eval, epoch)
        rec = {"epoch": epoch, "train": train, "val": val, "lr": lr, "sec": sec}
        if train_eval is not None:
            rec["train_eval"] = train_eval
        append_jsonl(rec, self.jsonl_path)
        save_json({k: v for k, v in self.history.items()}, self.json_path)      # siempre al día (permite --resume)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            splits = [("train", train), ("val", val)] + ([("train_eval", train_eval)] if train_eval is not None else [])
            for name, m in splits:
                row = [epoch, name] + [m.get(k, 0.0) for k in BASE_METRICS] + [lr, sec]
                row += [m.get(f"{n}_{x}", 0.0) for n in self.neighbors for x in NEIGHBOR_METS]
                row += [m.get(k, 0.0) for k in EXTRA_METRICS] + [m.get("n_valid_samples", "")]
                w.writerow(row)

    def update_best(self, epoch: int, value: float) -> bool:
        """True si `value` mejora el mejor valor de validación visto."""
        if value > self.best_value:
            self.best_value, self.best_epoch = float(value), int(epoch)
            return True
        return False

    def finalize(self, best_epoch: Optional[int] = None) -> None:
        be = self.best_epoch if best_epoch is None else int(best_epoch)
        save_json({k: v for k, v in self.history.items()}, self.json_path)
        plot_history(self.history, self.out_dir / "plots", self.neighbors, be)


def plot_history(history: Dict[str, List[float]], plots_dir, neighbors: Sequence[str] = (),
                 best_epoch: Optional[int] = None) -> List[Path]:
    plots_dir = Path(plots_dir); plots_dir.mkdir(parents=True, exist_ok=True)
    metrics = list(BASE_METRICS) + list(EXTRA_METRICS) + [f"{n}_{x}" for n in neighbors for x in NEIGHBOR_METS]
    outs = []
    for m in metrics:
        tr, va = history.get(f"train_{m}"), history.get(f"val_{m}")
        if not tr or not va:
            continue
        p = plots_dir / f"{m}.png"
        dp.plot_curves(m, tr, va, p, best_epoch=best_epoch, y_train_eval=history.get(f"train_eval_{m}"))
        outs.append(p)
    return outs


# ---------------- lectura de corridas (nuevas o antiguas) ----------------
def load_history(run_dir) -> Dict[str, List[float]]:
    """Lee history.json; si falta, reconstruye desde metrics_epoch.csv. Sirve para runs patch_v2 y definitivos."""
    run_dir = Path(run_dir)
    jp = run_dir / "history.json"
    if jp.exists():
        return {k: [float(x) for x in v] for k, v in json.load(open(jp, encoding="utf-8")).items()}
    cp = run_dir / "metrics_epoch.csv"
    if not cp.exists():
        raise FileNotFoundError(f"{run_dir}: no hay history.json ni metrics_epoch.csv")
    h: Dict[str, List[float]] = defaultdict(list)
    with open(cp, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sp = r["split"]
            for k, v in r.items():
                if k in ("epoch", "split", "lr", "sec") or v in ("", None):
                    continue
                h[f"{sp}_{k}"].append(float(v))
    return dict(h)
