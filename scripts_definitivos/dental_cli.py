#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dental_cli.py -- argumentos comunes y flujo de una corrida (los 4 scripts train_*.py solo llaman a run()).

Flujo:  args -> datos + index ESTRICTO -> chequeo de alineación -> modelo -> fit (curvas por muestra,
        best por val d21_f1, early stop/resume opcionales) -> reportes val/test -> inferencia exportable.

Las opciones antiguas que ya no hacen falta (num_workers, neighbor_eval_split, ...) se aceptan y se ignoran,
para que tus comandos actuales sigan funcionando.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

import dental_audit as da
import dental_engine as de
import dental_history as dh
import dental_metrics as dm
import dental_models as mdl
import dental_trace as dt

LEGACY_NOOP = ["--num_workers", "--infer_num_workers", "--neighbor_eval_split", "--neighbor_every"]


def build_parser(model: str, require_io: bool = True) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=f"{model}: entrenamiento definitivo (métricas por muestra, trazabilidad estricta)")
    a = p.add_argument
    a("--data_dir", required=require_io)
    a("--out_dir", required=require_io)
    a("--epochs", type=int, default=120)
    a("--batch_size", type=int, default=8)
    a("--lr", type=float, default=2e-4)
    a("--weight_decay", type=float, default=1e-4)
    a("--dropout", type=float, default=0.5)
    a("--seed", type=int, default=42)
    a("--device", choices=["cuda", "cpu"], default="cuda")
    a("--d21_internal", type=int, default=8)
    a("--bg_index", "--bg_class", dest="bg_index", type=int, default=0)
    a("--bg_weight", type=float, default=0.03, help="peso del fondo en la CE (la tesis usó 0.03 en los 4 modelos)")
    a("--grad_clip", type=float, default=1.0)
    a("--use_amp", action="store_true", help="fuerza AMP (default por modelo: PointNet y Transformer sí, PointNet++ y DGCNN no; PointNet++ lo ignora)")
    a("--no_amp", action="store_true", help="apaga AMP aunque el modelo lo use por defecto")
    a("--no_normalize", action="store_true", help="por defecto se normaliza cada muestra a la esfera unitaria")
    a("--neighbor_teeth", type=str, default="d11:1,d22:9", help="vecinos 'nombre:idx,...'; '' para ninguno")
    a("--num_classes", type=int, default=None)
    # nuevas
    a("--select_metric", type=str, default="d21_f1", help="métrica de val (por muestra) que elige best.pt")
    a("--early_stop_patience", type=int, default=0, help="0 = desactivado")
    a("--resume", action="store_true", help="continúa desde last.pt si existe (misma configuración)")
    a("--train_eval_n", type=int, default=64, help="muestras originales de train evaluadas en modo eval cada época (0=no)")
    a("--eval_batch_size", type=int, default=1)
    a("--eval_seed", type=int, default=1234)
    a("--bootstrap", type=int, default=2000)
    a("--allow_no_index", action="store_true", help="NO recomendado: permite entrenar sin index_*.csv")
    a("--skip_alignment_check", action="store_true")
    a("--dry_run", action="store_true", help="solo valida datos/index/alineación/configuración y termina")
    # inferencia
    a("--do_infer", action="store_true")
    a("--infer_only", action="store_true", help="solo inferencia desde best.pt (no entrena ni toca métricas)")
    a("--infer_examples", type=int, default=12)
    a("--infer_split", choices=["test", "val", "train"], default="test")
    a("--infer_rows", type=str, default=None, help="filas concretas, ej: 3,17,40")
    a("--no_infer_png", action="store_true")
    a("--index_csv", type=str, default=None, help="(opcional) index alternativo para el split de --infer_split; se valida igual")
    # legado (aceptados, sin efecto)
    for f in LEGACY_NOOP:
        a(f, default=None)
    a("--normalize", action="store_true", help="(legado, sin efecto: ya es el default)")
    a("--train_metrics_eval", action="store_true", help="(legado, sin efecto: ahora existe la curva train_eval)")
    mdl.ADD_ARGS[model](p)
    return p


def _alignment_check(data, log, skip: bool) -> Dict[str, Any]:
    tr = data["train"]
    if skip or not tr.rows:
        log("[ALINEACIÓN] omitida" + ("" if skip else " (sin index: no se sabe qué filas son aumentadas)"))
        return {"verdict": "skipped"}
    aug_ids = [int(r.get("aug_id", 0) or 0) for r in tr.rows]
    rep = da.audit_alignment(tr.X, tr.Y, aug_ids, max_rows_per_group=48)
    log(f"[ALINEACIÓN] coherencia punto-etiqueta por bloque {({k: round(v['mean'], 3) for k, v in rep['groups'].items()})} -> {rep['verdict']}")
    if rep["verdict"] == "FAIL":
        raise SystemExit("[ALINEACIÓN] Las filas aumentadas de train NO calzan con sus etiquetas (dataset del v3 original). "
                         "Reconstruya con 03_build_fixed_split.py. (--skip_alignment_check para ignorar.)")
    return rep


def _dataset_meta(data_dir: Path) -> Dict[str, Any]:
    p = data_dir / "artifacts" / "meta.json"
    if not p.exists():
        return {}
    try:
        m = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    keep = ("script_name", "N", "sampling_method", "eval_sampling_method", "mix_spec", "cap_bg_raw", "use_augmentation",
            "augment_times", "seed", "coverage_moves", "coverage_before_augmentation", "alignment_audit")
    return {k: m.get(k) for k in keep if k in m}


def infer_num_classes(data_dir: Path, data, forced: Optional[int], log) -> int:
    C = de.class_info(data)["C"]
    p = data_dir / "artifacts" / "label_map.json"
    K = None
    if p.exists():
        try:
            K = len(json.loads(p.read_text(encoding="utf-8"))["id2idx"])
        except Exception:  # noqa: BLE001
            K = None
    if forced is not None:
        return int(forced)
    if K is not None and K != C:
        log(f"[WARN] label_map.json dice {K} clases pero las etiquetas llegan hasta {C - 1}; se usa max({K},{C}).")
    return max(C, K or 0)


def run(model: str, argv=None, engine_factory: Optional[Callable] = None) -> Dict[str, Any]:
    args = mdl.finalize_args(model, build_parser(model).parse_args(argv))
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    run_log = out_dir / "run.log"
    log = lambda m: dh.log_line(m, run_log)  # noqa: E731
    t0 = time.time()
    amp_forced_off = None
    if args.use_amp and model in mdl.AMP_UNSAFE:
        args.use_amp = False
        amp_forced_off = f"{model} da pérdida NaN con AMP (fp16); se entrena en fp32 (la tesis tampoco usó --use_amp en este modelo)"
        log(f"[AMP] {amp_forced_off}")

    data = de.load_data(data_dir, normalize=not args.no_normalize, allow_no_index=args.allow_no_index, log=log)
    if args.index_csv:
        rows = dt.read_index(args.index_csv)
        dt.validate_index(rows, len(data[args.infer_split]), args.infer_split, str(args.index_csv))
        data[args.infer_split].rows = rows
    C = infer_num_classes(data_dir, data, args.num_classes, log)
    bg, d21 = int(args.bg_index), int(args.d21_internal)
    if not (0 <= bg < C and 0 <= d21 < C):
        raise SystemExit(f"bg_index/d21_internal fuera de rango (C={C})")
    teeth = dm.parse_teeth(args.neighbor_teeth)
    bad = [(n, i) for n, i in teeth if not 0 <= i < C]
    if bad:
        raise SystemExit(f"neighbor_teeth fuera de rango (C={C}): {bad}")
    info = de.class_info(data)
    log(f"[SANITY] C={C} | bg_frac {info['bg_frac']} | n={ {s: len(data[s]) for s in data} } | teeth={teeth}")
    log(f"[SANITY] bg_weight={args.bg_weight} d21={d21} normalize={not args.no_normalize} "
        f"select_metric={args.select_metric} eval_bs={args.eval_batch_size}")
    align = _alignment_check(data, log, args.skip_alignment_check)

    arch = mdl.arch_of(model, args)
    args.arch = arch
    args.model = model
    run_meta: Dict[str, Any] = {
        "script": f"train_{model}.py (scripts_definitivos)", "model": model, "start_time": datetime.now().isoformat(timespec="seconds"),
        "args": {k: v for k, v in vars(args).items()}, "arch": arch, "num_classes": C, "optimizer": mdl.OPTIMIZER[model],
        "dataset": {"dir": str(data_dir), "meta": _dataset_meta(data_dir), "alignment": align,
                    "index_fingerprint": {s: (dt.fingerprint(data[s].rows) if data[s].rows else "") for s in data}},
        "python": sys.version.split()[0], "platform": platform.platform(), "amp_forced_off": amp_forced_off,
    }
    if args.dry_run:
        dh.save_json(run_meta, out_dir / "run_meta_dryrun.json")
        log("[DRY RUN] datos, index y configuración OK. No se entrenó.")
        return {"dry_run": True, "run_meta": run_meta}

    if engine_factory is None:
        import dental_torch as dtorch
        dtorch.set_seed(args.seed)
        device = dtorch.pick_device(args.device)
        run_meta["device"] = str(device)
        try:
            import torch
            run_meta["torch"] = torch.__version__
        except Exception:  # noqa: BLE001
            pass
        net = mdl.build_model(model, args, C)
        engine = dtorch.TorchEngine(net, device, C, bg, args.bg_weight, mdl.OPTIMIZER[model], args.lr, args.weight_decay,
                                    args.epochs, args.grad_clip, args.use_amp)
        run_meta["n_params"] = int(sum(p.numel() for p in net.parameters()))
    else:
        engine = engine_factory(args, C)
    mc = de.MetricCfg(C, bg, d21, teeth)
    rows = [int(x) for x in args.infer_rows.split(",")] if args.infer_rows else None

    if args.infer_only:
        engine.load(out_dir / "best.pt")
        de.export_inference(engine, data[args.infer_split], mc, args, out_dir, args.infer_split, args.infer_examples,
                            rows=rows, log=log, png=not args.no_infer_png)
        log("[infer_only] listo (no se entrenó ni se tocaron métricas/checkpoints).")
        return {"infer_only": True}

    dh.save_json(run_meta, out_dir / "run_meta.json")
    best_epoch, best_val = de.fit(engine, data, mc, args, out_dir, log=log)
    de.final_reports(engine, data, mc, args, out_dir, best_epoch, log=log)
    if args.do_infer:
        de.export_inference(engine, data[args.infer_split], mc, args, out_dir, args.infer_split, args.infer_examples,
                            rows=rows, log=log, png=not args.no_infer_png)
    run_meta.update({"end_time": datetime.now().isoformat(timespec="seconds"), "elapsed_sec": time.time() - t0,
                     "best_epoch": int(best_epoch), f"best_val_{args.select_metric}": float(best_val)})
    dh.save_json(run_meta, out_dir / "run_meta.json")
    log(f"[done] tiempo total {dh.fmt_hms(time.time() - t0)}")
    return {"best_epoch": best_epoch, "best_val": best_val, "run_meta": run_meta}
