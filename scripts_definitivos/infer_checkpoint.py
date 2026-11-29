#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
infer_checkpoint.py -- evalúa / exporta inferencia de un checkpoint sobre CUALQUIER dataset (con index estricto).

Reemplaza a infer_test_sin_control_fondo.py y a los --infer_only de los scripts antiguos. Usa exactamente las mismas
métricas por muestra del entrenamiento, así que el número de «sin control de fondo» es comparable con el de «con cap».
Acepta también best.pt de los scripts patch_v2 (clave "model"); en ese caso pase los flags de arquitectura si no
son los de la tesis.

Ejemplos:
  # lo entrenado con cap 0.8, evaluado en el test natural (sin cap):
  python infer_checkpoint.py --model dgcnn --run_dir outputs/dgcnn/exp05 --data_dir fixed_split/8192/NATURAL --split test
  # solo 6 casos concretos con figuras (nombres reales desde index_test.csv):
  python infer_checkpoint.py --run_dir outputs/pointnetpp/exp04 --split test --rows 3,17,40 --no_report
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dental_cli as cli  # noqa: E402
import dental_engine as de  # noqa: E402
import dental_history as dh  # noqa: E402
import dental_metrics as dm  # noqa: E402
import dental_models as mdl  # noqa: E402


def main(argv=None, engine_factory=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--model", choices=mdl.MODELS, default=None)
    pre.add_argument("--run_dir", default=None)
    pre.add_argument("--ckpt", default=None)
    pre.add_argument("--split", choices=["train", "val", "test"], default="test")
    pre.add_argument("--max_examples", type=int, default=12)
    pre.add_argument("--no_report", action="store_true")
    pre.add_argument("--no_infer", action="store_true", help="solo métricas, sin npy/png")
    known, rest = pre.parse_known_args(argv)

    meta = {}
    if known.run_dir and (Path(known.run_dir) / "run_meta.json").exists():
        meta = json.loads((Path(known.run_dir) / "run_meta.json").read_text(encoding="utf-8"))
    model = known.model or meta.get("model")
    if model is None:
        raise SystemExit("--model es obligatorio (no hay run_meta.json con el nombre del modelo)")
    p = cli.build_parser(model, require_io=False)
    if meta.get("arch"):
        p.set_defaults(**{k: v for k, v in meta["arch"].items() if k not in ("use_pos_mlp", "norm_first")})
    base_args = (meta.get("args") or {})
    for k in ("bg_index", "bg_weight", "d21_internal", "neighbor_teeth", "no_normalize"):
        if k in base_args:
            p.set_defaults(**{k: base_args[k]})
    if meta.get("dataset", {}).get("dir"):
        p.set_defaults(data_dir=meta["dataset"]["dir"])
    args = mdl.finalize_args(model, p.parse_args(rest))
    if meta.get("arch") and model == "pointnettransformer" and not (args.no_pos_mlp or args.no_norm_first):
        args.use_pos_mlp = bool(meta["arch"].get("use_pos_mlp", True)); args.norm_first = bool(meta["arch"].get("norm_first", True))
    if not args.data_dir:
        raise SystemExit("--data_dir es obligatorio")
    ckpt = Path(known.ckpt) if known.ckpt else (Path(known.run_dir) / "best.pt" if known.run_dir else None)
    if ckpt is None or not ckpt.exists():
        raise SystemExit(f"no encuentro el checkpoint ({ckpt}); use --run_dir o --ckpt")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (Path(known.run_dir or ckpt.parent) / f"infer_{known.split}_{data_dir.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log = lambda m: dh.log_line(m, out_dir / "infer.log")  # noqa: E731

    data = de.load_data(data_dir, normalize=not args.no_normalize, allow_no_index=args.allow_no_index, log=log, splits=[known.split])
    C = int(meta.get("num_classes") or cli.infer_num_classes(data_dir, data, args.num_classes, log))
    if int(data[known.split].Y.max()) >= C:
        raise SystemExit(f"el dataset tiene etiquetas hasta {int(data[known.split].Y.max())} pero el modelo tiene C={C}")
    bg, d21 = int(args.bg_index), int(args.d21_internal)
    mc = de.MetricCfg(C, bg, d21, dm.parse_teeth(args.neighbor_teeth))
    args.arch, args.model = mdl.arch_of(model, args), model

    if engine_factory is None:
        import dental_torch as dtorch
        dtorch.set_seed(args.seed)
        device = dtorch.pick_device(args.device)
        engine = dtorch.TorchEngine(mdl.build_model(model, args, C), device, C, bg, args.bg_weight, mdl.OPTIMIZER[model],
                                    args.lr, args.weight_decay, 1, args.grad_clip, False)
    else:
        engine = engine_factory(args, C)
    engine.load(ckpt)
    log(f"[INFER] {model} ckpt={ckpt} dataset={data_dir} split={known.split} n={len(data[known.split])}")
    be = int(meta.get("best_epoch", -1))
    if not known.no_report:
        de.final_reports(engine, data, mc, args, out_dir, be, log=log, splits=[known.split], load_ckpt=None)
    if not known.no_infer:
        rows = [int(x) for x in args.infer_rows.split(",")] if args.infer_rows else None
        de.export_inference(engine, data[known.split], mc, args, out_dir, known.split, known.max_examples or args.infer_examples,
                            rows=rows, log=log, png=not args.no_infer_png)
    dh.save_json({"model": model, "ckpt": str(ckpt), "data_dir": str(data_dir), "split": known.split, "num_classes": C,
                  "arch": args.arch, "source_run_meta": bool(meta)}, out_dir / "infer_meta.json")
    return out_dir


if __name__ == "__main__":
    main()
