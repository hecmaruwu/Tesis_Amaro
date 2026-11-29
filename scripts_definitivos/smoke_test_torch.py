#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
smoke_test_torch.py -- PRUEBA RÁPIDA EN TU SERVIDOR (necesita torch; ~2-6 min en GPU, algo más en CPU).

En el sandbox donde se escribió el código NO había torch, así que la capa torch (dental_torch.py + los modelos)
no se ejecutó allí. Este script la verifica con datos sintéticos pequeños, para los 4 modelos:

  A. el modelo construye y devuelve logits [B,N,C]
  B. la pérdida (loss_sum / w_sum) == nn.CrossEntropyLoss(weight=w) (media ponderada)
  C. eval_batch es determinista con la misma semilla (PointNet++ y Transformer usan azar en el forward)
  D. 25 pasos sobre un mismo lote bajan la pérdida (el backward/optimizador/AMP funcionan)
  E. normalize_unit_sphere (numpy) == la función torch original
  F. corrida completa de 2 épocas (cli.run): archivos, historia, métricas finitas, best.pt cargable con la clave "model"
  G. --resume sobre la corrida terminada no rompe nada y no cambia la historia
  H. infer_checkpoint sobre el mismo dataset genera reportes y manifest con nombres

Uso:   python smoke_test_torch.py                 (todos los modelos, cuda si hay)
       python smoke_test_torch.py --models dgcnn --device cpu
Termina con código 0 si todo pasó. Pegue la tabla final si algo falla.
"""
import argparse
import json
import math
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dental_trace as dt  # noqa: E402

C, N = 15, 1024
FDI = [0, 11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27]


def make_arch(rng, n):
    """Herradura sintética con 14 dientes + fondo (etiquetas internas 0..14; d11=1, d21=8, d22=9)."""
    a, b = rng.uniform(0.8, 1.2), rng.uniform(0.9, 1.3)
    n_bg = int(n * rng.uniform(0.45, 0.6)); n_t = n - n_bg
    t = rng.random(n_t); seg = np.minimum((t * 14).astype(int), 13)
    right = seg < 7; rank = np.where(right, 6 - seg, seg - 7)
    lab_t = np.where(right, 1 + rank, 8 + rank)
    th = np.pi * (0.06 + 0.88 * t); rad = 1.0 + rng.normal(0, 0.03, n_t)
    P_t = np.stack([a * rad * np.cos(th), b * rad * np.sin(th), rng.uniform(0, 0.35, n_t)], 1)
    tb = rng.random(n_bg); thb = np.pi * (0.04 + 0.92 * tb); rb = rng.uniform(0.55, 1.35, n_bg)
    P_b = np.stack([a * rb * np.cos(thb), b * rb * np.sin(thb), rng.uniform(-0.45, 0.08, n_bg)], 1)
    P = np.concatenate([P_t, P_b]).astype(np.float32); L = np.concatenate([lab_t, np.zeros(n_bg, int)]).astype(np.int64)
    p = rng.permutation(n)
    return P[p], L[p]


def make_dataset(root: Path, n_base=8, K=2, n_val=4, n_test=4, seed=0):
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)

    def block(n, prefix):
        Xs, Ys = zip(*[make_arch(rng, N) for _ in range(n)])
        return np.stack(Xs), np.stack(Ys), [f"{prefix}{i:03d}" for i in range(n)]
    Xb, Yb, nb = block(n_base, "train")
    Xv, Yv, nv = block(n_val, "val"); Xt, Yt, nt = block(n_test, "test")
    # copias "aumentadas": rotación pequeña en Z + jitter (etiquetas alineadas por construcción)
    Xa, Ya = [Xb], [Yb]
    for _ in range(K):
        th = rng.uniform(-0.2, 0.2, (n_base, 1, 1)).astype(np.float32)
        R = np.concatenate([np.cos(th) * Xb[..., :1] - np.sin(th) * Xb[..., 1:2], np.sin(th) * Xb[..., :1] + np.cos(th) * Xb[..., 1:2], Xb[..., 2:]], axis=2)
        Xa.append((R + rng.normal(0, 0.003, R.shape)).astype(np.float32)); Ya.append(Yb.copy())
    Xtr, Ytr = np.concatenate(Xa), np.concatenate(Ya)
    for s, X, Y in (("train", Xtr, Ytr), ("val", Xv, Yv), ("test", Xt, Yt)):
        np.savez_compressed(root / f"X_{s}.npz", X=X.astype(np.float32)); np.savez_compressed(root / f"Y_{s}.npz", Y=Y.astype(np.int32))
    base = [{"sample_name": s, "patient_id": s, "jaw": "upper"} for s in nb]
    dt.write_index(dt.index_path(root, "train"), dt.expand_train_index(base, K, "train"), dt.FIRST_COLS)
    dt.write_index(dt.index_path(root, "val"), dt.eval_index([{"sample_name": s, "patient_id": s, "jaw": "upper"} for s in nv], "val"), dt.FIRST_COLS)
    dt.write_index(dt.index_path(root, "test"), dt.eval_index([{"sample_name": s, "patient_id": s, "jaw": "upper"} for s in nt], "test"), dt.FIRST_COLS)
    (root / "artifacts").mkdir(exist_ok=True)
    json.dump({"id2idx": {str(v): i for i, v in enumerate(FDI)}}, open(root / "artifacts" / "label_map.json", "w"))
    return root


class Report:
    def __init__(self):
        self.rows = []

    def check(self, model, name, fn):
        t0 = time.time()
        try:
            info = fn()
            self.rows.append((model, name, "PASS", f"{time.time() - t0:.1f}s", info or ""))
            print(f"  [PASS] {name} {info or ''}")
        except Exception as e:  # noqa: BLE001
            self.rows.append((model, name, "FAIL", f"{time.time() - t0:.1f}s", repr(e)[:200]))
            print(f"  [FAIL] {name}: {e!r}")
            traceback.print_exc()

    def summary(self):
        print("\n" + "=" * 90)
        for r in self.rows:
            print(f"{r[0]:<20} {r[1]:<42} {r[2]:<5} {r[3]:>7}  {r[4]}")
        bad = [r for r in self.rows if r[2] == "FAIL"]
        print("=" * 90)
        print("RESULTADO:", "TODO OK" if not bad else f"{len(bad)} FALLO(S)")
        return 0 if not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="pointnet,pointnetpp,dgcnn,pointnettransformer")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--keep", action="store_true", help="no borrar la carpeta temporal")
    ap.add_argument("--dry", action="store_true", help="solo genera datos y valida plumbing sin torch")
    a = ap.parse_args(argv)
    tmp = Path(tempfile.mkdtemp(prefix="smoke_dental_"))
    data = make_dataset(tmp / "data")
    rep = Report()
    import dental_cli as cli
    import dental_engine as de
    import dental_models as mdl
    if a.dry:
        for m in a.models.split(","):
            rep.check(m, "dry_run (datos+index+alineación)", lambda m=m: cli.run(m, ["--data_dir", str(data), "--out_dir", str(tmp / f"dry_{m}"), "--dry_run"]) and "ok")
        return rep.summary()
    import torch
    import torch.nn as nn
    import dental_torch as dtorch
    print(f"torch {torch.__version__} | cuda={torch.cuda.is_available()} | device pedido={a.device}")
    dev_name = a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu"
    amp = dev_name == "cuda"
    d = de.load_data(data, log=print)
    for m in a.models.split(","):
        print(f"\n=== {m} ===")
        args = mdl.finalize_args(m, cli.build_parser(m).parse_args(["--data_dir", str(data), "--out_dir", str(tmp / m)]))
        device = dtorch.pick_device(dev_name)
        state = {}
        amp_m = amp and m not in mdl.AMP_UNSAFE        # PointNet++ se prueba en fp32 (con AMP da NaN; ver check I)

        def build():
            dtorch.set_seed(0)
            net = mdl.build_model(m, args, C)
            state["eng"] = dtorch.TorchEngine(net, device, C, 0, 0.03, mdl.OPTIMIZER[m], 1e-3, 1e-4, 2, 1.0, amp_m)
            xyz, y = d["train"].get([0, 1, 2, 3])
            state["xyz"], state["y"] = xyz, y
            with torch.no_grad():
                net.eval()
                out = net(torch.from_numpy(xyz).to(device))
            assert tuple(out.shape) == (4, N, C), out.shape
            return f"params={sum(p.numel() for p in net.parameters()):,}"
        rep.check(m, "A modelo construye, logits [B,N,C]", build)
        if "eng" not in state:
            continue
        eng = state["eng"]

        def loss_equiv():
            eng.set_eval()
            x = torch.from_numpy(state["xyz"]).to(device); y = torch.from_numpy(state["y"]).to(device)
            with torch.no_grad():
                torch.manual_seed(5); logits = eng.model(x)
                ls, ws = eng._loss(logits, y)
                ref = nn.CrossEntropyLoss(weight=eng.w)(logits.reshape(-1, C).float(), y.reshape(-1))
            assert abs(float(ls / ws) - float(ref)) < 1e-5, (float(ls / ws), float(ref))
            return f"{float(ref):.5f}"
        rep.check(m, "B pérdida == CrossEntropyLoss(weight)", loss_equiv)

        def determinism():
            p1, l1, _ = eng.eval_batch(state["xyz"][:1], state["y"][:1], 77)
            p2, l2, _ = eng.eval_batch(state["xyz"][:1], state["y"][:1], 77)
            agree = float((p1 == p2).mean())
            assert agree >= 0.999 and abs(l1 - l2) <= 1e-3 * max(1.0, abs(l1)), (agree, l1, l2)
            p3, _, _ = eng.eval_batch(state["xyz"][:1], state["y"][:1], 78)
            return f"misma semilla: coincidencia {agree:.4f}; otra semilla: {float((p1 == p3).mean()):.4f}"
        rep.check(m, "C eval determinista por semilla", determinism)

        def overfit():
            eng.set_train()
            vals = []
            for it in range(25):
                _, ls, ws = eng.train_batch(state["xyz"], state["y"])
                vals.append(ls / ws)
                assert math.isfinite(vals[-1]) and ws > 0
            first, last = vals[0], float(np.mean(vals[-5:]))
            assert last < first * 0.95, (first, last)
            return f"loss {first:.3f} -> {last:.3f} (media de los últimos 5)"
        rep.check(m, "D 25 pasos bajan la pérdida", overfit)

        if m in mdl.AMP_UNSAFE and dev_name == "cuda":
            def amp_diag():
                """Informativo (no falla): ¿se reproduce el NaN con AMP y es por la distancia en fp16 de three_nn?"""
                out = []
                try:
                    from model_pointnetpp import three_nn
                    xyz_t = torch.from_numpy(state["xyz"]).to(device)
                    with torch.no_grad():
                        d32, _ = three_nn(xyz_t, xyz_t[:, :256])
                        with dtorch._autocast(True):
                            d16, _ = three_nn(xyz_t, xyz_t[:, :256])
                    out.append(f"three_nn fp32: dtype={d32.dtype} min={float(d32.min()):.1e} | autocast: dtype={d16.dtype} min={float(d16.min()):.1e} "
                               f"n(dist<=0)={int((d16 <= 0).sum())} n(1/dist no finito)={int((~torch.isfinite(1.0 / d16.float())).sum())}")
                except Exception as e:  # noqa: BLE001
                    out.append(f"three_nn: no se pudo medir ({e!r})")
                try:
                    dtorch.set_seed(0)
                    e2 = dtorch.TorchEngine(mdl.build_model(m, args, C), device, C, 0, 0.03, mdl.OPTIMIZER[m], 3e-4, 1e-4, 2, 1.0, True)
                    e2.set_train()
                    ls = [e2.train_batch(state["xyz"], state["y"])[1] for _ in range(3)]
                    out.append("3 pasos con AMP: " + ("pérdida NaN/inf (confirmado: el CLI desactiva AMP en este modelo)"
                                                      if not all(math.isfinite(v) for v in ls) else "pérdida finita (no se reprodujo)"))
                except Exception as e:  # noqa: BLE001
                    out.append(f"AMP: {e!r}")
                return " || ".join(out)
            rep.check(m, "I diagnóstico AMP (informativo)", amp_diag)

        def norm():
            x = d["train"].X[:3]
            ours = de.normalize_unit_sphere_np(x)
            for i in range(3):
                t = torch.from_numpy(x[i]); c = t.mean(0, keepdim=True); z = t - c
                r = torch.norm(z, dim=1).max().clamp_min(1e-9)
                assert np.allclose(ours[i], (z / r).numpy(), atol=1e-6)
        rep.check(m, "E normalización numpy == torch", norm)

        out = tmp / f"run_{m}"
        extra = ["--use_amp"] if amp else []

        def full():
            cli.run(m, ["--data_dir", str(data), "--out_dir", str(out), "--epochs", "2", "--batch_size", "4", "--train_eval_n", "4",
                        "--device", dev_name, "--bootstrap", "20", "--do_infer", "--infer_examples", "2", *extra])
            for f in ("history.json", "metrics_epoch.csv", "best.pt", "last.pt", "run_meta.json", "test_metrics_filtered.json",
                      "test_report.json", "test_per_sample.csv", "val_metrics_filtered.json", "inference/inference_manifest.csv"):
                assert (out / f).exists(), f
            h = json.load(open(out / "history.json"))
            assert len(h["val_loss"]) == 2 and len(h["train_eval_d21_f1"]) == 2
            assert all(math.isfinite(v) for k in ("val_loss", "train_loss", "val_f1_macro") for v in h[k])
            meta = json.load(open(out / "run_meta.json"))
            if m in mdl.AMP_UNSAFE and amp:
                assert meta["amp_forced_off"] and meta["args"]["use_amp"] is False, meta.get("amp_forced_off")
            ck = dtorch.torch_load(out / "best.pt", map_location="cpu")
            net = mdl.build_model(m, args, C)
            net.load_state_dict(ck["model"])
            t = json.load(open(out / "test_metrics_filtered.json"))
            return f"test f1_macro={t['f1_macro']:.3f} d21_f1={t['d21_f1']:.3f} n_valid={t['n_valid_samples']}"
        rep.check(m, "F corrida completa 2 épocas + reportes", full)

        def resume():
            before = json.load(open(out / "history.json"))
            cli.run(m, ["--data_dir", str(data), "--out_dir", str(out), "--epochs", "2", "--batch_size", "4", "--train_eval_n", "4",
                        "--device", dev_name, "--bootstrap", "20", "--resume", *extra])
            assert json.load(open(out / "history.json")) == before
        rep.check(m, "G --resume sobre corrida terminada", resume)

        def infer():
            import infer_checkpoint as ic
            o = ic.main(["--run_dir", str(out), "--data_dir", str(data), "--split", "test", "--max_examples", "2", "--device", dev_name])
            assert (o / "test_per_sample.csv").exists() and (o / "inference" / "inference_manifest.csv").exists()
            names = [r.split(",")[1] for r in (o / "test_per_sample.csv").read_text().splitlines()[1:]]
            assert names[0].startswith("test")
        rep.check(m, "H infer_checkpoint con nombres del index", infer)
    rc = rep.summary()
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        print("carpeta temporal:", tmp)
    return rc


if __name__ == "__main__":
    sys.exit(main())
