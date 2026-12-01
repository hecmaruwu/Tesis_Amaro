# -*- coding: utf-8 -*-
"""Pruebas SINTÉTICAS del k-fold por paciente (1-dic-2026): 06_make_kfold.py, scripts_last_version/run_kfold.sh y
07_aggregate_kfold.py. No tocan datos reales ni la GPU. Solo numpy (sin torch).
    cd scripts_definitivos && python -m pytest tests/test_kfold.py -q -p no:cacheprovider"""
import csv, json, os, re, shutil, subprocess, sys, pathlib
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LAST = ROOT.parent / "scripts_last_version"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import synth, dental_trace as dt

NPTS = 300


def run(cmd, ok=True, env=None, cwd=None):
    e = dict(os.environ); e.update(env or {})
    r = subprocess.run([sys.executable] + [str(c) for c in cmd], capture_output=True, text=True, env=e, cwd=cwd)
    if ok:
        assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
    return r


def idx_names(d, sp):
    return [r["sample_name"] for r in dt.read_index(dt.index_path(d, sp))]


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    base = tmp_path_factory.mktemp("kf_src")
    raw = base / "raw"; synth.write_processed(raw, n_samples=100, n_points=NPTS, seed=5)
    out = base / "merged_upper_only_splitseed42"
    run([ROOT / "02_build_merged.py", "--in_root", raw, "--out_dir", out, "--n_points", NPTS, "--jaws", "upper", "--seed", 42])
    return out


@pytest.fixture(scope="module")
def folds(tmp_path_factory, src):
    out = tmp_path_factory.mktemp("kf_out")
    run([ROOT / "06_make_kfold.py", "--src_merged", src, "--out_root", out, "--k", 5, "--seed", 42])
    return out


def all_names(src):
    return [n for sp in ("train", "val", "test") for n in idx_names(src, sp)]


def test_folds_are_valid_cross_validation(src, folds):
    names = set(all_names(src))
    assert len(names) == 100
    tests = []
    for f in range(5):
        d = folds / f"merged_upper_only_kfold5seed42_f{f}"
        s = {sp: idx_names(d, sp) for sp in ("train", "val", "test")}
        assert (len(s["train"]), len(s["val"]), len(s["test"])) == (70, 10, 20), (f, {k: len(v) for k, v in s.items()})
        a, b, c = map(set, (s["train"], s["val"], s["test"]))
        assert not (a & b) and not (a & c) and not (b & c) and a | b | c == names
        tests.append(c)
        for sp in s:                       # index consistente con los arreglos y row_i = 0..n-1
            rows = dt.read_index(dt.index_path(d, sp))
            dt.validate_index(rows, np.load(d / f"X_{sp}.npz")["X"].shape[0], sp, "test")
            assert np.load(d / f"Y_{sp}.npz")["Y"].shape[0] == len(rows)
        assert (d / "artifacts" / "label_map.json").exists()
        meta = json.loads((d / "artifacts" / "meta.json").read_text())
        assert meta["kfold"]["fold"] == f and meta["kfold"]["n_test"] == 20 and meta["split_by_patient"] is True
    assert sum(len(t) for t in tests) == 100 and set().union(*tests) == names      # cada caso es test UNA vez
    assert not list(folds.glob(".tmp_*"))


def test_arrays_match_source_by_name(src, folds):
    srcmap = {}
    for sp in ("train", "val", "test"):
        X = np.load(src / f"X_{sp}.npz")["X"]; Y = np.load(src / f"Y_{sp}.npz")["Y"]
        for i, n in enumerate(idx_names(src, sp)):
            srcmap[n] = (X[i], Y[i])
    d = folds / "merged_upper_only_kfold5seed42_f3"
    for sp in ("train", "val", "test"):
        X = np.load(d / f"X_{sp}.npz")["X"]; Y = np.load(d / f"Y_{sp}.npz")["Y"]
        for i, n in enumerate(idx_names(d, sp)):
            assert np.array_equal(X[i], srcmap[n][0]) and np.array_equal(Y[i], srcmap[n][1])


def test_assignment_csv_consistent_with_folds(src, folds):
    asg = list(csv.DictReader(open(folds / "kfold_assignments" / "merged_upper_only_kfold5seed42_assignment.csv")))
    assert len(asg) == 100
    for f in range(5):
        d = folds / f"merged_upper_only_kfold5seed42_f{f}"
        for sp in ("train", "val", "test"):
            assert {r["sample_name"] for r in asg if r[f"role_f{f}"] == sp} == set(idx_names(d, sp))
    assert all(r[f"role_f{r['test_fold']}"] == "test" for r in asg)
    meta = json.load(open(folds / "kfold_assignments" / "merged_upper_only_kfold5seed42_assignment_meta.json"))
    assert meta["coverage_ok"] is True and len(meta["fingerprint_sha1"]) == 40


def test_deterministic_and_seed_sensitive(src, tmp_path):
    def asg(seed, tag):
        o = tmp_path / tag
        run([ROOT / "06_make_kfold.py", "--src_merged", src, "--out_root", o, "--k", 5, "--seed", seed, "--assignment_only"])
        return open(next((o / "kfold_assignments").glob("*_assignment.csv"))).read()
    a1, a2, b = asg(42, "a1"), asg(42, "a2"), asg(7, "b")
    assert a1 == a2 and a1 != b


def test_never_overwrites_and_dry_run_writes_nothing(src, tmp_path):
    o = tmp_path / "o"
    r = run([ROOT / "06_make_kfold.py", "--src_merged", src, "--out_root", o, "--k", 5, "--dry_run"])
    assert "[DRY]" in r.stdout and not o.exists()
    run([ROOT / "06_make_kfold.py", "--src_merged", src, "--out_root", o, "--k", 5, "--folds", "0,2"])
    assert sorted(p.name for p in o.glob("merged_*")) == ["merged_upper_only_kfold5seed42_f0", "merged_upper_only_kfold5seed42_f2"]
    keep = (o / "merged_upper_only_kfold5seed42_f0" / "X_test.npz").stat().st_mtime_ns
    r2 = run([ROOT / "06_make_kfold.py", "--src_merged", src, "--out_root", o, "--k", 5, "--folds", "0"], ok=False)
    assert r2.returncode != 0 and "no se sobrescribe" in (r2.stdout + r2.stderr)
    assert (o / "merged_upper_only_kfold5seed42_f0" / "X_test.npz").stat().st_mtime_ns == keep


def test_k10_sizes(src, tmp_path):
    o = tmp_path / "o10"
    run([ROOT / "06_make_kfold.py", "--src_merged", src, "--out_root", o, "--k", 10, "--folds", "0,9"])
    for f in (0, 9):
        d = o / f"merged_upper_only_kfold10seed42_f{f}"
        assert [len(idx_names(d, sp)) for sp in ("train", "val", "test")] == [80, 10, 10]


def test_patients_with_two_arches_never_split(tmp_path):
    raw = tmp_path / "raw"; base = synth.write_processed(raw, n_samples=60, n_points=NPTS, seed=9, prefix="pat")
    for d in sorted(base.glob("pat*")):
        shutil.copytree(d, base / (d.name + "_b"))
    m = tmp_path / "m"
    run([ROOT / "02_build_merged.py", "--in_root", raw, "--out_dir", m, "--n_points", NPTS, "--jaws", "upper", "--seed", 3])
    o = tmp_path / "o"
    run([ROOT / "06_make_kfold.py", "--src_merged", m, "--out_root", o, "--k", 5, "--seed", 42, "--patient_regex", r"^(pat\d+)", "--assignment_only"])
    asg = list(csv.DictReader(open(next((o / "kfold_assignments").glob("*_assignment.csv")))))
    assert len(asg) == 120
    by_pat = {}
    for r in asg:
        by_pat.setdefault(r["patient_id"], []).append(tuple(r[f"role_f{f}"] for f in range(5)))
    assert len(by_pat) == 60 and all(len(set(v)) == 1 and len(v) == 2 for v in by_pat.values())   # mismos roles en los 5 folds


def test_groups_csv_keeps_near_duplicates_together_and_rejects_typos(src, tmp_path):
    names = sorted(all_names(src))
    pairs = [(names[i], names[i + 1]) for i in range(0, 20, 2)]        # 10 pares casi duplicados
    g = tmp_path / "g.csv"
    g.write_text("sample_name,group\n" + "".join(f"{a},pair{i}\n{b},pair{i}\n" for i, (a, b) in enumerate(pairs)))
    o = tmp_path / "o"
    run([ROOT / "06_make_kfold.py", "--src_merged", src, "--out_root", o, "--k", 5, "--groups_csv", g, "--assignment_only"])
    asg = {r["sample_name"]: r for r in csv.DictReader(open(next((o / "kfold_assignments").glob("*_assignment.csv"))))}
    for a, b in pairs:
        assert [asg[a][f"role_f{f}"] for f in range(5)] == [asg[b][f"role_f{f}"] for f in range(5)]
    bad = tmp_path / "bad.csv"; bad.write_text("sample_name,group\nno_existe_000,x\n")
    r = run([ROOT / "06_make_kfold.py", "--src_merged", src, "--out_root", tmp_path / "o2", "--groups_csv", bad, "--assignment_only"], ok=False)
    assert r.returncode != 0 and "no está en el merged" in (r.stdout + r.stderr)


def test_missing_class_coverage_is_detected(src, tmp_path):
    m = tmp_path / "m"; shutil.copytree(src, m)
    first = True
    for sp in ("train", "val", "test"):       # la clase 7 queda en UNA sola muestra: no puede estar en train, val y test a la vez
        Y = np.load(m / f"Y_{sp}.npz")["Y"].copy()
        for i in range(len(Y)):
            if first and (Y[i] == 7).any():
                first = False
                continue
            Y[i][Y[i] == 7] = 6
        np.savez_compressed(m / f"Y_{sp}.npz", Y=Y)
    r = run([ROOT / "06_make_kfold.py", "--src_merged", m, "--out_root", tmp_path / "o", "--k", 5, "--max_tries", 4, "--assignment_only"], ok=False)
    assert r.returncode != 0 and "clases ausentes" in (r.stdout + r.stderr)
    r = run([ROOT / "06_make_kfold.py", "--src_merged", m, "--out_root", tmp_path / "o3", "--k", 5, "--max_tries", 4, "--assignment_only", "--allow_missing_coverage"])
    assert "[WARN]" in r.stdout


def test_old_merged_index_without_row_i_is_tolerated(src, tmp_path):
    """Merged antiguos solo traen idx global (sin row_i): se asume el mismo orden que el .npz y se avisa; el fold sale con row_i valido."""
    m = tmp_path / "m"; shutil.copytree(src, m)
    for sp in ("train", "val", "test"):
        rows = dt.read_index(dt.index_path(m, sp))
        dt.write_index(dt.index_path(m, sp), [{k: v for k, v in r.items() if k != "row_i"} for r in rows], ("sample_name",))
    o = tmp_path / "o"
    r = run([ROOT / "06_make_kfold.py", "--src_merged", m, "--out_root", o, "--k", 5, "--folds", "0"])
    assert "no tiene row_i" in r.stdout
    d = o / "m_kfold5seed42_f0"
    for sp in ("train", "val", "test"):
        dt.validate_index(dt.read_index(dt.index_path(d, sp)), np.load(d / f"X_{sp}.npz")["X"].shape[0], sp, "t")


def test_old_merged_without_index_csv_uses_recuperar_nombres_y_index_dir(tmp_path):
    """Caso REAL (1-dic): el merged ..._splitseed42 lo hizo build_merged_pointcloud_dataset_surf_upper_only.py y NO tiene index_*.csv.
    Flujo: (1) 06 se detiene con un mensaje que nombra recuperar_nombres_casos.py; (2) ese script reconstruye los nombres (verificados por
    huella) en OTRA carpeta; (3) 06 --index_dir arma los folds y cada fila conserva el arreglo del caso con ese nombre."""
    old_builder = LAST / "build_merged_pointcloud_dataset_surf_upper_only.py"
    recover = LAST / "recuperar_nombres_casos.py"
    if not (old_builder.exists() and recover.exists()):
        pytest.skip("faltan scripts_last_version/build_merged_..._upper_only.py o recuperar_nombres_casos.py")
    raw = tmp_path / "raw"
    synth.write_processed(raw, n_samples=100, n_points=NPTS, seed=11, jaw="surf_sample_global_upper", layout="B")
    old = tmp_path / "merged_200000_safe_excl_wisdom_upper_only_splitseed42"
    run([old_builder, "--in_root", raw, "--out_dir", old, "--n_points", NPTS, "--seed", 42])
    assert not any(old.glob("index_*.csv")), "el merged antiguo no debe traer index_*.csv"
    out0 = tmp_path / "o0"
    r = run([ROOT / "06_make_kfold.py", "--src_merged", old, "--out_root", out0, "--k", 5, "--dry_run"], ok=False)
    assert r.returncode != 0 and "recuperar_nombres_casos.py" in (r.stdout + r.stderr) and "--index_dir" in (r.stdout + r.stderr)
    idx = tmp_path / "trazabilidad"
    r = run([recover, "--root", raw / "surf_sample_global_upper", "--merged_dir", old, "--seed", 42, "--out_dir", idx])
    assert r.stdout.count("-> OK") == 3 and "-> NO COINCIDE" not in r.stdout
    o = tmp_path / "o"
    r = run([ROOT / "06_make_kfold.py", "--src_merged", old, "--index_dir", idx, "--out_root", o, "--k", 5, "--dry_run"])
    assert not list(o.glob("*")) if o.exists() else True
    run([ROOT / "06_make_kfold.py", "--src_merged", old, "--index_dir", idx, "--out_root", o, "--k", 5, "--folds", "0,3"])
    d = o / "merged_200000_safe_excl_wisdom_upper_only_kfold5seed42_f0"
    assert d.exists()
    # el arreglo de cada fila coincide con el del merged antiguo para el MISMO nombre
    old_rows = {}
    for sp in ("train", "val", "test"):
        X = np.load(old / f"X_{sp}.npz")["X"]
        names = [rw["sample_name"] for rw in dt.read_index(dt.index_path(idx, sp))]
        assert len(names) == X.shape[0]
        for nm, x in zip(names, X):
            old_rows[nm] = x
    n_checked = 0
    for sp in ("train", "val", "test"):
        Xf = np.load(d / f"X_{sp}.npz")["X"]
        for rw, x in zip(dt.read_index(dt.index_path(d, sp)), Xf):
            assert np.array_equal(old_rows[rw["sample_name"]], x)
            n_checked += 1
    assert n_checked == 100
    # los 5 tests (folds 0 y 3 aqui) son disjuntos
    t0 = {rw["sample_name"] for rw in dt.read_index(dt.index_path(d, "test"))}
    d3 = o / "merged_200000_safe_excl_wisdom_upper_only_kfold5seed42_f3"
    t3 = {rw["sample_name"] for rw in dt.read_index(dt.index_path(d3, "test"))}
    assert t0.isdisjoint(t3) and len(t0) == len(t3) == 20


def test_fold_goes_through_the_real_builder_without_moving_cases(src, folds, tmp_path):
    """El test de cada fold debe sobrevivir intacto al constructor (con --ensure_coverage, como en la tesis)."""
    d = folds / "merged_upper_only_kfold5seed42_f1"
    out = tmp_path / "fx"
    run([ROOT / "03_build_fixed_split.py", "--dataset_dir", d, "--out_dir", out, "--N", 128, "--sampling_method", "random", "--cap_bg", 0.8,
         "--seed", 42, "--use_augmentation", "--augment_times", 2, "--ensure_coverage"])
    for sp in ("val", "test"):
        assert idx_names(out, sp) == idx_names(d, sp)
    base_train = [r["sample_name"] for r in dt.read_index(dt.index_path(out, "train")) if str(r.get("aug_id", "0")) in ("0", "")]
    assert set(base_train) == set(idx_names(d, "train"))


# ------------------------------------------------------------------------------------------------ run_kfold.sh
SH = LAST / "run_kfold.sh"
needs_sh = pytest.mark.skipif(not SH.exists() or shutil.which("bash") is None, reason="no está run_kfold.sh o bash")


def sh(env, cwd, **kw):
    e = dict(os.environ); e.update(env)
    return subprocess.run(["bash", str(SH)], capture_output=True, text=True, env=e, cwd=cwd, **kw)


def mk_fake_dataset(d):
    d.mkdir(parents=True, exist_ok=True)
    for f in ("X_train", "X_val", "X_test", "Y_train", "Y_val", "Y_test"):
        (d / f"{f}.npz").write_bytes(b"x")


@needs_sh
def test_run_kfold_syntax_and_bad_mode(tmp_path):
    assert subprocess.run(["bash", "-n", str(SH)]).returncode == 0
    r = sh({"HOME": str(tmp_path), "DRY": "1", "MODE": "zzz"}, tmp_path)
    assert r.returncode == 1 and "MODE debe ser" in r.stdout


@needs_sh
def test_run_kfold_dry_statuses(tmp_path):
    D8 = tmp_path / "data/Teeth_3ds/fixed_split/8192"
    mk_fake_dataset(D8 / "random_upper_only_kfold5seed42_f0_subseed42_aug2_ALIGNED")
    mk_fake_dataset(D8 / "random_upper_only_kfold5seed42_f2_subseed42_aug2_ALIGNED")
    mk_fake_dataset(D8 / "random_upper_only_kfold5seed42_f3_subseed42_aug2_ALIGNED")
    done = tmp_path / "outputs/pointnet_classic/kfold5/exp03_cap08_aug2_aligned_kfold5seed42_f2"
    done.mkdir(parents=True); (done / "test_metrics_filtered.json").write_text("{}")
    half = tmp_path / "outputs/pointnet_classic/kfold5/exp03_cap08_aug2_aligned_kfold5seed42_f3"
    half.mkdir(parents=True); (half / "log.txt").write_text("a medias")
    r = sh({"HOME": str(tmp_path), "DRY": "1", "MODELS": "pointnet", "FOLDS": "0 1 2 3"}, tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    st = dict(re.findall(r"^(\w+)\s+pointnet_cap08_kfold5seed42_f(\d)", r.stdout, re.M)[i][::-1] for i in range(4))
    assert st == {"0": "FALTA", "1": "SIN_DATASET", "2": "HECHO", "3": "INCOMPLETO_PREVIO"}, r.stdout
    assert "FALTARIA (~27 min)" in r.stdout
    assert (half / "log.txt").read_text() == "a medias"        # no toca lo existente
    assert not list(tmp_path.glob("outputs/pointnet_classic/kfold5/*f0*"))


@needs_sh
def test_run_kfold_build_dry_reports_without_building(tmp_path):
    mk_fake_dataset(tmp_path / "data/Teeth_3ds/merged_200000_safe_excl_wisdom_upper_only_kfold5seed42_f0")
    r = sh({"HOME": str(tmp_path), "DRY": "1", "MODE": "build", "FOLDS": "0 1", "BGS": "cap08 nat"}, tmp_path)
    assert r.returncode == 0
    assert "build_cap08_f0 (dry-run)" in r.stdout and "build_natural_f0 (dry-run)" in r.stdout
    assert "build_cap08_f1 OMITIDO (sin merged)" in r.stdout
    assert not (tmp_path / "data/Teeth_3ds/fixed_split").exists()


@needs_sh
def test_run_kfold_training_commands_identical_to_multisplit():
    ms = LAST / "run_multisplit_gpu1.sh"
    if not ms.exists():
        pytest.skip("no está run_multisplit_gpu1.sh")
    def block(p):
        t = p.read_text(encoding="utf-8")
        a, b = t.index("pointnet_cmd() {"), t.index("# modelo -> carpeta de salida")
        return re.sub(r"\s+", " ", t[a:b]).strip()
    assert block(SH) == block(ms), "los hiperparámetros del k-fold deben ser los mismos que los de las particiones múltiples"


@needs_sh
def test_run_kfold_uses_same_gpu_lock_as_multisplit(tmp_path):
    import fcntl
    if shutil.which("flock") is None:
        pytest.skip("sin flock")
    (tmp_path / "logs_multisplit").mkdir()
    with open(tmp_path / "logs_multisplit" / ".lock_gpu0", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)             # simula la cola multisplit ocupando la GPU 0
        r = sh({"HOME": str(tmp_path), "GPU": "0", "MODELS": "pointnet", "FOLDS": "0"}, tmp_path, timeout=60)
    assert r.returncode == 1 and "Ya hay una cola corriendo en la GPU 0" in r.stdout


# ------------------------------------------------------------------------------------------------ 07_aggregate_kfold.py
def make_inference_tree(tmp, models, k=5, n_per_fold=10, drop=None, dup_case=False, seed=0):
    """Árbol falso: index_test por fold + summary.json + per_sample_ref_capped.csv. modelo i rinde 0.02*i más que el anterior."""
    rng = np.random.default_rng(seed)
    infer, data = tmp / "infer", tmp / "fixed"
    names = [f"case{j:03d}" for j in range(k * n_per_fold)]
    truth = {}
    for mi, m in enumerate(models):
        pre = {"pointnet": "exp03", "transformer": "exp13", "pointnetpp": "exp04", "dgcnn": "exp05"}[m]
        for f in range(k):
            fold_names = names[f * n_per_fold:(f + 1) * n_per_fold]
            if dup_case and f == 1:
                fold_names = fold_names[:-1] + [names[0]]
            d = data / f"random_upper_only_kfold5seed42_f{f}_subseed42_aug2_ALIGNED"
            d.mkdir(parents=True, exist_ok=True)
            dt.write_index(d / "index_test.csv", [{"row_i": i, "sample_name": n, "patient_id": n} for i, n in enumerate(fold_names)],
                           ("row_i", "sample_name", "patient_id"))
            if drop and (m, f) in drop:
                continue
            run_dir = infer / f"{pre}_cap08_aug2_aligned_kfold5seed42_f{f}"
            run_dir.mkdir(parents=True, exist_ok=True)
            recs, vals = [], []
            for i, n in enumerate(fold_names):
                if i == n_per_fold - 1:           # la última fila queda "ignorada" (sin d21), como pasa en los datos reales
                    continue
                base = 0.80 + 0.02 * mi + float(rng.normal(0, 0.01))
                rec = {"f1_macro": base, "d21_f1": base + 0.01, "iou_macro": base - 0.05, "f1_macro_withbg": base - 0.10, "d21_f1_withbg": base - 0.08, "row": i}
                recs.append(rec); vals.append(rec); truth[(m, n)] = rec
            with (run_dir / "per_sample_ref_capped.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
            mean = lambda key: float(np.mean([v[key] for v in vals]))
            summ = {"runs": {"ref_capped": {"n_total": n_per_fold, "n_valid": len(vals), "ignored_rows": [n_per_fold - 1],
                                            **{key: mean(key) for key in ("f1_macro", "d21_f1", "iou_macro", "f1_macro_withbg", "d21_f1_withbg")},
                                            "standard_accumulated": {"oa_all": 0.9 + 0.01 * mi, "miou_all_classes": 0.7, "miou_teeth_withbg": 0.68, "iou_bg": 0.93}}}}
            (run_dir / "summary.json").write_text(json.dumps(summ))
    return infer, data, names, truth


def agg(infer, data, out, models, extra=()):
    return run([ROOT / "07_aggregate_kfold.py", "--infer_root", infer, "--data_root", data, "--out_dir", out, "--models", ",".join(models),
                "--n_boot", 400, *extra], ok=False)


def test_aggregate_numbers_pairs_and_files(tmp_path):
    models = ["pointnet", "dgcnn"]
    infer, data, names, truth = make_inference_tree(tmp_path, models)
    r = agg(infer, data, tmp_path / "res", models)
    assert r.returncode == 0, r.stdout + r.stderr
    rows = list(csv.DictReader(open(tmp_path / "res" / "kfold_por_fold.csv")))
    assert len(rows) == 10 and {int(x["n_valid"]) for x in rows} == {9}
    for x in rows:
        fold_names = names[int(x["fold"]) * 10:int(x["fold"]) * 10 + 9]
        assert abs(float(x["f1_macro"]) - np.mean([truth[(x["modelo"], n)]["f1_macro"] for n in fold_names])) < 1e-9
    res = {x["modelo"]: x for x in csv.DictReader(open(tmp_path / "res" / "kfold_resumen_modelos.csv"))}
    assert res["dgcnn"]["n_casos"] == "45" and float(res["dgcnn"]["f1_macro_media_casos"]) > float(res["pointnet"]["f1_macro_media_casos"])
    assert float(res["dgcnn"]["f1_macro_ic95_lo"]) < float(res["dgcnn"]["f1_macro_media_casos"]) < float(res["dgcnn"]["f1_macro_ic95_hi"])
    pr = {p["metrica"]: p for p in csv.DictReader(open(tmp_path / "res" / "kfold_pares.csv"))}
    assert pr["f1_macro"]["A"] == "pointnet" and pr["f1_macro"]["B"] == "dgcnn"
    assert pr["f1_macro"]["folds_B_gana"] == "5" and abs(float(pr["f1_macro"]["p_signo_exacto"]) - 0.0625) < 1e-12   # mínimo posible con k=5
    assert float(pr["f1_macro"]["dif_media_casos"]) < 0 and float(pr["f1_macro"]["dif_ic95_hi"]) < 0
    md = (tmp_path / "res" / "KFOLD_RESUMEN.md").read_text()
    assert "Cada caso es test exactamente una vez: sí" in md and "PointNet" in md and "DGCNN" in md
    assert len(list(csv.reader(open(tmp_path / "res" / "kfold_por_caso.csv")))) == 46      # 45 casos válidos + encabezado


def test_aggregate_flags_incomplete_duplicates_and_overwrite(tmp_path):
    models = ["pointnet", "dgcnn"]
    infer, data, names, _ = make_inference_tree(tmp_path, models, drop={("dgcnn", 3)})
    r = agg(infer, data, tmp_path / "res", models)
    assert r.returncode == 2 and "incompleto" in r.stdout and "dgcnn fold 3" in r.stdout
    r = agg(infer, data, tmp_path / "res", models)                       # carpeta ya con contenido
    assert r.returncode != 0 and "no se sobrescribe" in (r.stdout + r.stderr)
    t2 = tmp_path / "t2"; t2.mkdir()
    infer2, data2, _, _ = make_inference_tree(t2, models, dup_case=True)
    r = agg(infer2, data2, t2 / "res", models)
    assert r.returncode == 2 and "más de un fold" in r.stdout


def test_aggregate_checks_assignment_csv(tmp_path):
    models = ["pointnet"]
    infer, data, names, _ = make_inference_tree(tmp_path, models)
    a = tmp_path / "asg.csv"
    a.write_text("sample_name,test_fold\n" + "".join(f"{n},{j // 10}\n" for j, n in enumerate(names)))
    assert agg(infer, data, tmp_path / "ok", models, ["--assignment", a]).returncode == 0
    a.write_text("sample_name,test_fold\n" + "".join(f"{n},{(j // 10 + (1 if j == 0 else 0)) % 5}\n" for j, n in enumerate(names)))
    r = agg(infer, data, tmp_path / "bad", models, ["--assignment", a])
    assert r.returncode == 2 and "difiere de la asignación" in r.stdout
