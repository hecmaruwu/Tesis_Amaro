import csv, hashlib, importlib.util, json, subprocess, sys, pathlib
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LAST = ROOT.parent / "scripts_last_version"
ORIG = LAST / "augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py"
V3 = LAST / "augmentation_and_split_paperlike_v3.py"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import synth, dental_trace as dt, dental_audit as da
import sampling_core_v3safe as sc

NP, N = 3000, 512


def run(cmd, ok=True):
    r = subprocess.run([sys.executable] + [str(c) for c in cmd], capture_output=True, text=True)
    if ok:
        assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
    return r


def arrays(d):
    return {s: (np.load(d / f"X_{s}.npz")["X"], np.load(d / f"Y_{s}.npz")["Y"]) for s in ("train", "val", "test")}


def mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m


def build(merged, out, *extra, ok=True):
    return run([ROOT / "03_build_fixed_split.py", "--dataset_dir", merged, "--out_dir", out, "--N", N, "--seed", 42, *extra], ok=ok)


def test_core_is_byte_identical_to_original():
    assert hashlib.sha256(ORIG.read_bytes()).hexdigest() == hashlib.sha256((ROOT / "sampling_core_v3safe.py").read_bytes()).hexdigest()


@pytest.mark.parametrize("method", ["random", "fps", "fps_curvature", "boundary_labels"])
def test_identical_arrays_to_original_for_each_method(merged, tmp_path, method):
    old, new = tmp_path / "old", tmp_path / "new"
    common = ["--N", N, "--seed", 42, "--sampling_method", method, "--cap_bg", 0.8, "--use_augmentation", "--augment_times", 2]
    run([ORIG, "--dataset_dir", merged, "--out_dir", old, *common])
    run([ROOT / "03_build_fixed_split.py", "--dataset_dir", merged, "--out_dir", new, *common])
    a, b = arrays(old), arrays(new)
    for s in a:
        assert a[s][0].shape == b[s][0].shape, s
        assert np.array_equal(a[s][0], b[s][0]) and np.array_equal(a[s][1], b[s][1]), (method, s)
    # y el index es correcto
    for s in b:
        rows = dt.load_index_strict(new, s, b[s][0].shape[0])
        assert len(rows) == b[s][0].shape[0]
    tr = dt.read_index(dt.index_path(new, "train"))
    n0 = sum(1 for r in tr if r["aug_id"] == "0")
    assert len(tr) == 3 * n0 and [r["aug_id"] for r in tr][:n0] == ["0"] * n0
    assert all(r["sampling_method"] == method for r in tr)


OLD_FPS = LAST / "augmentation_and_split_paperlike_v3_sampleo_FPS.py"


@pytest.mark.parametrize("name,extra", [
    ("fps_cap08_aug", ["--cap_bg", 0.8, "--use_augmentation", "--augment_times", 2]),
    ("fps_cap08_noaug", ["--cap_bg", 0.8]),
    ("fps_natural_aug", ["--use_augmentation", "--augment_times", 2]),
    ("fps_natural_noaug", []),
])
def test_old_fps_builder_gives_same_arrays_as_new_stage3(merged, tmp_path, name, extra):
    """El constructor FPS que generó los datasets FPS de la tesis (..._sampleo_FPS.py, sin safe-resume) == etapa 3 nueva,
    con y sin aumentación, con control de fondo y natural."""
    if not OLD_FPS.exists():
        pytest.skip("no está el constructor FPS antiguo")
    old, new = tmp_path / "old", tmp_path / "new"
    common = ["--N", N, "--seed", 42, "--sampling_method", "fps", *extra]
    run([OLD_FPS, "--dataset_dir", merged, "--out_dir", old, *common])
    run([ROOT / "03_build_fixed_split.py", "--dataset_dir", merged, "--out_dir", new, *common])
    a, b = arrays(old), arrays(new)
    for s in a:
        assert a[s][0].shape == b[s][0].shape, (name, s)
        assert np.array_equal(a[s][0], b[s][0]) and np.array_equal(a[s][1], b[s][1]), (name, s)


def test_index_names_match_merged_and_blocks(merged, tmp_path):
    out = tmp_path / "o"
    build(merged, out, "--use_augmentation", "--augment_times", 2)
    m_tr = dt.read_index(dt.index_path(merged, "train"))
    tr = dt.read_index(dt.index_path(out, "train"))
    for r in tr:
        assert r["sample_name"] == m_tr[int(r["source_row"])]["sample_name"]
        assert int(r["row_i"]) == int(r["aug_id"]) * len(m_tr) + int(r["base_row"])
        assert r["augmented"] == ("0" if r["aug_id"] == "0" else "1")
    for s in ("val", "test"):
        m = dt.read_index(dt.index_path(merged, s)); o = dt.read_index(dt.index_path(out, s))
        assert [r["sample_name"] for r in m] == [r["sample_name"] for r in o]
    leak = dt.check_no_patient_leak({s: dt.read_index(dt.index_path(out, s)) for s in ("train", "val", "test")})
    assert set(leak.values()) == {0}
    meta = json.load(open(out / "artifacts/meta.json"))
    assert meta["index"]["train"]["rows"] == len(tr) and meta["alignment_audit"]["verdict"] == "OK"


def test_alignment_audit_catches_the_original_v3_bug_and_passes_the_new_one(merged, tmp_path):
    bad, good = tmp_path / "v3", tmp_path / "new"
    run([V3, "--dataset_dir", merged, "--out_dir", bad, "--N", N, "--seed", 42, "--use_augmentation", "--augment_times", 2])
    build(merged, good, "--use_augmentation", "--augment_times", 2)
    def verdict(d):
        X, Y = arrays(d)["train"]
        n0 = X.shape[0] // 3
        return da.audit_alignment(X, Y, [0] * n0 + [1] * n0 + [2] * n0, max_rows_per_group=40)
    v_bad, v_good = verdict(bad), verdict(good)
    assert v_good["verdict"] == "OK", v_good
    assert v_bad["verdict"] == "FAIL", v_bad                                # el defecto del v3 se detecta
    assert v_bad["groups"]["1"]["mean"] < v_bad["groups"]["0"]["mean"] - 0.2


def test_driver_fails_loudly_if_aug_labels_get_misaligned(merged, tmp_path, monkeypatch):
    drv = mod(ROOT / "03_build_fixed_split.py", "drv_a")
    orig = drv.one_augmented
    def broken(Xrow, Yrow, *a, **k):                   # simula el bug: etiquetas de otra muestra
        xs, ys = orig(Xrow, Yrow, *a, **k)
        return xs, np.roll(ys, 137)
    monkeypatch.setattr(drv, "one_augmented", broken)
    with pytest.raises(SystemExit) as e:
        drv.main(["--dataset_dir", str(merged), "--out_dir", str(tmp_path / "x"), "--N", str(N), "--use_augmentation",
                  "--augment_times", "1", "--verify_recompute", "0"])
    assert "desalineadas" in str(e.value)
    assert not (tmp_path / "x" / "X_train.npz").exists()


def test_coverage_before_augmentation_never_moves_aug_copies(tmp_path):
    # merged a mano: la clase 14 (tooth 27) existe solo en train y en 'test'/'val' falta
    rng = np.random.default_rng(5)
    Xs, Ys, names = [], [], []
    for i in range(30):
        P, L = synth.make_arch(rng, NP, drop_teeth=None if i < 20 else [27])
        P = P - P.mean(0); P = P / np.linalg.norm(P, axis=1).max()
        Xs.append(P.astype(np.float32)); Ys.append(L); names.append(f"pac{i:03d}")
    m = tmp_path / "m"; m.mkdir()
    ids = sorted(set(np.concatenate(Ys).tolist())); mp = {v: k for k, v in enumerate(ids)}
    Yr = [np.vectorize(mp.get)(y).astype(np.int32) for y in Ys]
    parts = {"train": range(0, 20), "val": range(20, 25), "test": range(25, 30)}
    for s, r in parts.items():
        np.savez_compressed(m / f"X_{s}.npz", X=np.stack([Xs[i] for i in r])); np.savez_compressed(m / f"Y_{s}.npz", Y=np.stack([Yr[i] for i in r]))
        dt.write_index(dt.index_path(m, s), [{"row_i": k, "sample_name": names[i], "patient_id": names[i], "jaw": "upper"} for k, i in enumerate(r)])
    out = tmp_path / "o"
    run([ROOT / "03_build_fixed_split.py", "--dataset_dir", m, "--out_dir", out, "--N", N, "--ensure_coverage", "--use_augmentation", "--augment_times", 2])
    meta = json.load(open(out / "artifacts/meta.json"))
    mv = meta["coverage_moves"]; assert mv["val"] >= 1 and mv["test"] >= 1
    tr = dt.read_index(dt.index_path(out, "train")); va = dt.read_index(dt.index_path(out, "val")); te = dt.read_index(dt.index_path(out, "test"))
    moved_names = {r["sample_name"] for r in va + te if r["source_split"] == "train"}
    assert len(moved_names) == mv["val"] + mv["test"]
    assert not ({r["sample_name"] for r in tr} & moved_names)           # ni el original ni sus copias siguen en train
    n0 = sum(1 for r in tr if r["aug_id"] == "0")
    assert len(tr) == 3 * n0 and n0 == 20 - len(moved_names)
    assert set(dt.check_no_patient_leak({"train": tr, "val": va, "test": te}).values()) == {0}
    A = arrays(out)
    for s in ("val", "test"):                                           # ahora sí están todas las clases
        assert set(np.unique(A[s][1]).tolist()) >= set(np.unique(A["train"][1]).tolist())
    # las filas movidas conservan nombre y fuente
    assert all(r["aug_id"] == "0" and r["augmented"] == "0" for r in va + te)


def test_tracked_coverage_picks_same_as_original_function():
    rng_a, rng_b = sc.np_rng(5), sc.np_rng(5)
    r = np.random.default_rng(1)
    def mk(n, drop):
        Y = r.integers(0, 6, size=(n, 50)).astype(np.int32)
        for c in drop: Y[Y == c] = 0
        return np.zeros((n, 50, 3), np.float32) + np.arange(n)[:, None, None], Y
    spl = {"train": mk(12, []), "val": mk(3, [4, 5]), "test": mk(3, [2])}
    A = {k: (v[0].copy(), v[1].copy()) for k, v in spl.items()}; B = {k: (v[0].copy(), v[1].copy()) for k, v in spl.items()}
    mo = sc.ensure_coverage_min_moves(A, rng_a)
    drv = mod(ROOT / "03_build_fixed_split.py", "drv_b")
    ids = list(range(12)); mt, moved = drv.ensure_coverage_tracked(B, rng_b, ids)
    assert mo == mt
    for s in A:
        assert np.array_equal(A[s][0], B[s][0]) and np.array_equal(A[s][1], B[s][1])
    assert sorted(ids + [i for _, i in moved]) == list(range(12))          # nada se pierde ni se duplica
    for t in ("val", "test"):                                               # las filas agregadas son exactamente las ids movidas, en orden
        ids_t = [i for tt, i in moved if tt == t]
        if ids_t:
            assert [int(v) for v in B[t][0][-len(ids_t):, 0, 0]] == ids_t


def test_mixed_samples_each_row_equals_pure_method_and_exact_quotas(merged, tmp_path):
    spec = "random:0.25,fps:0.25,fps_curvature:0.25,boundary_labels:0.25"
    mixed = tmp_path / "mx"
    build(merged, mixed, "--sampling_method", "mixed_samples", "--mix_spec", spec, "--use_augmentation", "--augment_times", 1)
    pure = {}
    for m in ("random", "fps", "fps_curvature", "boundary_labels"):
        pure[m] = tmp_path / m
        build(merged, pure[m], "--sampling_method", m, "--use_augmentation", "--augment_times", 1)
    A = arrays(mixed)
    P = {m: arrays(d) for m, d in pure.items()}
    for s in ("train", "val", "test"):
        rows = dt.read_index(dt.index_path(mixed, s))
        cnt = {m: sum(r["sampling_method"] == m for r in rows if r["aug_id"] == "0") for m in P}
        n0 = sum(1 for r in rows if r["aug_id"] == "0")
        assert max(cnt.values()) - min(cnt.values()) <= 1 and sum(cnt.values()) == n0, (s, cnt)
        for r in rows:
            j = int(r["row_i"])
            assert np.array_equal(A[s][0][j], P[r["sampling_method"]][s][0][j]), (s, j, r["sampling_method"])
            assert np.array_equal(A[s][1][j], P[r["sampling_method"]][s][1][j])


def test_mixed_points_properties_and_determinism(merged, tmp_path):
    o1, o2 = tmp_path / "a", tmp_path / "b"
    args = ["--sampling_method", "mixed_points", "--mix_spec", "fps:0.5,boundary_labels:0.3,random:0.2", "--use_augmentation", "--augment_times", 1]
    build(merged, o1, *args); build(merged, o2, *args)
    A, B = arrays(o1), arrays(o2)
    for s in A:
        assert np.array_equal(A[s][0], B[s][0]) and np.array_equal(A[s][1], B[s][1])      # determinista
        X = A[s][0]
        for k in range(min(5, X.shape[0])):
            assert np.unique(X[k], axis=0).shape[0] == N                                   # sin puntos repetidos
    mp = np.load(merged / "X_val.npz")["X"]; ml = np.load(merged / "Y_val.npz")["Y"]
    for k in range(3):                                                                      # cada punto existe en la nube original con su etiqueta
        full = mp[k]; key = {tuple(p): int(l) for p, l in zip(full.round(6), ml[k])}
        for p, l in zip(A["val"][0][k].round(6), A["val"][1][k]):
            assert key[tuple(p)] == int(l)
    assert all(r["sampling_method"] == "mixed_points" for r in dt.read_index(dt.index_path(o1, "train")))
    assert da.audit_alignment(A["train"][0], A["train"][1], [0] * (A["train"][0].shape[0] // 2) + [1] * (A["train"][0].shape[0] // 2))["verdict"] == "OK"


def test_eval_sampling_method_differs_from_train(merged, tmp_path):
    out = tmp_path / "e"
    build(merged, out, "--sampling_method", "fps", "--eval_sampling_method", "random")
    assert {r["sampling_method"] for r in dt.read_index(dt.index_path(out, "train"))} == {"fps"}
    assert {r["sampling_method"] for r in dt.read_index(dt.index_path(out, "val"))} == {"random"}
    ref = tmp_path / "r"; build(merged, ref, "--sampling_method", "random")
    assert np.array_equal(arrays(out)["test"][0], arrays(ref)["test"][0])


def test_resume_cache_config_guard_and_stale_detection(merged, tmp_path):
    out = tmp_path / "r"
    build(merged, out, "--use_safe_resume", "--use_augmentation", "--augment_times", 1, "--sampling_method", "fps")
    first = arrays(out)
    assert (out / "_resume_cache" / "config.json").exists()
    build(merged, out, "--use_safe_resume", "--use_augmentation", "--augment_times", 1, "--sampling_method", "fps")     # reanuda igual
    again = arrays(out)
    assert all(np.array_equal(first[s][0], again[s][0]) for s in first)
    r = build(merged, out, "--use_safe_resume", "--use_augmentation", "--augment_times", 1, "--sampling_method", "random", ok=False)
    assert r.returncode != 0 and "otra configuración" in (r.stdout + r.stderr)
    build(merged, out, "--use_safe_resume", "--use_augmentation", "--augment_times", 1, "--sampling_method", "random", "--overwrite_resume_cache")
    # cache corrupto pero con forma válida -> el recomputo lo detecta
    f = next((out / "_resume_cache" / "train" / "augmentation_aug001").glob("X_*.npy"))
    x = np.load(f); np.save(f, np.roll(x, 1, axis=0))
    r = build(merged, out, "--use_safe_resume", "--use_augmentation", "--augment_times", 1, "--sampling_method", "random",
              "--verify_recompute", 1000, ok=False)
    assert r.returncode != 0 and "NO coinciden" in (r.stdout + r.stderr)
    out2 = tmp_path / "c"
    build(merged, out2, "--use_safe_resume", "--cleanup_resume_cache")
    assert not (out2 / "_resume_cache").exists()


def test_missing_or_old_style_index(merged, tmp_path):
    import shutil
    old = tmp_path / "oldm"; shutil.copytree(merged, old)
    rows = dt.read_index(dt.index_path(old, "train"))
    for r in rows: r.pop("row_i")
    dt.write_index(dt.index_path(old, "train"), rows, ["idx"])               # como el merged antiguo
    r = build(old, tmp_path / "x1", ok=False)
    assert r.returncode != 0 and "TRAZABILIDAD" in (r.stdout + r.stderr) and "row_i" in (r.stdout + r.stderr)
    build(old, tmp_path / "x2", "--allow_no_index")
    assert dt.read_index(dt.index_path(tmp_path / "x2", "train"))[0]["sample_name"].startswith("train_")
    (old / "index_val.csv").unlink()
    r = build(old, tmp_path / "x3", ok=False)
    assert r.returncode != 0 and "falta" in (r.stdout + r.stderr)


def test_bad_mix_spec(merged, tmp_path):
    drv = mod(ROOT / "03_build_fixed_split.py", "drv_c")
    for bad in ("", "fps", "fps:0", "foo:1", "fps:0.5,fps:0.5"):
        with pytest.raises(ValueError):
            drv.parse_mix_spec(bad)
    assert drv.largest_remainder(10, [0.25] * 4) == [3, 3, 2, 2]
    assert sum(drv.largest_remainder(8192, [0.6, 0.3, 0.1])) == 8192


# ---------------------------------------------------------------- etapa 4 (index para fixed_split existentes)
def test_stage4_attach_and_audit_on_old_style_dataset(merged, tmp_path):
    import shutil
    bad = tmp_path / "v3bad"
    run([V3, "--dataset_dir", merged, "--out_dir", bad, "--N", N, "--seed", 42, "--use_augmentation", "--augment_times", 2])
    assert not (bad / "index_train.csv").exists()
    old_merged = tmp_path / "old_merged"; shutil.copytree(merged, old_merged)
    for s in ("train", "val", "test"):                                       # index antiguo: idx global, sin row_i
        rows = dt.read_index(dt.index_path(old_merged, s))
        for r in rows: r.pop("row_i")
        dt.write_index(dt.index_path(old_merged, s), rows, ["idx"])
    r = run([ROOT / "04_attach_index_to_existing_fixed_split.py", "--source_dir", old_merged, "--target_dir", bad, "--augment_times", 2])
    assert "DESALINEADO" in r.stdout
    tr = dt.load_index_strict(bad, "train", np.load(bad / "X_train.npz")["X"].shape[0])
    assert tr[0]["sample_name"] == dt.read_index(dt.index_path(merged, "train"))[0]["sample_name"]
    assert tr[len(tr) // 3]["aug_id"] == "1" and "trace_split" in tr[0]
    again = run([ROOT / "04_attach_index_to_existing_fixed_split.py", "--source_dir", old_merged, "--target_dir", bad, "--augment_times", 2], ok=False)
    assert again.returncode != 0 and "--overwrite" in again.stderr + again.stdout
    run([ROOT / "04_attach_index_to_existing_fixed_split.py", "--source_dir", old_merged, "--target_dir", bad, "--augment_times", 2, "--overwrite"])
    assert list(bad.glob("index_train.csv.bak_*"))
    wrong = run([ROOT / "04_attach_index_to_existing_fixed_split.py", "--source_dir", old_merged, "--target_dir", bad, "--augment_times", 1, "--overwrite"], ok=False)
    assert wrong.returncode != 0 and "No calza" in wrong.stderr + wrong.stdout
    good = tmp_path / "good"; build(merged, good, "--use_augmentation", "--augment_times", 2)
    r2 = run([ROOT / "04_attach_index_to_existing_fixed_split.py", "--target_dir", good, "--augment_times", 2, "--audit_only"])
    assert "ALINEADO" in r2.stdout and "DESALINEADO" not in r2.stdout
