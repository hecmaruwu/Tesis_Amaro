import json, subprocess, sys, pathlib
import numpy as np
import pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
OLD = ROOT.parent / "scripts_last_version" / "build_merged_pointcloud_dataset.py"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import synth, dental_trace as dt


def run(cmd):
    r = subprocess.run([sys.executable] + cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    return r.stdout


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("proc")
    synth.write_processed(d, n_samples=40, n_points=3000, seed=1)
    return d


@pytest.mark.skipif(not OLD.exists(), reason="no está el builder original")
def test_arrays_identical_to_original_and_index_mapping(raw, tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    run([str(OLD), "--in_root", str(raw), "--out_dir", str(old), "--n_points", "3000", "--jaws", "upper", "--seed", "42"])
    run([str(ROOT / "02_build_merged.py"), "--in_root", str(raw), "--out_dir", str(new), "--n_points", "3000",
         "--jaws", "upper", "--seed", "42", "--expect_classes", "15"])
    for sp in ("train", "val", "test"):
        for k, f in (("X", "X"), ("Y", "Y")):
            a = np.load(old / f"{f}_{sp}.npz")[k]; b = np.load(new / f"{f}_{sp}.npz")[k]
            assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), (sp, k)
    assert json.load(open(old / "artifacts/label_map.json")) == json.load(open(new / "artifacts/label_map.json"))
    # index: mismo orden que el viejo, + row_i
    import csv
    for sp in ("train", "val", "test"):
        o = list(csv.DictReader(open(old / f"index_{sp}.csv"))); n = dt.load_index_strict(new, sp, len(o))
        assert [r["sample_name"] for r in o] == [r["sample_name"] for r in n]
        assert [r["idx"] for r in o] == [r["idx"] for r in n]
        assert [int(r["row_i"]) for r in n] == list(range(len(o)))
        assert "row_i" not in o[0]                     # el original NO lo traía: ese era el riesgo
    X = np.load(new / "X_test.npz")["X"]; assert X.shape[0] == len(n) and X.shape[1] == 3000


def test_index_names_really_point_to_the_right_arrays(raw, tmp_path):
    """Para cada fila del index, la nube guardada debe ser la del sample_name (se recomputa desde el disco)."""
    new = tmp_path / "new"
    run([str(ROOT / "02_build_merged.py"), "--in_root", str(raw), "--out_dir", str(new), "--n_points", "3000", "--jaws", "upper"])
    sys.path.insert(0, str(ROOT)); import importlib.util
    spec = importlib.util.spec_from_file_location("b02", ROOT / "02_build_merged.py"); b02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b02)
    for sp in ("train", "val", "test"):
        rows = dt.load_index_strict(new, sp, np.load(new / f"X_{sp}.npz")["X"].shape[0])
        X = np.load(new / f"X_{sp}.npz")["X"]; Y = np.load(new / f"Y_{sp}.npz")["Y"]
        for r in rows[:6]:
            P = b02.normalize(np.load(pathlib.Path(r["path"]) / "point_cloud.npy"))
            assert np.array_equal(P, X[int(r["row_i"])]), (sp, r["sample_name"])
            L = np.load(pathlib.Path(r["path"]) / "labels.npy")
            assert (np.unique(L).size == np.unique(Y[int(r["row_i"])]).size)


def test_label_mismatch_is_an_error_by_default(tmp_path):
    d = tmp_path / "p"; synth.write_processed(d, n_samples=10, n_points=1000, seed=2)
    bad = d / "1000" / "upper" / "case003" / "labels.npy"
    np.save(bad, np.load(bad)[:-5])
    r = subprocess.run([sys.executable, str(ROOT / "02_build_merged.py"), "--in_root", str(d), "--out_dir", str(tmp_path / "o"),
                        "--n_points", "1000", "--jaws", "upper"], capture_output=True, text=True)
    assert r.returncode != 0 and "no calza" in (r.stdout + r.stderr)
    run([str(ROOT / "02_build_merged.py"), "--in_root", str(d), "--out_dir", str(tmp_path / "o2"), "--n_points", "1000",
         "--jaws", "upper", "--on_label_mismatch", "skip"])
    n = sum(np.load(tmp_path / "o2" / f"X_{s}.npz")["X"].shape[0] for s in ("train", "val", "test"))
    assert n == 9
    run([str(ROOT / "02_build_merged.py"), "--in_root", str(d), "--out_dir", str(tmp_path / "o3"), "--n_points", "1000",
         "--jaws", "upper", "--on_label_mismatch", "pad"])
    n = sum(np.load(tmp_path / "o3" / f"X_{s}.npz")["X"].shape[0] for s in ("train", "val", "test"))
    assert n == 10


def test_split_by_patient_and_expect_classes(tmp_path):
    d = tmp_path / "p"
    synth.write_processed(d, n_samples=12, n_points=800, seed=3, jaw="upper", prefix="pac")
    synth.write_processed(d, n_samples=12, n_points=800, seed=4, jaw="lower", prefix="pac")
    out = tmp_path / "o"
    run([str(ROOT / "02_build_merged.py"), "--in_root", str(d), "--out_dir", str(out), "--n_points", "800",
         "--jaws", "upper,lower", "--split_by_patient"])
    rows = {sp: dt.read_index(dt.index_path(out, sp)) for sp in ("train", "val", "test")}
    sets = {sp: {r["patient_id"] for r in v} for sp, v in rows.items()}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    assert sum(len(v) for v in rows.values()) == 24
    r = subprocess.run([sys.executable, str(ROOT / "02_build_merged.py"), "--in_root", str(d), "--out_dir", str(tmp_path / "o2"),
                        "--n_points", "800", "--jaws", "upper", "--expect_classes", "9"], capture_output=True, text=True)
    assert r.returncode != 0 and "esperaban" in (r.stdout + r.stderr)
