import pathlib, subprocess, sys
import pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import synth

NP, N = 3000, 512


def _run(cmd):
    r = subprocess.run([sys.executable] + [str(c) for c in cmd], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]


@pytest.fixture(scope="session")
def merged(tmp_path_factory):
    base = tmp_path_factory.mktemp("s3")
    raw = base / "proc"; synth.write_processed(raw, n_samples=40, n_points=NP, seed=11)
    out = base / "merged"
    _run([ROOT / "02_build_merged.py", "--in_root", raw, "--out_dir", out, "--n_points", NP, "--jaws", "upper", "--seed", 42])
    return out


@pytest.fixture(scope="session")
def fixed_aug(tmp_path_factory, merged):
    """fixed_split de prueba: N=512, aug x2, con index (lo que consumen entrenamiento e inferencia)."""
    out = tmp_path_factory.mktemp("fx") / "fixed"
    _run([ROOT / "03_build_fixed_split.py", "--dataset_dir", merged, "--out_dir", out, "--N", N, "--seed", 42,
          "--use_augmentation", "--augment_times", 2, "--cap_bg", 0.8])
    return out
