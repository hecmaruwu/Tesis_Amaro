import json, pathlib, shlex, subprocess, sys
import numpy as np
import pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import dental_cli as cli, dental_models as mdl, dental_trace as dt
from fake_engine import FakeEngine

LAST = ROOT.parent / "scripts_last_version"
V3 = LAST / "augmentation_and_split_paperlike_v3.py"
C = 15


def factory(**kw):
    return lambda args, Cn: FakeEngine(Cn, **kw)


def test_defaults_are_the_thesis_values():
    g = {m: cli.build_parser(m).parse_args(["--data_dir", "d", "--out_dir", "o"]) for m in mdl.MODELS}
    for m, a in g.items():
        assert a.bg_weight == 0.03 and a.d21_internal == 8 and a.bg_index == 0 and a.epochs == 120
        assert a.neighbor_teeth == "d11:1,d22:9" and a.grad_clip == 1.0 and a.weight_decay == 1e-4
    assert (g["pointnet"].batch_size, g["pointnetpp"].batch_size, g["dgcnn"].batch_size, g["pointnettransformer"].batch_size) == (16, 8, 8, 4)
    assert g["pointnet"].lr == 3e-4 and g["pointnetpp"].lr == 3e-4 and g["dgcnn"].lr == 2e-4 and g["pointnettransformer"].lr == 2e-4
    assert {m: mdl.finalize_args(m, g[m]).use_amp for m in mdl.MODELS} == {"pointnet": True, "pointnetpp": False, "dgcnn": False, "pointnettransformer": True}
    assert g["dgcnn"].emb_dims == 768 and g["dgcnn"].knn_chunk_size == 1024
    t = mdl.finalize_args("pointnettransformer", g["pointnettransformer"])
    assert t.use_pos_mlp and t.norm_first and t.dropout == 0.05 and t.head_dropout == 0.05      # antes había que pasar --use_pos_mlp --norm_first
    t2 = mdl.finalize_args("pointnettransformer", cli.build_parser("pointnettransformer").parse_args(
        ["--data_dir", "d", "--out_dir", "o", "--no_pos_mlp", "--no_norm_first"]))
    assert not t2.use_pos_mlp and not t2.norm_first
    assert [mdl.OPTIMIZER[m] for m in mdl.MODELS] == ["adam", "adam", "adamw", "adamw"]


def test_old_tanda_commands_still_parse():
    """Las líneas de run_tanda_modelos_gpu1.sh (flags antiguos) siguen funcionando."""
    tr = ("--data_dir D --out_dir O --epochs 120 --batch_size 4 --lr 0.0002 --weight_decay 0.0001 --num_workers 4 --device cuda --seed 42 "
          "--use_amp --grad_clip 1.0 --bg_index 0 --bg_weight 0.03 --d21_internal 8 --neighbor_teeth d11:1,d22:9 --neighbor_eval_split both "
          "--neighbor_every 1 --d_model 256 --embed_hidden 128 --depth 4 --nhead 8 --dim_feedforward 512 --dropout 0.05 --head_hidden 256 "
          "--head_dropout 0.05 --use_pos_mlp --pos_hidden 128 --norm_first --activation gelu --token_subsample 2048 --prop_k 3 --prop_chunk 2048")
    pp = ("--data_dir D --out_dir O --epochs 120 --batch_size 8 --lr 0.0003 --weight_decay 0.0001 --dropout 0.5 --num_workers 4 --infer_num_workers 0 "
          "--device cuda --grad_clip 1.0 --d21_internal 8 --bg_index 0 --bg_weight 0.03 --neighbor_teeth d11:1,d22:9 --neighbor_eval_split both "
          "--neighbor_every 1 --seed 42 --sa1_npoint 1024 --sa1_radius 0.1 --sa1_nsample 32 --sa2_npoint 256 --sa2_radius 0.2 --sa2_nsample 32 "
          "--sa3_npoint 64 --sa3_radius 0.4 --sa3_nsample 32")
    dg = ("--data_dir D --out_dir O --epochs 120 --batch_size 8 --lr 0.0002 --weight_decay 0.0001 --dropout 0.5 --num_workers 6 --infer_num_workers 0 "
          "--device cuda --grad_clip 1.0 --k 20 --emb_dims 768 --knn_chunk_size 1024 --bg_class 0 --bg_weight 0.03 --d21_internal 8 "
          "--neighbor_teeth d11:1,d22:9 --neighbor_eval_split both --neighbor_every 1 --seed 42 --normalize")
    for m, cmd in (("pointnettransformer", tr), ("pointnetpp", pp), ("dgcnn", dg)):
        a = mdl.finalize_args(m, cli.build_parser(m).parse_args(shlex.split(cmd)))
        assert a.bg_index == 0 and a.bg_weight == 0.03
    a = mdl.finalize_args("dgcnn", cli.build_parser("dgcnn").parse_args(shlex.split(dg)))
    assert a.emb_dims == 768 and a.batch_size == 8
    a = cli.build_parser("pointnet").parse_args(shlex.split("--data_dir D --out_dir O --train_metrics_eval --do_infer --infer_examples 5"))
    assert a.do_infer and a.infer_examples == 5
    with pytest.raises(SystemExit):                                   # un typo sigue siendo error
        cli.build_parser("pointnet").parse_args(["--data_dir", "d", "--out_dir", "o", "--epohcs", "3"])


def test_dry_run_checks_data_without_torch(fixed_aug, tmp_path):
    out = tmp_path / "dry"
    r = cli.run("dgcnn", ["--data_dir", str(fixed_aug), "--out_dir", str(out), "--dry_run"])
    assert r["dry_run"] and (out / "run_meta_dryrun.json").exists()
    meta = json.load(open(out / "run_meta_dryrun.json"))
    assert meta["arch"]["emb_dims"] == 768 and meta["optimizer"] == "adamw" and meta["dataset"]["alignment"]["verdict"] == "OK"
    assert meta["dataset"]["meta"]["sampling_method"] == "random" and meta["num_classes"] == C


def test_full_run_with_fake_engine_all_models(fixed_aug, tmp_path):
    for m in mdl.MODELS:
        out = tmp_path / m
        r = cli.run(m, ["--data_dir", str(fixed_aug), "--out_dir", str(out), "--epochs", "3", "--do_infer", "--infer_examples", "2",
                        "--no_infer_png", "--bootstrap", "50", "--train_eval_n", "8", "--batch_size", "8"], engine_factory=factory())
        for f in ("run_meta.json", "history.json", "metrics_epoch.csv", "best.pt", "last.pt", "test_metrics_filtered.json",
                  "test_report.json", "test_per_sample.csv", "val_metrics_filtered.json", "run.log"):
            assert (out / f).exists(), (m, f)
        assert (out / "inference" / "inference_manifest.csv").exists()
        meta = json.load(open(out / "run_meta.json"))
        assert meta["best_epoch"] == r["best_epoch"] and "elapsed_sec" in meta and meta["arch"]
    # infer_only no toca métricas
    before = (tmp_path / "pointnet" / "test_metrics_filtered.json").read_text()
    cli.run("pointnet", ["--data_dir", str(fixed_aug), "--out_dir", str(tmp_path / "pointnet"), "--infer_only", "--infer_rows", "1,2",
                         "--no_infer_png"], engine_factory=factory())
    assert (tmp_path / "pointnet" / "test_metrics_filtered.json").read_text() == before
    man = open(tmp_path / "pointnet" / "inference" / "inference_manifest.csv").read().splitlines()
    assert len(man) == 3


def test_training_refuses_misaligned_v3_dataset_and_missing_index(merged, tmp_path):
    bad = tmp_path / "v3bad"
    subprocess.run([sys.executable, str(V3), "--dataset_dir", str(merged), "--out_dir", str(bad), "--N", "512", "--seed", "42",
                    "--use_augmentation", "--augment_times", "2"], check=True, capture_output=True)
    old_merged = tmp_path / "om"; import shutil; shutil.copytree(merged, old_merged)
    subprocess.run([sys.executable, str(ROOT / "04_attach_index_to_existing_fixed_split.py"), "--source_dir", str(old_merged),
                    "--target_dir", str(bad), "--augment_times", "2"], check=True, capture_output=True)
    with pytest.raises(SystemExit) as e:
        cli.run("pointnet", ["--data_dir", str(bad), "--out_dir", str(tmp_path / "o1"), "--epochs", "1"], engine_factory=factory())
    assert "NO calzan" in str(e.value)
    r = cli.run("pointnet", ["--data_dir", str(bad), "--out_dir", str(tmp_path / "o2"), "--dry_run", "--skip_alignment_check"])
    assert r["dry_run"]
    # sin index
    bare = tmp_path / "bare"; bare.mkdir()
    for f in bad.glob("[XY]_*.npz"): shutil.copy(f, bare)
    with pytest.raises(SystemExit) as e:
        cli.run("pointnet", ["--data_dir", str(bare), "--out_dir", str(tmp_path / "o3"), "--dry_run"])
    assert "TRAZABILIDAD" in str(e.value)


def test_index_csv_override_is_validated(fixed_aug, tmp_path):
    bad = tmp_path / "bad.csv"; bad.write_text("idx,sample_name\n0,A\n1,B\n")
    with pytest.raises(dt.TraceabilityError):
        cli.run("pointnet", ["--data_dir", str(fixed_aug), "--out_dir", str(tmp_path / "o"), "--dry_run", "--index_csv", str(bad)])


def test_scripts_exist_and_help_runs_without_torch():
    for m in mdl.MODELS:
        r = subprocess.run([sys.executable, str(ROOT / f"train_{m}.py"), "--help"], capture_output=True, text=True)
        assert r.returncode == 0 and "--data_dir" in r.stdout, (m, r.stderr[-400:])


def test_infer_checkpoint_on_other_dataset_uses_run_meta_and_index(fixed_aug, merged, tmp_path):
    import infer_checkpoint as ic
    run = tmp_path / "run"
    cli.run("dgcnn", ["--data_dir", str(fixed_aug), "--out_dir", str(run), "--epochs", "2", "--bootstrap", "20", "--train_eval_n", "0"],
            engine_factory=factory())
    # dataset "natural" distinto (sin cap): se construye con el driver de la etapa 3
    nat = tmp_path / "nat"
    subprocess.run([sys.executable, str(ROOT / "03_build_fixed_split.py"), "--dataset_dir", str(merged), "--out_dir", str(nat),
                    "--N", "512"], check=True, capture_output=True)
    out = ic.main(["--run_dir", str(run), "--data_dir", str(nat), "--split", "test", "--max_examples", "2", "--no_infer_png"],
                  engine_factory=factory())
    assert (out / "test_metrics_filtered.json").exists() and (out / "test_per_sample.csv").exists()
    meta = json.load(open(out / "infer_meta.json")); assert meta["model"] == "dgcnn" and meta["arch"]["emb_dims"] == 768
    ps = open(out / "test_per_sample.csv").read().splitlines()[1].split(",")
    assert ps[1].startswith("case")                                  # nombre real desde index_test.csv
    man = open(out / "inference" / "inference_manifest.csv").read().splitlines(); assert len(man) == 3
    with pytest.raises(SystemExit):
        ic.main(["--run_dir", str(tmp_path / "nope"), "--model", "dgcnn", "--data_dir", str(nat)], engine_factory=factory())


def test_amp_is_forced_off_only_for_pointnetpp(fixed_aug, tmp_path):
    assert mdl.AMP_UNSAFE == ("pointnetpp",)
    for m, expect in (("pointnetpp", False), ("dgcnn", True), ("pointnettransformer", True), ("pointnet", True)):
        out = tmp_path / m
        r = cli.run(m, ["--data_dir", str(fixed_aug), "--out_dir", str(out), "--dry_run", "--use_amp"])
        meta = r["run_meta"]
        assert meta["args"]["use_amp"] is expect, m
        assert (meta["amp_forced_off"] is not None) == (not expect), m
    # sin --use_amp no se menciona nada
    r = cli.run("pointnetpp", ["--data_dir", str(fixed_aug), "--out_dir", str(tmp_path / "pp2"), "--dry_run"])
    assert r["run_meta"]["amp_forced_off"] is None and r["run_meta"]["args"]["use_amp"] is False


def test_no_amp_flag_and_amp_defaults():
    for m in mdl.MODELS:
        a = mdl.finalize_args(m, cli.build_parser(m).parse_args(["--data_dir", "d", "--out_dir", "o", "--no_amp"]))
        assert a.use_amp is False, m
    assert mdl.finalize_args("dgcnn", cli.build_parser("dgcnn").parse_args(["--data_dir", "d", "--out_dir", "o", "--use_amp"])).use_amp is True


OUTPUTS = ROOT.parent / "outputs"
THESIS_RUNS = {   # corridas FPS 8192 con aug (seed 42) de la tesis: sus run_meta.json deben ser reproducibles con los defaults de los scripts definitivos
    "pointnet": "pointnet_classic/ablation_sampling/exp03_bs16_lr3e4_do05_bg003_amp_fps",
    "pointnetpp": "pointnetpp/ablation_sampling/exp01_fps8192_aug2_bs8_lr3e4_r010_020_040_ns32_gpu1",
    "dgcnn": "dgcnn/ablation_sampling/exp01_fps8192_aug2_bs8_lr2e4_k20_emb768_bg003",
    "pointnettransformer": "pointnettransformer/ablation_sampling/exp01_fps8192_aug2_bs4_lr2e4_dm256_dep4_h8_ff512_do005",
}


@pytest.mark.parametrize("model", list(THESIS_RUNS))
def test_defaults_reproduce_the_thesis_fps_runs(model):
    f = OUTPUTS / THESIS_RUNS[model] / "run_meta.json"
    if not f.exists():
        pytest.skip(f"no está {f}")
    meta = json.load(open(f))
    a = mdl.finalize_args(model, cli.build_parser(model).parse_args(["--data_dir", "d", "--out_dir", "o"]))
    rename = {"bg_class": "bg_index"}
    skip = {"data_dir", "out_dir", "start_time", "end_time", "elapsed_sec", "best_epoch", "best_val_d21_f1", "index_csv", "infer_examples",
            "do_infer", "infer_split", "infer_num_workers", "neighbor_eval_split", "neighbor_every", "neighbor_parsed", "num_classes",
            "script_name", "device", "train_metrics_eval", "normalize_unit_sphere", "n_params", "num_workers"}
    bad = {}
    for k, v in meta.items():
        k2 = rename.get(k, k)
        if k in skip or not hasattr(a, k2):
            continue
        dv = getattr(a, k2)
        same = abs(float(v) - float(dv)) < 1e-12 if isinstance(v, (int, float)) and not isinstance(v, bool) else v == dv
        if not same:
            bad[k] = (v, dv)
    assert not bad, bad
    assert meta["normalize_unit_sphere"] is True and not a.no_normalize
