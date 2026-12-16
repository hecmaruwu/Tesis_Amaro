import importlib.util, os, csv, sys
from pathlib import Path
import numpy as np
home = os.path.expanduser('~/Tesis_Amaro')
R = f'{home}/case_comparisons/rainclouds_alineados_p42'
def cargar(p):
    s = importlib.util.spec_from_file_location('mod', p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
sel = cargar(f'{R}/select_cases_metric_distribution_ALINEADOS.py')
bcd = cargar(f'{home}/scripts_definitivos/cualitativo/build_case_dirs_v17_from_inference_manifests.py')
D = f'{home}/data/Teeth_3ds/fixed_split/8192/random_upper_only_seed42_aug2_ALIGNED'
Xt = np.load(f'{D}/X_test.npz')['X']; Yt = np.load(f'{D}/Y_test.npz')['Y']
idx = list(csv.DictReader(open(f'{D}/index_test.csv')))
ref = {}
for r in csv.DictReader(open(f'{R}/metric_case_selection_ALINEADOS_d21_f1/per_case_metrics_all_models.csv')):
    ref[(int(r['row_i']), r['model'])] = r
nombre = {'pointnet': 'PointNet', 'pointnetpp': 'PointNetPP', 'dgcnn': 'DGCNN', 'pointnettransformer': 'PointNetTransformer'}
base = f'{home}/case_comparisons/QUALI_CASES_V17_ALIGNED'
casos = {'best': (92, 'VXRFUE19'), 'median': (47, 'EUCFQ9KW'), 'worst': (71, '3EU06ZN9')}
def esfera(a):
    a = np.asarray(a, dtype=np.float64)
    x = a - a.mean(axis=0, keepdims=True)
    return x / max(float(np.linalg.norm(x, axis=1).max()), 1e-9)
ok = True
for cn, (row, nm) in casos.items():
    d = f'{base}/{cn}_row{row:03d}_{nm}_upper'
    print(f"\n== {cn}: row_i={row} paciente={idx[row]['sample_name']} (esperado {nm}) | carpeta existe: {os.path.isdir(d)}")
    if idx[row]['sample_name'] != nm: ok = False; print('   !! el nombre no coincide')
    for mk, mn in nombre.items():
        xyz = np.asarray(bcd.load_npy(Path(f'{d}/{mk}/xyz_labels.npy')), dtype=np.float64)
        gt = np.asarray(bcd.load_npy(Path(f'{d}/{mk}/gt_labels.npy'))).astype(np.int64).reshape(-1)
        pr = np.asarray(bcd.load_npy(Path(f'{d}/{mk}/pred_labels.npy'))).astype(np.int64).reshape(-1)
        ref_n = esfera(Xt[row]); xyz = xyz.reshape(-1, 3)
        mismo_xyz = xyz.shape == ref_n.shape and bool(np.allclose(xyz, ref_n, atol=1e-5))
        dxyz = float(np.abs(xyz - ref_n).max()) if xyz.shape == ref_n.shape else float('nan')
        mismo_gt = bool(np.array_equal(gt, Yt[row].astype(np.int64).reshape(-1)))
        met = sel.compute_case_metrics(gt, pr)
        r = ref[(row, mn)]
        dif = abs(float(met['d21_f1']) - float(r['d21_f1']))
        print(f"   {mn:20s} puntos=X_test[{row}] normalizado: {mismo_xyz} (dif max {dxyz:.1e}) | etiquetas=Y_test[{row}]: {mismo_gt} | d21_f1={met['d21_f1']:.3f} (tabla {float(r['d21_f1']):.3f}, dif {dif:.1e})")
        if not (mismo_xyz and mismo_gt and dif < 1e-6): ok = False
print('\nRESULTADO:', 'TODO COHERENTE' if ok else 'HAY DIFERENCIAS: revisar antes de continuar')
sys.exit(0 if ok else 1)
