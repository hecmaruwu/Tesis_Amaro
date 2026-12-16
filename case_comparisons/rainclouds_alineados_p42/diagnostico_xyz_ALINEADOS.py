import os, glob, importlib.util
from pathlib import Path
import numpy as np
home = os.path.expanduser('~/Tesis_Amaro')
spec = importlib.util.spec_from_file_location('bcd', f'{home}/scripts_definitivos/cualitativo/build_case_dirs_v17_from_inference_manifests.py')
bcd = importlib.util.module_from_spec(spec); spec.loader.exec_module(bcd)
DA = f'{home}/data/Teeth_3ds/fixed_split/8192/random_upper_only_seed42_aug2_ALIGNED'
old = glob.glob(f'{home}/data/Teeth_3ds/fixed_split/8192/upper_only_surf_global_excl_wisdom_seed42_aug2')
XA = np.load(f'{DA}/X_test.npz')['X'].astype(np.float64)
YA = np.load(f'{DA}/Y_test.npz')['Y']
XO = np.load(f'{old[0]}/X_test.npz')['X'].astype(np.float64) if old else None
print('X_test corregido:', XA.shape, XA.dtype, '| X_test antiguo:', None if XO is None else XO.shape)
base = f'{home}/case_comparisons/QUALI_CASES_V17_ALIGNED'
casos = {'best': (92, 'VXRFUE19'), 'median': (47, 'EUCFQ9KW'), 'worst': (71, '3EU06ZN9')}
modelos = ['pointnet', 'pointnetpp', 'dgcnn', 'pointnettransformer']
for cn, (row, nm) in casos.items():
    d = f'{base}/{cn}_row{row:03d}_{nm}_upper'
    print(f'\n== {cn}: fila {row} paciente {nm}')
    pts = {}
    for mk in modelos:
        raw = np.load(f'{d}/{mk}/xyz_labels.npy', allow_pickle=True)
        a = np.asarray(bcd.load_npy(Path(f'{d}/{mk}/xyz_labels.npy')))
        print(f'  {mk:20s} crudo: dtype={raw.dtype} forma={raw.shape} | tras load_npy: dtype={a.dtype} forma={a.shape}')
        try:
            pts[mk] = np.asarray(a, dtype=np.float64).reshape(-1, 3)
        except Exception as e:
            print('     no se pudo convertir a (N,3):', repr(e)[:120])
    if not pts:
        continue
    p = pts['pointnet'] if 'pointnet' in pts else list(pts.values())[0]
    ig = [bool(a.shape == p.shape and np.array_equal(a, p)) for a in pts.values()]
    print(f'  los {len(pts)} modelos guardaron los mismos puntos entre sí: {all(ig)}')
    ref = XA[row]
    print(f'  corregido X_test[{row}] min por eje: {np.round(ref.min(0), 4)}  max: {np.round(ref.max(0), 4)}')
    print(f'  guardado (pointnet)    min por eje: {np.round(p.min(0), 4)}  max: {np.round(p.max(0), 4)}')
    if p.shape == ref.shape:
        dif = np.abs(p - ref)
        print(f'  vs corregido[{row}]: dif max={dif.max():.2e}  dif media={dif.mean():.2e}')
        mejor = int(np.argmin([np.abs(p - XA[i]).mean() for i in range(len(XA))]))
        print(f'  fila más parecida del corregido: {mejor} (esperada {row})')
        g = YA[row].astype(int).reshape(-1)
        if (g == 8).any():
            print(f'  centroide diente 21: guardado={np.round(p[g == 8].mean(0), 4)}  corregido={np.round(ref[g == 8].mean(0), 4)}')
        if XO is not None:
            difo = np.abs(p - XO[row])
            print(f'  vs antiguo[{row}]:   dif max={difo.max():.2e}  dif media={difo.mean():.2e}')
    else:
        print(f'  formas distintas: guardado {p.shape} vs corregido {ref.shape}')
