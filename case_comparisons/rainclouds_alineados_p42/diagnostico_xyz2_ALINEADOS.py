import os, importlib.util
from pathlib import Path
import numpy as np
home = os.path.expanduser('~/Tesis_Amaro')
spec = importlib.util.spec_from_file_location('bcd', f'{home}/scripts_definitivos/cualitativo/build_case_dirs_v17_from_inference_manifests.py')
bcd = importlib.util.module_from_spec(spec); spec.loader.exec_module(bcd)
DA = f'{home}/data/Teeth_3ds/fixed_split/8192/random_upper_only_seed42_aug2_ALIGNED'
XA = np.load(f'{DA}/X_test.npz')['X'].astype(np.float64)
base = f'{home}/case_comparisons/QUALI_CASES_V17_ALIGNED'
casos = {'best': (92, 'VXRFUE19'), 'median': (47, 'EUCFQ9KW'), 'worst': (71, '3EU06ZN9')}
def radio(a):
    c = a.mean(0)
    return c, np.linalg.norm(a - c, axis=1).max()
for cn, (row, nm) in casos.items():
    p = np.asarray(bcd.load_npy(Path(f'{base}/{cn}_row{row:03d}_{nm}_upper/pointnet/xyz_labels.npy')), dtype=np.float64).reshape(-1, 3)
    ref = XA[row]
    cp, rp = radio(p); cr, rr = radio(ref)
    print(f'\n== {cn}: fila {row} paciente {nm}')
    print(f'  centroide guardado={np.round(cp, 4)} radio máx={rp:.4f} | centroide corregido={np.round(cr, 4)} radio máx={rr:.4f}')
    h1 = (ref - cr) / rr
    d1 = np.abs(p - h1)
    print(f'  hipótesis "se renormalizó cada muestra" (centrar y dividir por radio máx): dif max={d1.max():.2e} media={d1.mean():.2e}')
    A = np.hstack([ref, np.ones((len(ref), 1))])
    coef, *_ = np.linalg.lstsq(A, p, rcond=None)
    res = np.abs(A @ coef - p)
    print(f'  ajuste lineal+traslación corregido->guardado: residuo max={res.max():.2e} media={res.mean():.2e}')
    M = coef[:3].T
    U, S, Vt = np.linalg.svd(M)
    R_ = U @ Vt
    ang = np.degrees(np.arccos(np.clip((np.trace(R_) - 1) / 2, -1, 1)))
    print(f'  escala por eje={np.round(S, 4)} | giro={ang:.2f} grados | traslación={np.round(coef[3], 4)}')
