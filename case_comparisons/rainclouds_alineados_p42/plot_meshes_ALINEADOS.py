import importlib.util, json, os, sys, glob, hashlib
from pathlib import Path
home = os.path.expanduser('~/Tesis_Amaro')
CC = f'{home}/case_comparisons'
SRC = f'{home}/scripts_last_version/plot_selected_qualitative_meshes_v5_clean_titles.py'
OUT = f'{CC}/qualitative_plotly_mesh_views_v5_ALINEADOS'
base = f'{CC}/QUALI_CASES_V17_ALIGNED'
casos = {'best': 'best_row092_VXRFUE19_upper', 'median': 'median_row047_EUCFQ9KW_upper', 'worst': 'worst_row071_3EU06ZN9_upper'}
if os.path.exists(OUT):
    print(f'YA EXISTE {OUT}: me detengo'); sys.exit(1)
cands = glob.glob(f'{CC}/*/run_meta_qualitative_plotly_v5_clean_titles.json') + glob.glob(f'{CC}/*/*/run_meta_qualitative_plotly_v5_clean_titles.json')
cands = sorted(set(c for c in cands if 'ALINEADOS' not in c), key=os.path.getmtime)
if not cands:
    print('No encontré ningún run_meta del script v5 antiguo: me detengo'); sys.exit(1)
print('run_meta antiguos encontrados (de más viejo a más nuevo):')
for c in cands:
    print('  ', c)
oldp = cands[-1]
old = json.load(open(oldp))
print('\nUSO el más nuevo:', oldp)
print('pacientes de ese run antiguo:', [Path(c['path']).stem for c in old.get('cases', [])])
print('ajustes antiguos:', {k: old.get(k) for k in ['intermediate', 'views', 'color_mode', 'zoom', 'zoom_by_view', 'width', 'height', 'sync_cameras', 'ascii_titles', 'hide_main_title', 'hide_subplot_titles']})
raw = {k: json.load(open(f'{base}/{v}/meta.json'))['raw_mesh_path'] for k, v in casos.items()}
print()
for k, p in raw.items():
    print(f'malla nueva {k}: {p} | existe: {os.path.exists(p)}')
    if not os.path.exists(p):
        sys.exit(1)
oldw = f'{CC}/metric_case_selection_v5_global_meshes/selected_global_meshes/worst/worst__row71__3EU06ZN9_upper.obj'
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()
if os.path.exists(oldw):
    print('\nmalla antigua del peor caso es idéntica a la malla cruda actual:', md5(oldw) == md5(raw['worst']))
spec = importlib.util.spec_from_file_location('pm5', SRC)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.BEST_PATH = Path(raw['best']); m.MEDIAN_PATH = Path(raw['median']); m.WORST_PATH = Path(raw['worst'])
argv = [sys.argv[0], '--out_dir', OUT, '--intermediate', old.get('intermediate', 'median'),
        '--views', *old['views'], '--zoom', str(old['zoom']), '--color_mode', old['color_mode'],
        '--width', str(old['width']), '--height', str(old['height']), '--write_html']
zb = old.get('zoom_by_view') or {}
if zb:
    argv += ['--zoom_by_view', ','.join(f'{k}={v}' for k, v in zb.items())]
for flag, key in [('--sync_cameras', 'sync_cameras'), ('--ascii_titles', 'ascii_titles'),
                  ('--hide_main_title', 'hide_main_title'), ('--hide_subplot_titles', 'hide_subplot_titles')]:
    if old.get(key):
        argv.append(flag)
print('\nargumentos que uso:', ' '.join(argv[1:]), '\n')
sys.argv = argv
m.main()
new = json.load(open(f'{OUT}/run_meta_qualitative_plotly_v5_clean_titles.json'))
print('\ncámaras idénticas a las del run antiguo:', new.get('cameras_used') == old.get('cameras_used'))
print('pacientes del run nuevo:', [c['stem'] for c in new.get('cases', [])])
