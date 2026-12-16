import importlib.util, sys, os
home = os.path.expanduser('~/Tesis_Amaro')
ruta = f'{home}/scripts_definitivos/cualitativo/build_case_dirs_v17_from_inference_manifests.py'
spec = importlib.util.spec_from_file_location('bcd', ruta)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.DEFAULT_MODEL_INFERENCE_DIRS = {
    'pointnet': f'{home}/outputs/pointnet_classic/aug_aligned_check/exp03_cap08_aug2_aligned/inference',
    'pointnetpp': f'{home}/outputs/pointnetpp/aug_aligned_check/exp04_cap08_aug2_aligned/inference',
    'dgcnn': f'{home}/outputs/dgcnn/aug_aligned_check/exp05_cap08_aug2_aligned/inference',
    'pointnettransformer': f'{home}/outputs/pointnettransformer/aug_aligned_check/exp13_cap08_aug2_aligned/inference'}
m.SELECTED_CASES = {
    'best':   {'row_i': 92, 'sample_name': 'VXRFUE19', 'jaw': 'upper'},
    'median': {'row_i': 47, 'sample_name': 'EUCFQ9KW', 'jaw': 'upper'},
    'worst':  {'row_i': 71, 'sample_name': '3EU06ZN9', 'jaw': 'upper'}}
sys.argv = [sys.argv[0], '--out_root', f'{home}/case_comparisons/QUALI_CASES_V17_ALIGNED']
m.main()
