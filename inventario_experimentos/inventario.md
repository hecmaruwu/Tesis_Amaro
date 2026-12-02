# Inventario de experimentos (2026-11-28 01:34)

- outputs: `/home/htaucare/Tesis_Amaro/outputs` (181 corridas con run_meta.json)
- fixed_split: `/home/htaucare/Tesis_Amaro/data/Teeth_3ds/fixed_split` (78 datasets completos)

## 1. Datasets (alineación medida)

| N | dataset | train | val | aug | alineación (coherencia por bloque) | index | meta.json | construido | corridas | modelos |
|---|---|---|---|---|---|---|---|---|---|---|
| 12000 | fps_upper_only_seed42_aug2_safe_resume | 2280 | 95 | 2 | ALINEADO (0.943/0.924/0.919) | False | NO existe | 2026-05-12 05:08 | 0 |  |
| 12000 | fps_upper_only_splitseed1_subseed42_aug2 | 2280 | 95 | 2 | ALINEADO (0.942/0.914/0.921) | False | sampling_method=fps; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 21:59 | 0 |  |
| 12000 | fps_upper_only_splitseed21_subseed42_aug2 | 2280 | 95 | 2 | ALINEADO (0.938/0.913/0.915) | False | sampling_method=fps; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-27 15:45 | 0 |  |
| 12000 | fps_upper_only_splitseed42_subseed42_aug2 | 2280 | 95 | 2 | ALINEADO (0.943/0.924/0.919) | False | sampling_method=fps; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-28 00:23 | 0 |  |
| 12000 | fps_upper_only_splitseed7_subseed42_aug2 | 2280 | 95 | 2 | ALINEADO (0.950/0.913/0.909) | False | sampling_method=fps; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-27 06:50 | 0 |  |
| 12000 | random_upper_only_seed42_aug2_ALIGNED | 2280 | 95 | 2 | ALINEADO (0.987/0.983/0.981) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 12:10 | 2 | pointnet_classic,pointnettransformer |
| 12000 | random_upper_only_seed42_aug2_ALIGNED_NATURAL | 2280 | 95 | 2 | ALINEADO (0.986/0.982/0.980) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=True; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 12:13 | 2 | pointnet_classic,pointnettransformer |
| 12000 | random_upper_only_seed42_noaug_safe_resume | 760 | 95 | 0 | sin aug (n/a) | False | NO existe | 2026-05-11 21:17 | 0 |  |
| 12000 | random_upper_only_splitseed100_subseed42_aug2_ALIGNED | 2280 | 95 | 2 | ALINEADO (0.988/0.982/0.983) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:07 | 0 |  |
| 12000 | random_upper_only_splitseed100_subseed42_aug2_ALIGNED_NATURAL | 2280 | 95 | 2 | ALINEADO (0.987/0.980/0.982) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=True; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:17 | 0 |  |
| 12000 | random_upper_only_splitseed100_subseed42_noaug | 760 | 95 | 0 | sin aug (n/a) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=False; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:11 | 0 |  |
| 12000 | random_upper_only_splitseed100_subseed42_noaug_NATURAL | 760 | 95 | 0 | sin aug (n/a) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=False; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:21 | 0 |  |
| 12000 | random_upper_only_splitseed1_subseed42_aug2_ALIGNED | 2280 | 95 | 2 | ALINEADO (0.987/0.980/0.982) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:03 | 0 |  |
| 12000 | random_upper_only_splitseed1_subseed42_aug2_ALIGNED_NATURAL | 2280 | 95 | 2 | ALINEADO (0.986/0.979/0.981) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=True; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:12 | 0 |  |
| 12000 | random_upper_only_splitseed1_subseed42_noaug | 760 | 95 | 0 | sin aug (n/a) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=False; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:08 | 0 |  |
| 12000 | random_upper_only_splitseed1_subseed42_noaug_NATURAL | 760 | 95 | 0 | sin aug (n/a) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=False; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:18 | 0 |  |
| 12000 | random_upper_only_splitseed21_subseed42_aug2_ALIGNED | 2280 | 95 | 2 | ALINEADO (0.986/0.981/0.981) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:06 | 0 |  |
| 12000 | random_upper_only_splitseed21_subseed42_aug2_ALIGNED_NATURAL | 2280 | 95 | 2 | ALINEADO (0.985/0.979/0.980) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=True; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:16 | 0 |  |
| 12000 | random_upper_only_splitseed21_subseed42_noaug | 760 | 95 | 0 | sin aug (n/a) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=False; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:09 | 0 |  |
| 12000 | random_upper_only_splitseed21_subseed42_noaug_NATURAL | 760 | 95 | 0 | sin aug (n/a) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=False; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:19 | 0 |  |
| 12000 | random_upper_only_splitseed42_subseed42_noaug | 760 | 95 | 0 | sin aug (n/a) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=False; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:10 | 0 |  |
| 12000 | random_upper_only_splitseed42_subseed42_noaug_NATURAL | 760 | 95 | 0 | sin aug (n/a) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=False; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:20 | 0 |  |
| 12000 | random_upper_only_splitseed7_subseed42_aug2_ALIGNED | 2280 | 95 | 2 | ALINEADO (0.989/0.981/0.980) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:05 | 0 |  |
| 12000 | random_upper_only_splitseed7_subseed42_aug2_ALIGNED_NATURAL | 2280 | 95 | 2 | ALINEADO (0.989/0.980/0.978) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=True; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:14 | 0 |  |
| 12000 | random_upper_only_splitseed7_subseed42_noaug | 760 | 95 | 0 | sin aug (n/a) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=False; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:09 | 0 |  |
| 12000 | random_upper_only_splitseed7_subseed42_noaug_NATURAL | 760 | 95 | 0 | sin aug (n/a) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=False; seed=42; N=12000; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 13:19 | 0 |  |
| 12000 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 2280 | 95 | 2 | DESALINEADO (0.987/0.772/0.747) | False | NO existe | 2026-05-04 17:33 | 5 | dgcnn,pointnet_classic,pointnetpp,pointnettransformer |
| 8192 | debug8 | 8 | 90 |  | n/a (no se pudo inferir augment_times) | False | NO existe | 2025-10-15 21:18 | 0 |  |
| 8192 | fps_aug_fixed | 2160 | 90 | 2 | DESALINEADO (0.877/0.622/0.621) | False | augment_times=2; use_augmentation=True; N=8192 | 2025-10-15 20:23 | 0 |  |
| 8192 | fps_aug_fixed_v2 | 2160 | 90 | 2 | DESALINEADO (0.877/0.620/0.621) | False | augment_times=2; use_augmentation=True; N=8192 | 2025-10-15 20:30 | 0 |  |
| 8192 | fps_aug_fixed_v4 | 2163 | 89 |  | n/a (no se pudo inferir augment_times) | False | cap_bg=0.4; augment_times=2; use_augmentation=True; N=8192 | 2025-10-16 14:28 | 0 |  |
| 8192 | fps_aug_fixed_v5 | 4326 | 96 |  | n/a (no se pudo inferir augment_times) | False | NO existe | 2025-10-19 16:30 | 0 |  |
| 8192 | fps_aug_fixed_v6 | 2148 | 95 |  | n/a (no se pudo inferir augment_times) | False | cap_bg=0.4; augment_times=2; use_augmentation=True; seed=42; N=8192 | 2025-10-19 19:20 | 0 |  |
| 8192 | fps_aug_fixed_v7 | 6444 | 95 |  | n/a (no se pudo inferir augment_times) | False | cap_bg=0.4; augment_times=2; use_augmentation=True; N=8192 | 2025-10-21 01:50 | 0 |  |
| 8192 | fps_aug_paperlike_v1 | 1440 | 90 | 1 | ALINEADO (0.494/0.459) | False | NO existe | 2025-10-22 00:35 | 0 |  |
| 8192 | fps_aug_paperlike_v2 | 1428 | 95 |  | n/a (no se pudo inferir augment_times) | False | cap_bg=0.1; augment_times=1; use_augmentation=True; seed=42; N=8192 | 2025-10-23 21:29 | 0 |  |
| 8192 | fps_aug_paperlike_v3 | 6080 | 190 | 3 | ALINEADO (1.000/0.902/1.000/0.969) | False | cap_bg=0.7; augment_times=3; use_augmentation=True; seed=42; N=8192 | 2025-12-06 20:34 | 0 |  |
| 8192 | fps_multiseed_splitseed100_subseed42_aug2_v1 | 2280 | 95 | 2 | ALINEADO (0.931/0.905/0.909) | False | sampling_method=fps; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-07-30 03:54 | 2 | dgcnn,pointnetpp |
| 8192 | fps_multiseed_splitseed1_subseed42_aug2_v1 | 2280 | 95 | 2 | ALINEADO (0.929/0.900/0.909) | False | sampling_method=fps; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-07-29 05:42 | 2 | dgcnn,pointnetpp |
| 8192 | fps_multiseed_splitseed21_subseed42_aug2_v1 | 2280 | 95 | 2 | ALINEADO (0.923/0.899/0.901) | False | sampling_method=fps; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-07-29 16:37 | 2 | dgcnn,pointnetpp |
| 8192 | fps_multiseed_splitseed42_subseed42_aug2_v1 | 2280 | 95 | 2 | ALINEADO (0.929/0.911/0.906) | False | sampling_method=fps; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-07-29 22:25 | 2 | dgcnn,pointnetpp |
| 8192 | fps_multiseed_splitseed7_subseed42_aug2_v1 | 2280 | 95 | 2 | ALINEADO (0.937/0.900/0.895) | False | sampling_method=fps; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-07-29 11:08 | 2 | dgcnn,pointnetpp |
| 8192 | fps_upper_only_seed42_aug2 | 2280 | 95 | 2 | ALINEADO (0.929/0.911/0.906) | False | NO existe | 2026-05-06 21:17 | 4 | dgcnn,pointnet_classic,pointnetpp,pointnettransformer |
| 8192 | fps_upper_only_seed42_noaug_safe_resume | 760 | 95 | 0 | sin aug (n/a) | False | NO existe | 2026-05-16 16:02 | 0 |  |
| 8192 | merged_upper_arcadas_v1 | 1478 | 71 |  | n/a (no se pudo inferir augment_times) | False | NO existe | 2025-10-26 13:10 | 0 |  |
| 8192 | random_AUDIT_estabilidad_etiquetas_trazabilidad_splitseed100_subseed42_aug2_v1 | 2280 | 95 | 2 | ALINEADO (0.985/0.980/0.981) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-08-17 12:09 | 0 |  |
| 8192 | random_upper_only_seed42_NATURAL_noaug | 760 | 95 | 0 | sin aug (n/a) | False | NO existe | 2026-11-25 20:53 | 6 | dgcnn,pointnet_classic,pointnetpp,pointnettransformer |
| 8192 | random_upper_only_seed42_aug2 | 2280 | 95 | 2 | ALINEADO (0.984/0.981/0.979) | False | NO existe | 2026-05-06 15:57 | 0 |  |
| 8192 | random_upper_only_seed42_aug2_ALIGNED | 2280 | 95 | 2 | ALINEADO (0.984/0.981/0.979) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-11-25 23:06 | 4 | dgcnn,pointnet_classic,pointnetpp,pointnettransformer |
| 8192 | random_upper_only_seed42_aug2_ALIGNED_NATURAL | 2280 | 95 | 2 | ALINEADO (0.983/0.980/0.978) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 12:07 | 4 | dgcnn,pointnet_classic,pointnetpp,pointnettransformer |
| 8192 | random_upper_only_seed42_noaug | 760 | 95 | 0 | sin aug (n/a) | False | NO existe | 2026-05-07 12:35 | 4 | dgcnn,pointnet_classic,pointnetpp,pointnettransformer |
| 8192 | random_upper_only_splitseed100_subseed42_aug2_ALIGNED | 2280 | 95 | 2 | ALINEADO (0.985/0.980/0.981) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 12:40 | 0 |  |
| 8192 | random_upper_only_splitseed100_subseed42_aug2_ALIGNED_NATURAL | 2280 | 95 | 2 | ALINEADO (0.984/0.978/0.980) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 12:42 | 0 |  |
| 8192 | random_upper_only_splitseed1_subseed42_aug2_ALIGNED | 2280 | 95 | 2 | ALINEADO (0.984/0.979/0.980) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 12:32 | 0 |  |
| 8192 | random_upper_only_splitseed1_subseed42_aug2_ALIGNED_NATURAL | 2280 | 95 | 2 | ALINEADO (0.984/0.977/0.979) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 12:33 | 0 |  |
| 8192 | random_upper_only_splitseed21_subseed42_aug2_ALIGNED | 2280 | 95 | 2 | ALINEADO (0.983/0.978/0.979) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 12:37 | 0 |  |
| 8192 | random_upper_only_splitseed21_subseed42_aug2_ALIGNED_NATURAL | 2280 | 95 | 2 | ALINEADO (0.981/0.976/0.977) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 12:39 | 0 |  |
| 8192 | random_upper_only_splitseed7_subseed42_aug2_ALIGNED | 2280 | 95 | 2 | ALINEADO (0.987/0.979/0.978) | False | sampling_method=random; cap_bg_frac_resolved=0.8; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 12:35 | 0 |  |
| 8192 | random_upper_only_splitseed7_subseed42_aug2_ALIGNED_NATURAL | 2280 | 95 | 2 | ALINEADO (0.986/0.978/0.976) | False | sampling_method=random; cap_bg_frac_resolved=None; augment_times=2; use_augmentation=True; seed=42; N=8192; coverage_moves={'val': 0, 'test': 0} | 2026-11-26 12:36 | 0 |  |
| 8192 | stratified | 720 | 90 | 0 | sin aug (n/a) | False | NO existe | 2025-10-13 22:00 | 0 |  |
| 8192 | stratified_8192_ep400_bs4_d03_v2 | 3040 | 190 | 1 | ALINEADO (0.999/0.974) | False | cap_bg=None; augment_times=1; use_augmentation=True; seed=42; N=8192 | 2025-11-09 02:32 | 0 |  |
| 8192 | stratified_fps_aug | 2160 | 90 | 2 | DESALINEADO (0.877/0.621/0.622) | False | augment_times=2; use_augmentation=True; N=8192 | 2025-10-15 19:48 | 0 |  |
| 8192 | stratified_sin_molares |  |  |  |  |  |  |  |  |  |
| 8192 | stratified_v2 | 3040 | 190 | 1 | ALINEADO (0.999/0.974) | False | cap_bg=None; augment_times=1; use_augmentation=True; seed=42; N=8192 | 2025-11-09 01:32 | 0 |  |
| 8192 | stratified_v4 | 3040 | 190 | 1 | ALINEADO (1.000/0.998) | False | NO existe | 2025-11-14 13:31 | 0 |  |
| 8192 | surf_paired_seed42_aug2 | 2238 | 93 |  | n/a (no se pudo inferir augment_times) | False | cap_bg=0.7; augment_times=2; use_augmentation=True; seed=42; N=8192 | 2025-12-13 01:10 | 0 |  |
| 8192 | upper_only_seed1 | 2280 | 95 | 2 | DESALINEADO (0.985/0.772/0.748) | False | augment_times=2; use_augmentation=True; seed=1; N=8192 | 2026-04-23 21:17 | 4 | dgcnn,pointnet_classic,pointnetpp |
| 8192 | upper_only_seed100 | 2280 | 95 | 2 | DESALINEADO (0.984/0.773/0.748) | False | augment_times=2; use_augmentation=True; seed=100; N=8192 | 2026-04-23 21:20 | 2 | dgcnn,pointnet_classic |
| 8192 | upper_only_seed21 | 2280 | 95 | 2 | DESALINEADO (0.985/0.772/0.748) | False | augment_times=2; use_augmentation=True; seed=21; N=8192 | 2026-04-23 21:19 | 3 | dgcnn,pointnet_classic,pointnetpp |
| 8192 | upper_only_seed42 | 2280 | 95 | 2 | DESALINEADO (0.984/0.772/0.748) | False | augment_times=2; use_augmentation=True; seed=42; N=8192 | 2026-04-23 21:19 | 3 | dgcnn,pointnet_classic,pointnetpp |
| 8192 | upper_only_seed7 | 2280 | 95 | 2 | DESALINEADO (0.984/0.772/0.748) | False | augment_times=2; use_augmentation=True; seed=7; N=8192 | 2026-04-23 21:18 | 3 | dgcnn,pointnet_classic,pointnetpp |
| 8192 | upper_only_splitseed100_subseed42 | 2280 | 95 | 2 | DESALINEADO (0.985/0.756/0.763) | False | augment_times=2; use_augmentation=True; seed=42; N=8192 | 2026-04-24 20:24 | 4 | dgcnn,pointnet_classic,pointnetpp,pointnettransformer |
| 8192 | upper_only_splitseed1_subseed42 | 2280 | 95 | 2 | DESALINEADO (0.985/0.748/0.755) | False | augment_times=2; use_augmentation=True; seed=42; N=8192 | 2026-04-24 20:20 | 4 | dgcnn,pointnet_classic,pointnetpp,pointnettransformer |
| 8192 | upper_only_splitseed21_subseed42 | 2280 | 95 | 2 | DESALINEADO (0.982/0.739/0.739) | False | augment_times=2; use_augmentation=True; seed=42; N=8192 | 2026-04-24 20:22 | 4 | dgcnn,pointnet_classic,pointnetpp,pointnettransformer |
| 8192 | upper_only_splitseed42_subseed42 | 2280 | 95 | 2 | DESALINEADO (0.984/0.772/0.748) | False | augment_times=2; use_augmentation=True; seed=42; N=8192 | 2026-04-24 20:23 | 4 | dgcnn,pointnet_classic,pointnetpp,pointnettransformer |
| 8192 | upper_only_splitseed7_subseed42 | 2280 | 95 | 2 | DESALINEADO (0.987/0.747/0.764) | False | augment_times=2; use_augmentation=True; seed=42; N=8192 | 2026-04-24 20:21 | 4 | dgcnn,pointnet_classic,pointnetpp,pointnettransformer |
| 8192 | upper_only_surf_global_excl_wisdom_seed42 | 760 | 95 | 0 | sin aug (n/a) | False | augment_times=1; use_augmentation=False; seed=42; N=8192 | 2026-01-16 20:18 | 0 |  |
| 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 2280 | 95 | 2 | DESALINEADO (0.984/0.771/0.747) | True | cap_bg=0.8; augment_times=2; use_augmentation=True; seed=42; N=8192 | 2026-01-16 18:48 | 87 | dgcnn,pointnet,pointnet_classic,pointnet_transformer,pointnetpp,pointnetpp_classic,pointnettransformer |

## 2. Datasets idénticos byte a byte (mismo contenido de X e Y)

- `12000/fps_upper_only_seed42_aug2_safe_resume` == 12000/fps_upper_only_splitseed42_subseed42_aug2
- `12000/fps_upper_only_splitseed42_subseed42_aug2` == 12000/fps_upper_only_seed42_aug2_safe_resume
- `12000/random_upper_only_seed42_noaug_safe_resume` == 12000/random_upper_only_splitseed42_subseed42_noaug
- `12000/random_upper_only_splitseed42_subseed42_noaug` == 12000/random_upper_only_seed42_noaug_safe_resume
- `8192/fps_multiseed_splitseed42_subseed42_aug2_v1` == 8192/fps_upper_only_seed42_aug2
- `8192/fps_upper_only_seed42_aug2` == 8192/fps_multiseed_splitseed42_subseed42_aug2_v1
- `8192/random_AUDIT_estabilidad_etiquetas_trazabilidad_splitseed100_subseed42_aug2_v1` == 8192/random_upper_only_splitseed100_subseed42_aug2_ALIGNED
- `8192/random_upper_only_seed42_aug2` == 8192/random_upper_only_seed42_aug2_ALIGNED
- `8192/random_upper_only_seed42_aug2_ALIGNED` == 8192/random_upper_only_seed42_aug2
- `8192/random_upper_only_seed42_noaug` == 8192/upper_only_surf_global_excl_wisdom_seed42
- `8192/random_upper_only_splitseed100_subseed42_aug2_ALIGNED` == 8192/random_AUDIT_estabilidad_etiquetas_trazabilidad_splitseed100_subseed42_aug2_v1
- `8192/stratified_8192_ep400_bs4_d03_v2` == 8192/stratified_v2
- `8192/stratified_v2` == 8192/stratified_8192_ep400_bs4_d03_v2
- `8192/upper_only_seed42` == 8192/upper_only_splitseed42_subseed42
- `8192/upper_only_splitseed42_subseed42` == 8192/upper_only_seed42
- `8192/upper_only_surf_global_excl_wisdom_seed42` == 8192/random_upper_only_seed42_noaug

## 3. Builder documentado vs medido

| N | dataset | comando documentado | fuente | alineación medida |
|---|---|---|---|---|
| 12000 | fps_upper_only_seed42_aug2_safe_resume |  | sin documentar | ALINEADO (0.943/0.924/0.919) |
| 12000 | fps_upper_only_splitseed1_subseed42_aug2 | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method fps | build_datasets_matriz.sh | ALINEADO (0.942/0.914/0.921) |
| 12000 | fps_upper_only_splitseed21_subseed42_aug2 | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method fps | build_datasets_matriz.sh | ALINEADO (0.938/0.913/0.915) |
| 12000 | fps_upper_only_splitseed42_subseed42_aug2 | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method fps | build_datasets_matriz.sh | ALINEADO (0.943/0.924/0.919) |
| 12000 | fps_upper_only_splitseed7_subseed42_aug2 | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method fps | build_datasets_matriz.sh | ALINEADO (0.950/0.913/0.909) |
| 12000 | random_upper_only_seed42_aug2_ALIGNED | augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --cap_bg 0.8 --use_augmentation --augment_times 2 --ensure_coverage --use_safe_resume | notas sec. 9 / run_aug_corregida.sh | ALINEADO (0.987/0.983/0.981) |
| 12000 | random_upper_only_seed42_aug2_ALIGNED_NATURAL | augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random (sin --cap_bg) --use_augmentation --augment_times 2 --ensure_coverage --use_safe_resume | notas sec. 9 / run_aug_corregida.sh | ALINEADO (0.986/0.982/0.980) |
| 12000 | random_upper_only_seed42_noaug_safe_resume |  | sin documentar | sin aug (n/a) |
| 12000 | random_upper_only_splitseed100_subseed42_aug2_ALIGNED | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.988/0.982/0.983) |
| 12000 | random_upper_only_splitseed100_subseed42_aug2_ALIGNED_NATURAL | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.987/0.980/0.982) |
| 12000 | random_upper_only_splitseed100_subseed42_noaug | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random | build_datasets_matriz.sh | sin aug (n/a) |
| 12000 | random_upper_only_splitseed100_subseed42_noaug_NATURAL | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random | build_datasets_matriz.sh | sin aug (n/a) |
| 12000 | random_upper_only_splitseed1_subseed42_aug2_ALIGNED | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.987/0.980/0.982) |
| 12000 | random_upper_only_splitseed1_subseed42_aug2_ALIGNED_NATURAL | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.986/0.979/0.981) |
| 12000 | random_upper_only_splitseed1_subseed42_noaug | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random | build_datasets_matriz.sh | sin aug (n/a) |
| 12000 | random_upper_only_splitseed1_subseed42_noaug_NATURAL | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random | build_datasets_matriz.sh | sin aug (n/a) |
| 12000 | random_upper_only_splitseed21_subseed42_aug2_ALIGNED | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.986/0.981/0.981) |
| 12000 | random_upper_only_splitseed21_subseed42_aug2_ALIGNED_NATURAL | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.985/0.979/0.980) |
| 12000 | random_upper_only_splitseed21_subseed42_noaug | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random | build_datasets_matriz.sh | sin aug (n/a) |
| 12000 | random_upper_only_splitseed21_subseed42_noaug_NATURAL | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random | build_datasets_matriz.sh | sin aug (n/a) |
| 12000 | random_upper_only_splitseed42_subseed42_noaug | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random | build_datasets_matriz.sh | sin aug (n/a) |
| 12000 | random_upper_only_splitseed42_subseed42_noaug_NATURAL | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random | build_datasets_matriz.sh | sin aug (n/a) |
| 12000 | random_upper_only_splitseed7_subseed42_aug2_ALIGNED | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.989/0.981/0.980) |
| 12000 | random_upper_only_splitseed7_subseed42_aug2_ALIGNED_NATURAL | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.989/0.980/0.978) |
| 12000 | random_upper_only_splitseed7_subseed42_noaug | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random | build_datasets_matriz.sh | sin aug (n/a) |
| 12000 | random_upper_only_splitseed7_subseed42_noaug_NATURAL | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random | build_datasets_matriz.sh | sin aug (n/a) |
| 12000 | upper_only_surf_global_excl_wisdom_seed42_aug2 | SIN comando documentado; compatible con el pipeline aleatorio v3 original | sin documentar | DESALINEADO (0.987/0.772/0.747) |
| 8192 | debug8 |  | sin documentar | n/a (no se pudo inferir augment_times) |
| 8192 | fps_aug_fixed |  | sin documentar | DESALINEADO (0.877/0.622/0.621) |
| 8192 | fps_aug_fixed_v2 |  | sin documentar | DESALINEADO (0.877/0.620/0.621) |
| 8192 | fps_aug_fixed_v4 |  | sin documentar | n/a (no se pudo inferir augment_times) |
| 8192 | fps_aug_fixed_v5 |  | sin documentar | n/a (no se pudo inferir augment_times) |
| 8192 | fps_aug_fixed_v6 |  | sin documentar | n/a (no se pudo inferir augment_times) |
| 8192 | fps_aug_fixed_v7 |  | sin documentar | n/a (no se pudo inferir augment_times) |
| 8192 | fps_aug_paperlike_v1 |  | sin documentar | ALINEADO (0.494/0.459) |
| 8192 | fps_aug_paperlike_v2 |  | sin documentar | n/a (no se pudo inferir augment_times) |
| 8192 | fps_aug_paperlike_v3 |  | sin documentar | ALINEADO (1.000/0.902/1.000/0.969) |
| 8192 | fps_multiseed_splitseed100_subseed42_aug2_v1 | augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method fps --cap_bg 0.8 --augment_times 2 (multi-split) | nombre antiguo (matriz) | ALINEADO (0.931/0.905/0.909) |
| 8192 | fps_multiseed_splitseed1_subseed42_aug2_v1 | augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method fps --cap_bg 0.8 --augment_times 2 (multi-split) | nombre antiguo (matriz) | ALINEADO (0.929/0.900/0.909) |
| 8192 | fps_multiseed_splitseed21_subseed42_aug2_v1 | augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method fps --cap_bg 0.8 --augment_times 2 (multi-split) | nombre antiguo (matriz) | ALINEADO (0.923/0.899/0.901) |
| 8192 | fps_multiseed_splitseed42_subseed42_aug2_v1 | augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method fps --cap_bg 0.8 --augment_times 2 (multi-split) | nombre antiguo (matriz) | ALINEADO (0.929/0.911/0.906) |
| 8192 | fps_multiseed_splitseed7_subseed42_aug2_v1 | augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method fps --cap_bg 0.8 --augment_times 2 (multi-split) | nombre antiguo (matriz) | ALINEADO (0.937/0.900/0.895) |
| 8192 | fps_upper_only_seed42_aug2 | augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method fps --cap_bg 0.8 --seed 42 --use_augmentation --augment_times 2 --ensure_coverage --use_safe_resume | documentado (md pipelines) | ALINEADO (0.929/0.911/0.906) |
| 8192 | fps_upper_only_seed42_noaug_safe_resume | augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method fps --cap_bg 0.8 --seed 42 --ensure_coverage --use_safe_resume | documentado (md pipelines) | sin aug (n/a) |
| 8192 | merged_upper_arcadas_v1 |  | sin documentar | n/a (no se pudo inferir augment_times) |
| 8192 | random_AUDIT_estabilidad_etiquetas_trazabilidad_splitseed100_subseed42_aug2_v1 |  | sin documentar | ALINEADO (0.985/0.980/0.981) |
| 8192 | random_upper_only_seed42_NATURAL_noaug | construir_dataset_sin_control.py --N 8192 --seed 42 | notas 6.2 | sin aug (n/a) |
| 8192 | random_upper_only_seed42_aug2 | augmentation_and_split_paperlike_v3.py --cap_bg 0.8 --seed 42 --use_augmentation --augment_times 2 --ensure_coverage | md pipelines dice v3 (verificar contra la auditoría) | ALINEADO (0.984/0.981/0.979) |
| 8192 | random_upper_only_seed42_aug2_ALIGNED | augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --cap_bg 0.8 --use_augmentation --augment_times 2 --ensure_coverage --use_safe_resume | notas sec. 9 / run_aug_corregida.sh | ALINEADO (0.984/0.981/0.979) |
| 8192 | random_upper_only_seed42_aug2_ALIGNED_NATURAL | augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random (sin --cap_bg) --use_augmentation --augment_times 2 --ensure_coverage --use_safe_resume | notas sec. 9 / run_aug_corregida.sh | ALINEADO (0.983/0.980/0.978) |
| 8192 | random_upper_only_seed42_noaug | augmentation_and_split_paperlike_v3.py --cap_bg 0.8 --seed 42 --ensure_coverage | documentado (md pipelines) | sin aug (n/a) |
| 8192 | random_upper_only_splitseed100_subseed42_aug2_ALIGNED | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.985/0.980/0.981) |
| 8192 | random_upper_only_splitseed100_subseed42_aug2_ALIGNED_NATURAL | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.984/0.978/0.980) |
| 8192 | random_upper_only_splitseed1_subseed42_aug2_ALIGNED | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.984/0.979/0.980) |
| 8192 | random_upper_only_splitseed1_subseed42_aug2_ALIGNED_NATURAL | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.984/0.977/0.979) |
| 8192 | random_upper_only_splitseed21_subseed42_aug2_ALIGNED | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.983/0.978/0.979) |
| 8192 | random_upper_only_splitseed21_subseed42_aug2_ALIGNED_NATURAL | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.981/0.976/0.977) |
| 8192 | random_upper_only_splitseed7_subseed42_aug2_ALIGNED | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.987/0.979/0.978) |
| 8192 | random_upper_only_splitseed7_subseed42_aug2_ALIGNED_NATURAL | build_datasets_matriz.sh -> augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py --sampling_method random --use_augmentation --augment_times 2 | build_datasets_matriz.sh | ALINEADO (0.986/0.978/0.976) |
| 8192 | stratified |  | sin documentar | sin aug (n/a) |
| 8192 | stratified_8192_ep400_bs4_d03_v2 |  | sin documentar | ALINEADO (0.999/0.974) |
| 8192 | stratified_fps_aug |  | sin documentar | DESALINEADO (0.877/0.621/0.622) |
| 8192 | stratified_sin_molares |  |  |  |
| 8192 | stratified_v2 |  | sin documentar | ALINEADO (0.999/0.974) |
| 8192 | stratified_v4 |  | sin documentar | ALINEADO (1.000/0.998) |
| 8192 | surf_paired_seed42_aug2 |  | sin documentar | n/a (no se pudo inferir augment_times) |
| 8192 | upper_only_seed1 | misma partición 42 con otra semilla de submuestreo (n_valid idéntico en todas) | inferido por run_meta: VERIFICAR | DESALINEADO (0.985/0.772/0.748) |
| 8192 | upper_only_seed100 | misma partición 42 con otra semilla de submuestreo (n_valid idéntico en todas) | inferido por run_meta: VERIFICAR | DESALINEADO (0.984/0.773/0.748) |
| 8192 | upper_only_seed21 | misma partición 42 con otra semilla de submuestreo (n_valid idéntico en todas) | inferido por run_meta: VERIFICAR | DESALINEADO (0.985/0.772/0.748) |
| 8192 | upper_only_seed42 | misma partición 42 con otra semilla de submuestreo (n_valid idéntico en todas) | inferido por run_meta: VERIFICAR | DESALINEADO (0.984/0.772/0.748) |
| 8192 | upper_only_seed7 | misma partición 42 con otra semilla de submuestreo (n_valid idéntico en todas) | inferido por run_meta: VERIFICAR | DESALINEADO (0.984/0.772/0.748) |
| 8192 | upper_only_splitseed100_subseed42 | multi-split de la tesis (build_datasets_multiseed / README_training_multiseed_models) | inferido por nombre: VERIFICAR | DESALINEADO (0.985/0.756/0.763) |
| 8192 | upper_only_splitseed1_subseed42 | multi-split de la tesis (build_datasets_multiseed / README_training_multiseed_models) | inferido por nombre: VERIFICAR | DESALINEADO (0.985/0.748/0.755) |
| 8192 | upper_only_splitseed21_subseed42 | multi-split de la tesis (build_datasets_multiseed / README_training_multiseed_models) | inferido por nombre: VERIFICAR | DESALINEADO (0.982/0.739/0.739) |
| 8192 | upper_only_splitseed42_subseed42 | multi-split de la tesis (build_datasets_multiseed / README_training_multiseed_models) | inferido por nombre: VERIFICAR | DESALINEADO (0.984/0.772/0.748) |
| 8192 | upper_only_splitseed7_subseed42 | multi-split de la tesis (build_datasets_multiseed / README_training_multiseed_models) | inferido por nombre: VERIFICAR | DESALINEADO (0.987/0.747/0.764) |
| 8192 | upper_only_surf_global_excl_wisdom_seed42 |  | sin documentar | sin aug (n/a) |
| 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | SIN comando documentado; compatible con el pipeline aleatorio v3 original | sin documentar | DESALINEADO (0.984/0.771/0.747) |

## 4. Corridas entrenadas con un dataset DESALINEADO (127)

| modelo (carpeta) | grupo | script | N | dataset | corridas |
|---|---|---|---|---|---|
| dgcnn | dgcnn_dataset_seeds_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | 8192 | upper_only_seed100 | 1 |
| dgcnn | dgcnn_dataset_seeds_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | 8192 | upper_only_seed1 | 1 |
| dgcnn | dgcnn_dataset_seeds_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | 8192 | upper_only_seed21 | 1 |
| dgcnn | dgcnn_dataset_seeds_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | 8192 | upper_only_seed42 | 1 |
| dgcnn | dgcnn_dataset_seeds_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | 8192 | upper_only_seed7 | 1 |
| dgcnn | dgcnn_real_splits_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | 8192 | upper_only_splitseed100_subseed42 | 1 |
| dgcnn | dgcnn_real_splits_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | 8192 | upper_only_splitseed1_subseed42 | 1 |
| dgcnn | dgcnn_real_splits_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | 8192 | upper_only_splitseed21_subseed42 | 1 |
| dgcnn | dgcnn_real_splits_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | 8192 | upper_only_splitseed42_subseed42 | 1 |
| dgcnn | dgcnn_real_splits_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | 8192 | upper_only_splitseed7_subseed42 | 1 |
| dgcnn | gpu0_run_v9_patch_bs8_k16_emb768 | train_dgcnn_classic_only_fixed_v9_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| dgcnn | gpu1_run1 | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| dgcnn | gpu1_run1_fixedmetrics | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| dgcnn | gpu1_run_v8_patch_bs4_chunk256 | train_dgcnn_classic_only_fixed_v8_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| dgcnn | gpu1_run_v9_patch | train_dgcnn_classic_only_fixed_v9_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| dgcnn | grid_pro_runner_v2_gpu1 | train_dgcnn_classic_only_fixed_v9_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 12 |
| dgcnn | run1 | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| dgcnn | run_best_model_experiment_with_12000 | train_dgcnn_classic_only_fixed_v9_patch.py | 12000 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 2 |
| dgcnn | stability_dataset_seeds | train_dgcnn_classic_only_fixed_v9_patch.py | 8192 | upper_only_seed1 | 1 |
| dgcnn | train_v1_gpu1 | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet | gpu0_runA_fullmetrics_v5 | pointnet_classic_final_v5.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet | gpu0_runA_trainEvalMetrics_v5 | pointnet_classic_final_v5.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet | gpu1_run1_v4 | pointnet_classic_final_v4.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet | gpu1_run1_v5_neighbors | pointnet_classic_final_v5.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet | v5_gpu1_run1 | pointnet_classic_final_v5.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run1 | pointnet_classic_final.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run2 | pointnet_classic_final.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run2_v2 | pointnet_classic_final_v2.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run4_v2 | pointnet_classic_final_v2.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run4_v3 | pointnet_classic_final_v3.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run5_trace_test | pointnet_classic_final_v4.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_runX_v4 | pointnet_classic_final_v4.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run_v7_fulltrace | pointnet_classic_final_v7.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run_v7_patch_fulltrace | pointnet_classic_final_v7_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run_v7_patch_fulltrace_v2 | pointnet_classic_final_v7_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run_v8_patch_fulltrace | pointnet_classic_final_v8_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | grid_pro_runner_v1 | pointnet_classic_final_v8_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 10 |
| pointnet_classic | run_best_model_experiment_with_12000 | pointnet_classic_final_v8_patch.py | 12000 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | stability_dataset_seeds | pointnet_classic_final_v8_patch.py | 8192 | upper_only_seed100 | 1 |
| pointnet_classic | stability_dataset_seeds | pointnet_classic_final_v8_patch.py | 8192 | upper_only_seed1 | 1 |
| pointnet_classic | stability_dataset_seeds | pointnet_classic_final_v8_patch.py | 8192 | upper_only_seed21 | 1 |
| pointnet_classic | stability_dataset_seeds | pointnet_classic_final_v8_patch.py | 8192 | upper_only_seed42 | 1 |
| pointnet_classic | stability_dataset_seeds | pointnet_classic_final_v8_patch.py | 8192 | upper_only_seed7 | 1 |
| pointnet_classic | stability_dataset_seeds_v2 | pointnet_classic_final_v8_patch.py | 8192 | upper_only_splitseed100_subseed42 | 1 |
| pointnet_classic | stability_dataset_seeds_v2 | pointnet_classic_final_v8_patch.py | 8192 | upper_only_splitseed1_subseed42 | 1 |
| pointnet_classic | stability_dataset_seeds_v2 | pointnet_classic_final_v8_patch.py | 8192 | upper_only_splitseed21_subseed42 | 1 |
| pointnet_classic | stability_dataset_seeds_v2 | pointnet_classic_final_v8_patch.py | 8192 | upper_only_splitseed42_subseed42 | 1 |
| pointnet_classic | stability_dataset_seeds_v2 | pointnet_classic_final_v8_patch.py | 8192 | upper_only_splitseed7_subseed42 | 1 |
| pointnet_classic | upper_only_seed42_aug2 | check_alineacion_etiquetas_train.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | upper_only_seed42_aug2_fixed_metrics | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | upper_only_seed42_aug2_optionA_trace | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | upper_only_seed42_aug2_run1 | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | upper_only_seed42_aug2_weighted_cosine_amp | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run1_v2 | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_a_fast_v5_patch_fix_metric_val_f1_d21 | pointnettransformer_classic_final_v5_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_fast_v4 | pointnettransformer_classic_final_v4.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_fast_v4_highmem | pointnettransformer_classic_final_v4.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_fast_v5_patch | pointnettransformer_classic_final_v5_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_fast_v5_patch_fix_metric_val_f1_d21 | pointnettransformer_classic_final_v5_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_fast_v5_rtx3090_fulltrace_bs16_tok2048_seed42 | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_heavy_v3 | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_morevram_tok8192_v3 | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu1_run1_v2 | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp | gpu0_run_v1_neighbors | pointnetpp_classic_final.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp | gpu0_run_v1_patch | pointnetpp_classic_final_v1_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp | gpu1_run1 | pointnetpp_classic_final_v1.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp | gpu1_run_v1_noamp | pointnetpp_classic_final_v1_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp | grid_pro_runner_v2 | pointnetpp_classic_final_v1_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 5 |
| pointnetpp | run_best_model_experiment_with_12000 | pointnetpp_classic_final_v1_patch.py | 12000 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp | stability_dataset_seeds | pointnetpp_classic_final_v1_patch.py | 8192 | upper_only_seed1 | 1 |
| pointnetpp | stability_dataset_seeds | pointnetpp_classic_final_v1_patch.py | 8192 | upper_only_seed21 | 1 |
| pointnetpp | stability_dataset_seeds | pointnetpp_classic_final_v1_patch.py | 8192 | upper_only_seed42 | 1 |
| pointnetpp | stability_dataset_seeds | pointnetpp_classic_final_v1_patch.py | 8192 | upper_only_seed7 | 1 |
| pointnetpp | stability_real_splits_v1 | pointnetpp_classic_final_v1_patch.py | 8192 | upper_only_splitseed100_subseed42 | 1 |
| pointnetpp | stability_real_splits_v1 | pointnetpp_classic_final_v1_patch.py | 8192 | upper_only_splitseed1_subseed42 | 1 |
| pointnetpp | stability_real_splits_v1 | pointnetpp_classic_final_v1_patch.py | 8192 | upper_only_splitseed21_subseed42 | 1 |
| pointnetpp | stability_real_splits_v1 | pointnetpp_classic_final_v1_patch.py | 8192 | upper_only_splitseed42_subseed42 | 1 |
| pointnetpp | stability_real_splits_v1 | pointnetpp_classic_final_v1_patch.py | 8192 | upper_only_splitseed7_subseed42 | 1 |
| pointnetpp | upper_only_seed42_aug2_optionA_trace | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp | upper_only_seed42_aug2_optionA_trace_fix | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp_classic | upper_only_seed42_aug2_optionA_trace | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp_classic | upper_only_seed42_aug2_weighted_cosine_amp_v3 | (no registrado) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnettransformer | grid_pro_runner_v2_gpu0 | pointnettransformer_classic_final_v5_patch.py | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 14 |
| pointnettransformer | pointnettransformer_real_splits_v1 | pointnettransformer_classic_final_v5_patch.py | 8192 | upper_only_splitseed100_subseed42 | 1 |
| pointnettransformer | pointnettransformer_real_splits_v1 | pointnettransformer_classic_final_v5_patch.py | 8192 | upper_only_splitseed1_subseed42 | 1 |
| pointnettransformer | pointnettransformer_real_splits_v1 | pointnettransformer_classic_final_v5_patch.py | 8192 | upper_only_splitseed21_subseed42 | 1 |
| pointnettransformer | pointnettransformer_real_splits_v1 | pointnettransformer_classic_final_v5_patch.py | 8192 | upper_only_splitseed42_subseed42 | 1 |
| pointnettransformer | pointnettransformer_real_splits_v1 | pointnettransformer_classic_final_v5_patch.py | 8192 | upper_only_splitseed7_subseed42 | 1 |
| pointnettransformer | run_best_model_experiment_with_12000 | pointnettransformer_classic_final_v5_patch.py | 12000 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |

## 5. Corridas por modelo, grupo, script y dataset

| modelo (carpeta) | grupo | script | origen del dato | N | dataset | corridas |
|---|---|---|---|---|---|---|
| dgcnn | ablation_noaugmentation | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | random_upper_only_seed42_noaug | 1 |
| dgcnn | ablation_sampling | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | fps_upper_only_seed42_aug2 | 1 |
| dgcnn | aug_aligned_check | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | random_upper_only_seed42_aug2_ALIGNED | 1 |
| dgcnn | aug_aligned_check | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | random_upper_only_seed42_aug2_ALIGNED_NATURAL | 1 |
| dgcnn | cpu_debug_v6 | train_dgcnn_classic_only_fixed_v6.py | run_meta |  |  | 1 |
| dgcnn | dgcnn_dataset_seeds_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | upper_only_seed100 | 1 |
| dgcnn | dgcnn_dataset_seeds_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | upper_only_seed1 | 1 |
| dgcnn | dgcnn_dataset_seeds_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | upper_only_seed21 | 1 |
| dgcnn | dgcnn_dataset_seeds_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | upper_only_seed42 | 1 |
| dgcnn | dgcnn_dataset_seeds_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | upper_only_seed7 | 1 |
| dgcnn | dgcnn_real_splits_FPS_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | fps_multiseed_splitseed100_subseed42_aug2_v1 | 1 |
| dgcnn | dgcnn_real_splits_FPS_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | fps_multiseed_splitseed1_subseed42_aug2_v1 | 1 |
| dgcnn | dgcnn_real_splits_FPS_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | fps_multiseed_splitseed21_subseed42_aug2_v1 | 1 |
| dgcnn | dgcnn_real_splits_FPS_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | fps_multiseed_splitseed42_subseed42_aug2_v1 | 1 |
| dgcnn | dgcnn_real_splits_FPS_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | fps_multiseed_splitseed7_subseed42_aug2_v1 | 1 |
| dgcnn | dgcnn_real_splits_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | upper_only_splitseed100_subseed42 | 1 |
| dgcnn | dgcnn_real_splits_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | upper_only_splitseed1_subseed42 | 1 |
| dgcnn | dgcnn_real_splits_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | upper_only_splitseed21_subseed42 | 1 |
| dgcnn | dgcnn_real_splits_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | upper_only_splitseed42_subseed42 | 1 |
| dgcnn | dgcnn_real_splits_v1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | upper_only_splitseed7_subseed42 | 1 |
| dgcnn | gpu0_run1_v11_neighbors | train_dgcnn_classic_only_fixed_v11.py | run_meta |  |  | 1 |
| dgcnn | gpu0_run_v9_patch_bs8_k16_emb768 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| dgcnn | gpu1_run1 | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| dgcnn | gpu1_run1_fixedmetrics | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| dgcnn | gpu1_run1_v12_neighbors | train_dgcnn_classic_only_fixed_v12.py | run_meta |  |  | 1 |
| dgcnn | gpu1_run1_v6_neighbors | train_dgcnn_classic_only_fixed_v6.py | run_meta |  |  | 1 |
| dgcnn | gpu1_run_v8_patch_bs4_chunk256 | train_dgcnn_classic_only_fixed_v8_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| dgcnn | gpu1_run_v9_patch | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| dgcnn | grid_pro_runner_v2_gpu1 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 12 |
| dgcnn | natural_check | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | random_upper_only_seed42_NATURAL_noaug | 1 |
| dgcnn | rtx3090_v7_maxsafe_bs16_k20_emb1024_amp | train_dgcnn_classic_only_fixed_v7.py | run_meta |  |  | 1 |
| dgcnn | rtx3090_v8_efficient_bs16_k20_emb768_amp | train_dgcnn_classic_only_fixed_v8.py | run_meta |  |  | 1 |
| dgcnn | run1 | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| dgcnn | run_best_model_experiment_with_12000 | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 12000 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 2 |
| dgcnn | stability_dataset_seeds | train_dgcnn_classic_only_fixed_v9_patch.py | run_meta | 8192 | upper_only_seed1 | 1 |
| dgcnn | train_v1_gpu1 | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet | gpu0_runA_fullmetrics_v5 | pointnet_classic_final_v5.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet | gpu0_runA_trainEvalMetrics_v5 | pointnet_classic_final_v5.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet | gpu1_run1_v4 | pointnet_classic_final_v4.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet | gpu1_run1_v5_neighbors | pointnet_classic_final_v5.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet | v5_gpu1_run1 | pointnet_classic_final_v5.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | ablation_noaugmentation | pointnet_classic_final_v8_patch.py | run_meta | 8192 | random_upper_only_seed42_noaug | 1 |
| pointnet_classic | ablation_sampling | pointnet_classic_final_v8_patch.py | run_meta | 8192 | fps_upper_only_seed42_aug2 | 1 |
| pointnet_classic | aug_aligned_check | pointnet_classic_final_v8_patch.py | run_meta | 8192 | random_upper_only_seed42_aug2_ALIGNED | 1 |
| pointnet_classic | aug_aligned_check | pointnet_classic_final_v8_patch.py | run_meta | 12000 | random_upper_only_seed42_aug2_ALIGNED | 1 |
| pointnet_classic | aug_aligned_check | pointnet_classic_final_v8_patch.py | run_meta | 8192 | random_upper_only_seed42_aug2_ALIGNED_NATURAL | 1 |
| pointnet_classic | aug_aligned_check | pointnet_classic_final_v8_patch.py | run_meta | 12000 | random_upper_only_seed42_aug2_ALIGNED_NATURAL | 1 |
| pointnet_classic | gpu1_run1 | pointnet_classic_final.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run2 | pointnet_classic_final.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run2_v2 | pointnet_classic_final_v2.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run4_v2 | pointnet_classic_final_v2.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run4_v3 | pointnet_classic_final_v3.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run5_trace_test | pointnet_classic_final_v4.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_runX_v4 | pointnet_classic_final_v4.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run_v7_fulltrace | pointnet_classic_final_v7.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run_v7_patch_fulltrace | pointnet_classic_final_v7_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run_v7_patch_fulltrace_v2 | pointnet_classic_final_v7_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | gpu1_run_v8_patch_fulltrace | pointnet_classic_final_v8_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | grid_pro_runner_v1 | pointnet_classic_final_v8_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 10 |
| pointnet_classic | natural_check | pointnet_classic_final_v8_patch.py | run_meta | 8192 | random_upper_only_seed42_NATURAL_noaug | 2 |
| pointnet_classic | run_best_model_experiment_with_12000 | pointnet_classic_final_v8_patch.py | run_meta | 12000 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | stability_dataset_seeds | pointnet_classic_final_v8_patch.py | run_meta | 8192 | upper_only_seed100 | 1 |
| pointnet_classic | stability_dataset_seeds | pointnet_classic_final_v8_patch.py | run_meta | 8192 | upper_only_seed1 | 1 |
| pointnet_classic | stability_dataset_seeds | pointnet_classic_final_v8_patch.py | run_meta | 8192 | upper_only_seed21 | 1 |
| pointnet_classic | stability_dataset_seeds | pointnet_classic_final_v8_patch.py | run_meta | 8192 | upper_only_seed42 | 1 |
| pointnet_classic | stability_dataset_seeds | pointnet_classic_final_v8_patch.py | run_meta | 8192 | upper_only_seed7 | 1 |
| pointnet_classic | stability_dataset_seeds_v2 | pointnet_classic_final_v8_patch.py | run_meta | 8192 | upper_only_splitseed100_subseed42 | 1 |
| pointnet_classic | stability_dataset_seeds_v2 | pointnet_classic_final_v8_patch.py | run_meta | 8192 | upper_only_splitseed1_subseed42 | 1 |
| pointnet_classic | stability_dataset_seeds_v2 | pointnet_classic_final_v8_patch.py | run_meta | 8192 | upper_only_splitseed21_subseed42 | 1 |
| pointnet_classic | stability_dataset_seeds_v2 | pointnet_classic_final_v8_patch.py | run_meta | 8192 | upper_only_splitseed42_subseed42 | 1 |
| pointnet_classic | stability_dataset_seeds_v2 | pointnet_classic_final_v8_patch.py | run_meta | 8192 | upper_only_splitseed7_subseed42 | 1 |
| pointnet_classic | upper_only_seed42_aug2 | check_alineacion_etiquetas_train.py | historial (aprox.) | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | upper_only_seed42_aug2_fixed_metrics | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | upper_only_seed42_aug2_optionA_trace | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | upper_only_seed42_aug2_run1 | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_classic | upper_only_seed42_aug2_weighted_cosine_amp | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run1_v2 | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_a_fast_v5_patch_fix_metric_val_f1_d21 | pointnettransformer_classic_final_v5_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_fast_v4 | pointnettransformer_classic_final_v4.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_fast_v4_highmem | pointnettransformer_classic_final_v4.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_fast_v5_patch | pointnettransformer_classic_final_v5_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_fast_v5_patch_fix_metric_val_f1_d21 | pointnettransformer_classic_final_v5_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_fast_v5_rtx3090_fulltrace_bs16_tok2048_seed42 | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_heavy_v3 | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu0_run_morevram_tok8192_v3 | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnet_transformer | gpu1_run1_v2 | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp | ablation_noaugmentation | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | random_upper_only_seed42_noaug | 1 |
| pointnetpp | ablation_sampling | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | fps_upper_only_seed42_aug2 | 1 |
| pointnetpp | aug_aligned_check | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | random_upper_only_seed42_aug2_ALIGNED | 1 |
| pointnetpp | aug_aligned_check | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | random_upper_only_seed42_aug2_ALIGNED_NATURAL | 1 |
| pointnetpp | gpu0_run_v1_neighbors | pointnetpp_classic_final.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp | gpu0_run_v1_patch | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp | gpu1_run1 | pointnetpp_classic_final_v1.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp | gpu1_run_v1_noamp | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp | grid_pro_runner_v2 | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 5 |
| pointnetpp | natural_check | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | random_upper_only_seed42_NATURAL_noaug | 1 |
| pointnetpp | pointnetpp_real_splits_FPS_v2 | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | fps_multiseed_splitseed100_subseed42_aug2_v1 | 1 |
| pointnetpp | pointnetpp_real_splits_FPS_v2 | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | fps_multiseed_splitseed1_subseed42_aug2_v1 | 1 |
| pointnetpp | pointnetpp_real_splits_FPS_v2 | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | fps_multiseed_splitseed21_subseed42_aug2_v1 | 1 |
| pointnetpp | pointnetpp_real_splits_FPS_v2 | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | fps_multiseed_splitseed42_subseed42_aug2_v1 | 1 |
| pointnetpp | pointnetpp_real_splits_FPS_v2 | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | fps_multiseed_splitseed7_subseed42_aug2_v1 | 1 |
| pointnetpp | run_best_model_experiment_with_12000 | pointnetpp_classic_final_v1_patch.py | run_meta | 12000 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp | stability_dataset_seeds | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | upper_only_seed1 | 1 |
| pointnetpp | stability_dataset_seeds | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | upper_only_seed21 | 1 |
| pointnetpp | stability_dataset_seeds | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | upper_only_seed42 | 1 |
| pointnetpp | stability_dataset_seeds | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | upper_only_seed7 | 1 |
| pointnetpp | stability_real_splits_v1 | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | upper_only_splitseed100_subseed42 | 1 |
| pointnetpp | stability_real_splits_v1 | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | upper_only_splitseed1_subseed42 | 1 |
| pointnetpp | stability_real_splits_v1 | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | upper_only_splitseed21_subseed42 | 1 |
| pointnetpp | stability_real_splits_v1 | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | upper_only_splitseed42_subseed42 | 1 |
| pointnetpp | stability_real_splits_v1 | pointnetpp_classic_final_v1_patch.py | run_meta | 8192 | upper_only_splitseed7_subseed42 | 1 |
| pointnetpp | upper_only_seed42_aug2_optionA_trace | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp | upper_only_seed42_aug2_optionA_trace_fix | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp_classic | upper_only_seed42_aug2_optionA_trace | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnetpp_classic | upper_only_seed42_aug2_weighted_cosine_amp_v3 | (no registrado) | - | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| pointnettransformer | ablation_noaugmentation | pointnettransformer_classic_final_v5_patch.py | run_meta | 8192 | random_upper_only_seed42_noaug | 1 |
| pointnettransformer | ablation_sampling | pointnettransformer_classic_final_v5_patch.py | run_meta | 8192 | fps_upper_only_seed42_aug2 | 1 |
| pointnettransformer | aug_aligned_check | pointnettransformer_classic_final_v5_patch.py | run_meta | 8192 | random_upper_only_seed42_aug2_ALIGNED | 1 |
| pointnettransformer | aug_aligned_check | pointnettransformer_classic_final_v5_patch.py | run_meta | 12000 | random_upper_only_seed42_aug2_ALIGNED | 1 |
| pointnettransformer | aug_aligned_check | pointnettransformer_classic_final_v5_patch.py | run_meta | 8192 | random_upper_only_seed42_aug2_ALIGNED_NATURAL | 1 |
| pointnettransformer | aug_aligned_check | pointnettransformer_classic_final_v5_patch.py | run_meta | 12000 | random_upper_only_seed42_aug2_ALIGNED_NATURAL | 1 |
| pointnettransformer | grid_pro_runner_v2_gpu0 | pointnettransformer_classic_final_v5_patch.py | run_meta | 8192 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 14 |
| pointnettransformer | natural_check | pointnettransformer_classic_final_v5_patch.py | run_meta | 8192 | random_upper_only_seed42_NATURAL_noaug | 2 |
| pointnettransformer | pointnettransformer_real_splits_v1 | pointnettransformer_classic_final_v5_patch.py | run_meta | 8192 | upper_only_splitseed100_subseed42 | 1 |
| pointnettransformer | pointnettransformer_real_splits_v1 | pointnettransformer_classic_final_v5_patch.py | run_meta | 8192 | upper_only_splitseed1_subseed42 | 1 |
| pointnettransformer | pointnettransformer_real_splits_v1 | pointnettransformer_classic_final_v5_patch.py | run_meta | 8192 | upper_only_splitseed21_subseed42 | 1 |
| pointnettransformer | pointnettransformer_real_splits_v1 | pointnettransformer_classic_final_v5_patch.py | run_meta | 8192 | upper_only_splitseed42_subseed42 | 1 |
| pointnettransformer | pointnettransformer_real_splits_v1 | pointnettransformer_classic_final_v5_patch.py | run_meta | 8192 | upper_only_splitseed7_subseed42 | 1 |
| pointnettransformer | run_best_model_experiment_with_12000 | pointnettransformer_classic_final_v5_patch.py | run_meta | 12000 | upper_only_surf_global_excl_wisdom_seed42_aug2 | 1 |
| ufrn_finetune | dgcnn_binary_d21_from_teeth3ds_120ep_cosine_gpu1 | train_ufrn_dgcnn_binary_finetune.py | run_meta | UFRN | finetune_d21_8192 | 1 |
| ufrn_finetune | dgcnn_binary_d21_from_teeth3ds_seed42 | train_ufrn_dgcnn_binary_finetune.py | run_meta | UFRN | finetune_d21_8192_seed42 | 1 |
| ufrn_finetune | dgcnn_binary_d21_scratch_120ep_cosine_gpu1 | train_ufrn_dgcnn_binary_finetune.py | run_meta | UFRN | finetune_d21_8192 | 1 |
| ufrn_finetune | pointnet_binary_d21_from_teeth3ds_120ep_cosine_gpu1 | (no registrado) | - | UFRN | finetune_d21_8192 | 1 |
| ufrn_finetune | pointnet_binary_d21_from_teeth3ds_gpu1 | (no registrado) | - | UFRN | finetune_d21_8192 | 1 |
| ufrn_finetune | pointnet_binary_d21_scratch_120ep_cosine_gpu1 | (no registrado) | - | UFRN | finetune_d21_8192 | 1 |
| ufrn_finetune | pointnetpp_binary_d21_from_teeth3ds_120ep_cosine_gpu1 | train_ufrn_pointnetpp_binary_finetune.py | run_meta | UFRN | finetune_d21_8192 | 1 |
| ufrn_finetune | pointnetpp_binary_d21_from_teeth3ds_120ep_cosine_gpu1_exact | train_ufrn_pointnetpp_binary_finetune.py | run_meta | UFRN | finetune_d21_8192 | 1 |
| ufrn_finetune | pointnetpp_binary_d21_from_teeth3ds_120ep_cosine_gpu1_exact_v2 | train_ufrn_pointnetpp_binary_finetune.py | run_meta | UFRN | finetune_d21_8192 | 1 |
| ufrn_finetune | pointnetpp_binary_d21_scratch_120ep_cosine_gpu1_exact | train_ufrn_pointnetpp_binary_finetune.py | run_meta | UFRN | finetune_d21_8192 | 1 |
| ufrn_finetune | pointnettransformer_binary_d21_from_teeth3ds_120ep_cosine_gpu1 | train_ufrn_pointnettransformer_binary_finetune.py | run_meta | UFRN | finetune_d21_8192 | 1 |
| ufrn_finetune | pointnettransformer_binary_d21_scratch_120ep_cosine_gpu1 | train_ufrn_pointnettransformer_binary_finetune.py | run_meta | UFRN | finetune_d21_8192 | 1 |

## 6a. Datasets que no se pudieron leer (1)

- `8192/stratified_sin_molares`: ValueError: forma inesperada en train: X(720,) Y(720,) (se esperaba X[n,N,3] e Y[n,N]) (línea 170, inspect_dataset)

## 6. Corridas SIN script registrado (20)

Se puede intentar rescatar el script del historial con `--history ~/.bash_history`. Detalle en corridas.csv.
