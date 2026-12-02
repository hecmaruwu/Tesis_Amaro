# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/ablation_noaugmentation/exp03_bs16_lr3e4_do05_bg003_amp_noaug/best.pt`
- N = 8192, semillas de submuestreo: [42]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.9003 | 0.8585 | 0.9515 | 0.9136 | 0.9124 | 0.9151 | 0.7341 | 0.7594 | 0.8375 |
| merged_cap0.8 | 1 | 89 | 0.9030 | 0.8621 | 0.9532 | 0.9153 | 0.9142 | 0.9161 | 0.7347 | 0.7623 | 0.8393 |
| merged_nocap | 1 | 89 | 0.6716 | 0.6417 | 0.7031 | 0.6783 | 0.6815 | 0.8167 | 0.8229 | 0.5359 | 0.6039 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.

## Diferencias pareadas (misma muestra, misma semilla)

| comparación | métrica | n pares | diferencia media | IC95% bootstrap | Wilcoxon p |
|---|---|---|---|---|---|
| nocap - cap0.8 (seed 42) | f1_macro | 89 | -0.2314 | [-0.3112, -0.1563] | 3.457e-06 |
| nocap - cap0.8 (seed 42) | d21_f1 | 89 | -0.2501 | [-0.3361, -0.1694] | 1.081e-05 |
| nocap - cap0.8 (seed 42) | d21_iou | 89 | -0.2370 | [-0.3176, -0.1598] | 1.257e-05 |
| nocap - cap0.8 (seed 42) | acc_all | 89 | -0.0994 | [-0.1295, -0.0722] | 4.187e-15 |
| nocap (seed 42) - ref_capped | f1_macro | 89 | -0.2287 | [-0.3088, -0.1533] | 1.662e-05 |
| nocap (seed 42) - ref_capped | d21_f1 | 89 | -0.2484 | [-0.3352, -0.1682] | 7.293e-05 |
| nocap (seed 42) - ref_capped | d21_iou | 89 | -0.2354 | [-0.3192, -0.1591] | 7.419e-05 |
| nocap (seed 42) - ref_capped | acc_all | 89 | -0.0984 | [-0.1280, -0.0710] | 4.119e-15 |