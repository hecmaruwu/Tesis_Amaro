# Inferencia sin control de fondo — pointnetpp

- checkpoint: `outputs/pointnetpp/stability_real_splits_v1/exp04_best_config/splitseed100_trainseed42/best.pt`
- N = 8192, semillas de submuestreo: [42]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 94 | 0.9292 | 0.8980 | 0.9627 | 0.9314 | 0.9428 | 0.9481 | 0.7601 | 0.8305 | 0.8818 |
| merged_cap0.8 | 1 | 94 | 0.9275 | 0.8949 | 0.9554 | 0.9239 | 0.9378 | 0.9465 | 0.7596 | 0.8308 | 0.8670 |
| merged_nocap | 1 | 94 | 0.5733 | 0.5234 | 0.6163 | 0.5635 | 0.5483 | 0.8321 | 0.8894 | 0.5279 | 0.5755 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.

## Diferencias pareadas (misma muestra, misma semilla)

| comparación | métrica | n pares | diferencia media | IC95% bootstrap | Wilcoxon p |
|---|---|---|---|---|---|
| nocap - cap0.8 (seed 42) | f1_macro | 94 | -0.3543 | [-0.4300, -0.2832] | 1.129e-16 |
| nocap - cap0.8 (seed 42) | d21_f1 | 94 | -0.3391 | [-0.4210, -0.2607] | 1.638e-15 |
| nocap - cap0.8 (seed 42) | d21_iou | 94 | -0.3604 | [-0.4385, -0.2844] | 1.588e-15 |
| nocap - cap0.8 (seed 42) | acc_all | 94 | -0.1145 | [-0.1476, -0.0840] | 2.207e-13 |
| nocap (seed 42) - ref_capped | f1_macro | 94 | -0.3559 | [-0.4317, -0.2833] | 1.241e-16 |
| nocap (seed 42) - ref_capped | d21_f1 | 94 | -0.3465 | [-0.4307, -0.2687] | 3.967e-16 |
| nocap (seed 42) - ref_capped | d21_iou | 94 | -0.3679 | [-0.4475, -0.2908] | 4.092e-16 |
| nocap (seed 42) - ref_capped | acc_all | 94 | -0.1160 | [-0.1496, -0.0848] | 1.28e-14 |