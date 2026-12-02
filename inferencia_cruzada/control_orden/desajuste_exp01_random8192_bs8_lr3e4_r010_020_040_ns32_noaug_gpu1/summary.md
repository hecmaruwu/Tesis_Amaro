# Inferencia sin control de fondo — pointnetpp

- checkpoint: `outputs/pointnetpp/ablation_noaugmentation/exp01_random8192_bs8_lr3e4_r010_020_040_ns32_noaug_gpu1/best.pt`
- N = 8192, semillas de submuestreo: [42]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.9280 | 0.8995 | 0.9623 | 0.9336 | 0.9364 | 0.9456 | 0.7589 | 0.8251 | 0.8746 |
| merged_nocap | 1 | 89 | 0.5773 | 0.5311 | 0.6194 | 0.5705 | 0.5537 | 0.8319 | 0.8873 | 0.5298 | 0.5875 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9456 | 0.7480 | 0.7337 | 0.8848 | 0.9366 | 0.9473 |
| merged_nocap_seed42 | 0.8319 | 0.3744 | 0.3425 | 0.3622 | 0.4124 | 0.8205 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.

## Diferencias pareadas (misma muestra, misma semilla)

| comparación | métrica | n pares | diferencia media | IC95% bootstrap | Wilcoxon p |
|---|---|---|---|---|---|
| nocap (seed 42) - ref_capped | f1_macro | 89 | -0.3507 | [-0.4321, -0.2730] | 3.964e-16 |
| nocap (seed 42) - ref_capped | d21_f1 | 89 | -0.3429 | [-0.4322, -0.2607] | 3.674e-15 |
| nocap (seed 42) - ref_capped | d21_iou | 89 | -0.3631 | [-0.4472, -0.2852] | 3.674e-15 |
| nocap (seed 42) - ref_capped | acc_all | 89 | -0.1137 | [-0.1502, -0.0789] | 1.475e-09 |