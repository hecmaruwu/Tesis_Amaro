# Inferencia sin control de fondo — pointnetpp

- checkpoint: `outputs/pointnetpp/orden_check/exp04_noaug_BARAJADO/best.pt`
- N = 8192, semillas de submuestreo: [42]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.8739 | 0.8271 | 0.9495 | 0.9072 | 0.8860 | 0.9091 | 0.7331 | 0.7413 | 0.8084 |
| merged_nocap | 1 | 89 | 0.6724 | 0.6514 | 0.6952 | 0.6732 | 0.6797 | 0.8360 | 0.8484 | 0.5795 | 0.6237 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9091 | 0.6298 | 0.6096 | 0.8048 | 0.8879 | 0.9134 |
| merged_nocap_seed42 | 0.8360 | 0.4244 | 0.3961 | 0.4454 | 0.4904 | 0.8209 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.

## Diferencias pareadas (misma muestra, misma semilla)

| comparación | métrica | n pares | diferencia media | IC95% bootstrap | Wilcoxon p |
|---|---|---|---|---|---|
| nocap (seed 42) - ref_capped | f1_macro | 89 | -0.2015 | [-0.2842, -0.1229] | 0.1699 |
| nocap (seed 42) - ref_capped | d21_f1 | 89 | -0.2544 | [-0.3449, -0.1716] | 0.008368 |
| nocap (seed 42) - ref_capped | d21_iou | 89 | -0.2340 | [-0.3216, -0.1552] | 0.00807 |
| nocap (seed 42) - ref_capped | acc_all | 89 | -0.0731 | [-0.1065, -0.0417] | 0.728 |