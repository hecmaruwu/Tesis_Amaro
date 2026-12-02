# Inferencia sin control de fondo — pointnetpp

- checkpoint: `outputs/pointnetpp/ablation_noaugmentation/exp01_random8192_bs8_lr3e4_r010_020_040_ns32_noaug_gpu1/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.9280 | 0.8995 | 0.9623 | 0.9336 | 0.9364 | 0.9456 | 0.7589 | 0.8251 | 0.8746 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9456 | 0.7480 | 0.7337 | 0.8848 | 0.9366 | 0.9473 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
