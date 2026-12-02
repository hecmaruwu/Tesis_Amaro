# Inferencia sin control de fondo — pointnet

- checkpoint: `outputs/pointnet_classic/ablation_noaugmentation/exp03_bs16_lr3e4_do05_bg003_amp_noaug/best.pt`
- N = 8192, semillas de submuestreo: [42, 43, 44, 45, 46]

| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref_capped | 1 | 89 | 0.9018 | 0.8600 | 0.9508 | 0.9107 | 0.9130 | 0.9156 | 0.7346 | 0.7610 | 0.8344 |

## Métricas estándar (matriz de confusión acumulada sobre todo el test)

| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |
|---|---|---|---|---|---|---|
| ref_capped | 0.9156 | 0.6591 | 0.6408 | 0.8459 | 0.9120 | 0.9145 |

F1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.
